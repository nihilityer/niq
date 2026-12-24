//! 分块 prefill 与批解码交错的连续批调度器。

mod job;

use std::sync::atomic::Ordering;
use std::time::Instant;

use job::{Job, JobPhase};

use crate::engine::{EngineEvent, EngineJobSpec, FinishReason};
use crate::error::EngineError;
use crate::qwen4::{MmPrefillData, Qwen4Model};
use crate::tokenizer::Tokenizer;

pub use job::SpecialIds;

pub struct Scheduler {
    jobs: Vec<Job>,
    slot_jobs: Vec<Option<u64>>,
    next_id: u64,
    seed: u64,
    ids: SpecialIds,
    b_decode: usize,
    b_used: usize,
    prefill_cursor: usize,
    decode_busy_ms: f64,
}

impl std::fmt::Debug for Scheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scheduler")
            .field("b_decode", &self.b_decode)
            .field("b_used", &self.b_used)
            .finish_non_exhaustive()
    }
}

impl Scheduler {
    pub fn new(max_batch: usize, seed: u64, ids: SpecialIds) -> Self {
        Self {
            jobs: Vec::new(),
            slot_jobs: vec![None; max_batch],
            next_id: 1,
            seed,
            ids,
            b_decode: 0,
            b_used: 0,
            prefill_cursor: 0,
            decode_busy_ms: 0.0,
        }
    }

    pub const fn has_work(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub fn enqueue(&mut self, spec: EngineJobSpec) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let seed = self.seed.wrapping_add(id);
        let last_prompt = spec.prompt_ids.last().copied().unwrap_or(0);
        let state = job::RowOutputState::new(
            spec.sample,
            seed,
            last_prompt,
            spec.stop,
            spec.max_new,
            self.ids,
        );
        self.jobs.push(Job {
            id,
            prompt: spec.prompt_ids,
            mm: spec.mm,
            cancel: spec.cancel,
            out: spec.out,
            phase: JobPhase::Pending,
            slot: 0,
            cached_prefix: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            finish: None,
            error: None,
            state,
        });
        id
    }

    pub fn clear(&mut self) {
        self.jobs.clear();
        self.slot_jobs.fill(None);
        self.b_decode = 0;
        self.b_used = 0;
        self.prefill_cursor = 0;
        self.decode_busy_ms = 0.0;
    }

    pub const fn active_and_batch(&self) -> (usize, usize) {
        (self.jobs.len(), self.b_decode)
    }

    pub const fn decode_busy_ms(&self) -> f64 {
        self.decode_busy_ms
    }

    fn job_idx_by_id(&self, id: u64) -> Option<usize> {
        self.jobs.iter().position(|j| j.id == id)
    }

    fn mark_cancelled(&mut self) {
        for j in &mut self.jobs {
            if j.cancel.load(Ordering::Relaxed) && j.finish.is_none() && j.error.is_none() {
                j.finish = Some(FinishReason::Cancelled);
            }
        }
    }

    fn mark_ctx_overflow(&mut self, model: &Qwen4Model) {
        let limit = model.model_max_ctx();
        for j in &mut self.jobs {
            if j.phase == JobPhase::Decode
                && j.finish.is_none()
                && j.error.is_none()
                && model.slot_pos(j.slot) >= limit
            {
                j.error = Some(format!("解码位置超过最大上下文 {limit}"));
            }
        }
    }

    fn reap_finished(&mut self, model: &mut Qwen4Model) -> Result<(), EngineError> {
        loop {
            let done_id = self.jobs.iter().find(|j| j.should_stop()).map(|j| j.id);
            let Some(id) = done_id else {
                break;
            };
            let Some(idx) = self.job_idx_by_id(id) else {
                break;
            };
            let job = &mut self.jobs[idx];
            if let Some(msg) = job.error.take() {
                drop(job.out.send(EngineEvent::Failed { message: msg }));
            } else {
                let finish = job.finish.unwrap_or(FinishReason::Cancelled);
                let summary = job.summary(finish);
                drop(job.out.send(EngineEvent::Done { summary }));
            }
            if self.slot_jobs.iter().flatten().any(|&jid| jid == id) {
                let slot = job.slot;
                self.detach_slot(model, slot)?;
            }
            self.jobs.remove(idx);
        }
        self.refresh_b_counts();
        Ok(())
    }

    fn detach_slot(&mut self, model: &mut Qwen4Model, slot: usize) -> Result<(), EngineError> {
        if slot >= self.b_used {
            return Ok(());
        }
        let last = self.b_used - 1;
        if slot != last {
            model.swap_slots(slot, last)?;
            self.slot_jobs.swap(slot, last);
            for pos in [slot, last] {
                if let Some(Some(jid)) = self.slot_jobs.get(pos).copied()
                    && let Some(idx) = self.job_idx_by_id(jid)
                {
                    self.jobs[idx].slot = pos;
                }
            }
        }
        self.slot_jobs[last] = None;
        self.b_used -= 1;
        self.refresh_b_counts();
        Ok(())
    }

    fn refresh_b_counts(&mut self) {
        let mut used = 0usize;
        for s in &self.slot_jobs {
            if s.is_some() {
                used += 1;
            }
        }
        self.b_used = used;
        let mut dec = 0usize;
        for i in 0..used {
            let is_dec = self.slot_jobs[i]
                .and_then(|jid| self.job_idx_by_id(jid).map(|idx| &self.jobs[idx]))
                .is_some_and(|j| j.phase == JobPhase::Decode);
            if is_dec {
                dec += 1;
            } else {
                break;
            }
        }
        self.b_decode = dec;
    }

    fn compact_slots(&mut self, model: &mut Qwen4Model) -> Result<(), EngineError> {
        let mut order: Vec<u64> = self.slot_jobs[..self.b_used]
            .iter()
            .filter_map(|x| *x)
            .collect();
        order.sort_by_key(|&jid| {
            let idx = self.job_idx_by_id(jid).unwrap_or(0);
            let slot = self.jobs[idx].slot;
            let is_dec = self.jobs[idx].phase == JobPhase::Decode;
            (!is_dec, slot)
        });
        for target in 0..order.len() {
            let want = order[target];
            if self.slot_jobs[target] == Some(want) {
                continue;
            }
            if let Some(rel) = self.slot_jobs[target + 1..self.b_used]
                .iter()
                .position(|x| *x == Some(want))
            {
                let other = target + 1 + rel;
                model.swap_slots(target, other)?;
                self.slot_jobs.swap(target, other);
                for pos in [target, other] {
                    if let Some(jid) = self.slot_jobs[pos]
                        && let Some(idx) = self.job_idx_by_id(jid)
                    {
                        self.jobs[idx].slot = pos;
                    }
                }
            }
        }
        self.refresh_b_counts();
        Ok(())
    }

    fn assign_slots(&mut self, model: &mut Qwen4Model, tok: &Tokenizer) -> Result<(), EngineError> {
        let mut guard = 0usize;
        while self.b_used < model.max_batch {
            guard += 1;
            if guard > model.max_batch * 32 {
                break;
            }
            let Some(pidx) = self.jobs.iter().position(|j| j.phase == JobPhase::Pending) else {
                break;
            };
            let slot = self.b_used;
            let (prompt_len, reused_parked, exact_logits) = {
                let j = &self.jobs[pidx];
                let pm = j.mm.is_none()
                    && !model.slot_meta[slot].mrope_present
                    && !model.slot_meta[slot].history.is_empty()
                    && model.slot_meta[slot].history.len() <= j.prompt.len()
                    && j.prompt.starts_with(&model.slot_meta[slot].history);
                if pm {
                    let r = model.slot_pos(slot);
                    let lg = if r == j.prompt.len() {
                        model.slot_last_logits(slot).map(<[f32]>::to_vec)
                    } else {
                        None
                    };
                    (j.prompt.len(), Some(r), lg)
                } else {
                    (j.prompt.len(), None, None)
                }
            };
            if let Some(reused) = reused_parked {
                self.jobs[pidx].cached_prefix = reused;
                self.jobs[pidx].slot = slot;
                self.slot_jobs[slot] = Some(self.jobs[pidx].id);
                self.b_used += 1;
                if reused == prompt_len {
                    let lg = exact_logits.ok_or_else(|| EngineError::new("驻留槽缺少 logits"))?;
                    self.jobs[pidx].phase = JobPhase::Decode;
                    let j = &mut self.jobs[pidx];
                    j.finish = j.state.consume_logits(&lg, tok, &j.out);
                } else {
                    self.jobs[pidx].phase = JobPhase::Prefill;
                }
            } else {
                model.release_and_clear_slot(slot)?;
                let id = self.jobs[pidx].id;
                self.jobs[pidx].phase = JobPhase::Prefill;
                self.jobs[pidx].slot = slot;
                self.slot_jobs[slot] = Some(id);
                self.b_used += 1;
            }
            self.compact_slots(model)?;
            if self.jobs.iter().any(|j| j.should_stop()) {
                self.reap_finished(model)?;
            }
        }
        Ok(())
    }

    fn prefill_job_ids(&mut self) -> Vec<u64> {
        let mut v = Vec::new();
        for s in self.b_decode..self.b_used {
            if let Some(Some(jid)) = self.slot_jobs.get(s).copied() {
                v.push(jid);
            }
        }
        let n = v.len();
        if n > 1 {
            let off = self.prefill_cursor % n;
            v.rotate_left(off);
            self.prefill_cursor = self.prefill_cursor.wrapping_add(1);
        }
        v
    }

    fn step_prefill(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
        chunk_cfg: usize,
    ) -> Result<(), EngineError> {
        let cap = model.prefill_scratch_cap();
        let budget = if self.b_decode == 0 {
            cap
        } else {
            chunk_cfg.clamp(128, cap)
        };
        let mut spent = 0usize;
        let mut passes = 0usize;
        loop {
            passes += 1;
            if passes > model.max_batch * 8 {
                break;
            }
            let ids = self.prefill_job_ids();
            if ids.is_empty() {
                break;
            }
            let mut progressed = false;
            for jid in ids {
                if spent >= budget {
                    break;
                }
                let Some(idx) = self.job_idx_by_id(jid) else {
                    continue;
                };
                if self.jobs[idx].phase != JobPhase::Prefill || self.jobs[idx].should_stop() {
                    continue;
                }
                let slot = self.jobs[idx].slot;
                let start = model.slot_pos(slot);
                let prompt_len = self.jobs[idx].prompt.len();
                if start >= prompt_len {
                    continue;
                }
                let count = (prompt_len - start).min(chunk_cfg).min(cap);
                let pages_now = ceil_pages(start);
                let pages_next = ceil_pages(start + count);
                let need_new = pages_next.saturating_sub(pages_now) + 1;
                let emergency = self.b_decode == 0;
                if model.pool_available(emergency) < need_new {
                    continue;
                }
                let chunk_tokens = self.jobs[idx].prompt[start..start + count].to_vec();
                let mm_view = self.jobs[idx].mm.as_ref().map(|m| MmPrefillData {
                    features: &m.features,
                    feat_row_at: &m.feat_row_at,
                    pos3: &m.pos3,
                    rope_delta: m.rope_delta,
                });
                let t0 = Instant::now();
                let logits =
                    model.prefill_slot_chunk(slot, &chunk_tokens, mm_view.as_ref(), emergency)?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                self.jobs[idx].prefill_ms += dt;
                spent += count;
                progressed = true;
                self.prefill_cursor = self.prefill_cursor.wrapping_add(1);
                if model.slot_pos(slot) >= prompt_len {
                    self.jobs[idx].phase = JobPhase::Decode;
                    let j = &mut self.jobs[idx];
                    j.finish = j.state.consume_logits(&logits, tok, &j.out);
                    self.jobs[idx].mm = None;
                }
            }
            self.compact_slots(model)?;
            if self.jobs.iter().any(|j| j.should_stop()) {
                self.reap_finished(model)?;
            }
            if !progressed || spent >= budget {
                break;
            }
        }
        Ok(())
    }

    fn step_decode(&mut self, model: &mut Qwen4Model, tok: &Tokenizer) -> Result<(), EngineError> {
        self.mark_ctx_overflow(model);
        if self.jobs.iter().any(|j| j.should_stop()) {
            self.reap_finished(model)?;
        }
        let b = self.b_decode;
        if b == 0 {
            return Ok(());
        }
        let mut feeds = Vec::with_capacity(b);
        for s in 0..b {
            let Some(jid) = self.slot_jobs[s] else {
                return Ok(());
            };
            let idx = self
                .job_idx_by_id(jid)
                .ok_or_else(|| EngineError::new("槽位任务索引丢失"))?;
            feeds.push(self.jobs[idx].state.pending_next);
        }
        let t0 = Instant::now();
        model.decode_batch_step(&feeds)?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.decode_busy_ms += dt;
        for s in 0..b {
            let Some(jid) = self.slot_jobs[s] else {
                continue;
            };
            let Some(idx) = self.job_idx_by_id(jid) else {
                continue;
            };
            self.jobs[idx].decode_ms += dt;
            let Some(lg) = model.slot_last_logits(s) else {
                return Err(EngineError::new("解码缺少行 logits"));
            };
            let j = &mut self.jobs[idx];
            j.finish = j.state.consume_logits(lg, tok, &j.out);
        }
        self.mark_ctx_overflow(model);
        self.reap_finished(model)?;
        Ok(())
    }

    pub fn pump(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
        chunk_cfg: usize,
    ) -> Result<bool, EngineError> {
        self.mark_cancelled();
        self.reap_finished(model)?;
        self.assign_slots(model, tok)?;
        self.step_prefill(model, tok, chunk_cfg)?;
        self.step_decode(model, tok)?;
        self.mark_cancelled();
        self.reap_finished(model)?;
        Ok(self.has_work())
    }
}

const fn ceil_pages(tokens: usize) -> usize {
    tokens.div_ceil(64)
}
