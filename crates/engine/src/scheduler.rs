//! 分块 prefill 与批解码交错的连续批调度器。

mod admit;
mod decision_done;
mod job;
mod restore;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use job::{Job, JobPhase};

use std::sync::Arc;

use crate::decision::DecisionHead;
use crate::engine::{EngineEvent, EngineJobSpec, FinishReason};
use crate::error::EngineError;
use crate::qwen4::{MmPrefillData, Qwen4Model};
use crate::tokenizer::Tokenizer;

pub use job::SpecialIds;

const PREFILL_STALL_TIMEOUT: Duration = Duration::from_secs(30);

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
    gpu_hit_tokens: u64,
    ssd_hit_tokens: u64,
    grammar_env: Option<crate::grammar::GrammarEnv>,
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
            gpu_hit_tokens: 0,
            ssd_hit_tokens: 0,
            grammar_env: None,
        }
    }

    pub const fn has_work(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub fn set_grammar_env(&mut self, env: crate::grammar::GrammarEnv) {
        self.grammar_env = Some(env);
    }

    pub fn enqueue(
        &mut self,
        spec: EngineJobSpec,
        heads: &[Arc<DecisionHead>],
    ) -> Result<u64, EngineError> {
        let grammar_parser = match &spec.json_schema {
            Some(sch) => {
                let env = self
                    .grammar_env
                    .as_ref()
                    .ok_or_else(|| EngineError::new("约束环境未初始化"))?;
                Some(env.parser_for(sch)?)
            }
            None => None,
        };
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
        let mut state = state;
        if let Some(gp) = grammar_parser {
            state.set_grammar(gp);
        }
        let decision_head = match &spec.kind {
            crate::engine::JobKind::Generate => None,
            crate::engine::JobKind::Decision(dspec) => {
                if dspec.export_hidden {
                    None
                } else {
                    heads.get(dspec.head_idx).cloned()
                }
            }
        };
        let prefix_ckpt_len = if matches!(&spec.kind, crate::engine::JobKind::Decision(d) if d.export_hidden)
        {
            0
        } else {
            let raw = spec.state_prefix_len.unwrap_or(0);
            (raw / 64) * 64
        };
        self.jobs.push(Job {
            id,
            kind: spec.kind,
            decision_head,
            prefix_ckpt_len,
            prefix_ckpt_saved: false,
            prompt: spec.prompt_ids,
            is_multimodal: spec.mm.is_some(),
            mm: spec.mm,
            restore: None,
            cancel: spec.cancel,
            out: spec.out,
            phase: JobPhase::Pending,
            slot: 0,
            prefill_stall_since: None,
            cached_prefix: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            finish: None,
            error: None,
            state,
        });
        Ok(id)
    }

    pub fn clear(&mut self) {
        self.jobs.clear();
        self.slot_jobs.fill(None);
        self.b_decode = 0;
        self.b_used = 0;
        self.prefill_cursor = 0;
        self.decode_busy_ms = 0.0;
        self.gpu_hit_tokens = 0;
        self.ssd_hit_tokens = 0;
    }

    pub const fn active_and_batch(&self) -> (usize, usize) {
        (self.jobs.len(), self.b_decode)
    }

    pub const fn decode_busy_ms(&self) -> f64 {
        self.decode_busy_ms
    }

    pub const fn cache_hits(&self) -> (u64, u64) {
        (self.gpu_hit_tokens, self.ssd_hit_tokens)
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
            let failed = job.error.is_some();
            if let Some(msg) = job.error.take() {
                drop(job.out.send(EngineEvent::Failed { message: msg }));
            } else {
                let finish = job.finish.unwrap_or(FinishReason::Cancelled);
                let summary = job.summary(finish);
                drop(job.out.send(EngineEvent::Done { summary }));
            }
            if self.slot_jobs.iter().flatten().any(|&jid| jid == id) {
                let slot = job.slot;
                if !failed
                    && job.prefix_ckpt_len == 0
                    && job.kind.is_generate()
                    && model.slot_pos(slot) >= 16
                {
                    let _ = model.save_full_snapshot(slot)?;
                }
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
        let budget = chunk_cfg.clamp(128, cap);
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
                let is_gen = self.jobs[idx].kind.is_generate();
                let want_prefix = model.snap_enabled()
                    && self.jobs[idx].prefix_ckpt_len.is_multiple_of(64)
                    && self.jobs[idx].prefix_ckpt_len > start
                    && self.jobs[idx].prefix_ckpt_len < prompt_len
                    && !self.jobs[idx].prefix_ckpt_saved;
                let stage_end = if want_prefix {
                    self.jobs[idx].prefix_ckpt_len
                } else {
                    prompt_len
                };
                let count = (stage_end - start).min(chunk_cfg).min(cap);
                let pages_now = ceil_pages(start);
                let pages_next = ceil_pages(start + count);
                let need_new = pages_next.saturating_sub(pages_now) + 1;
                let emergency = self.b_decode == 0;
                if model.pool_available(emergency) < need_new {
                    self.reclaim_idle_resident_slots(model)?;
                    if model.pool_available(emergency) < need_new {
                        let since = self.jobs[idx]
                            .prefill_stall_since
                            .get_or_insert_with(Instant::now);
                        if since.elapsed() >= PREFILL_STALL_TIMEOUT {
                            self.jobs[idx].error = Some("KV 页不足，prefill 等待超时".to_owned());
                        }
                        continue;
                    }
                }
                self.jobs[idx].prefill_stall_since = None;
                let chunk_tokens = self.jobs[idx].prompt[start..start + count].to_vec();
                let mm_view = self.jobs[idx].mm.as_ref().map(|m| MmPrefillData {
                    features: &m.features,
                    feat_row_at: &m.feat_row_at,
                    row_digests: &m.row_digests,
                    pos3: &m.pos3,
                    rope_delta: m.rope_delta,
                });
                let will_save_prefix = want_prefix && (start + count >= stage_end);
                let t0 = Instant::now();
                model.prefill_slot_chunk(
                    slot,
                    &chunk_tokens,
                    mm_view.as_ref(),
                    emergency,
                    is_gen || will_save_prefix,
                )?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                self.jobs[idx].prefill_ms += dt;
                let now_pos = model.slot_pos(slot);
                if is_gen && now_pos < prompt_len && now_pos.is_multiple_of(64) {
                    let _ = model.save_light_checkpoint(slot)?;
                }
                if will_save_prefix {
                    if now_pos >= 16 {
                        let _ = model.save_full_snapshot(slot)?;
                    }
                    self.jobs[idx].prefix_ckpt_saved = true;
                }
                spent += count;
                progressed = true;
                self.prefill_cursor = self.prefill_cursor.wrapping_add(1);
                if now_pos >= prompt_len {
                    self.finish_prompt_done(model, tok, idx)?;
                    if is_gen && now_pos >= 16 {
                        let _ = model.save_full_snapshot(slot)?;
                    }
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

    fn reclaim_idle_resident_slots(&mut self, model: &mut Qwen4Model) -> Result<(), EngineError> {
        for s in 0..model.max_batch {
            if self.slot_jobs.get(s).copied().flatten().is_some() {
                continue;
            }
            if model.slot_meta[s].page_ids.is_empty() && model.slot_meta[s].history.is_empty() {
                continue;
            }
            model.release_and_clear_slot(s)?;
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
        let mut all_greedy = true;
        for s in 0..b {
            let Some(jid) = self.slot_jobs[s] else {
                return Ok(());
            };
            let idx = self
                .job_idx_by_id(jid)
                .ok_or_else(|| EngineError::new("槽位任务索引丢失"))?;
            feeds.push(self.jobs[idx].state.pending_next);
            if !self.jobs[idx].state.is_plain_greedy() {
                all_greedy = false;
            }
        }
        let t0 = Instant::now();
        model.decode_batch_step(&feeds, all_greedy)?;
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
            let out = self.jobs[idx].out.clone();
            if all_greedy {
                let (tok_id, nonfinite) = model.greedy_step_result(s);
                match self.jobs[idx]
                    .state
                    .consume_greedy_token(tok_id, nonfinite, tok, &out)
                {
                    Ok(f) => self.jobs[idx].finish = f,
                    Err(e) => self.jobs[idx].error = Some(e.message),
                }
            } else {
                let Some(lg) = model.slot_last_logits(s) else {
                    return Err(EngineError::new("解码缺少行 logits"));
                };
                match self.jobs[idx].state.consume_logits(lg, tok, &out) {
                    Ok(f) => self.jobs[idx].finish = f,
                    Err(e) => self.jobs[idx].error = Some(e.message),
                }
            }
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
        model.poll_snap_acks()?;
        self.mark_cancelled();
        self.reap_finished(model)?;
        self.progress_restores(model, tok)?;
        self.assign_slots(model, tok)?;
        self.progress_restores(model, tok)?;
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
