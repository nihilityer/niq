//! 调度器的槽位分配与前缀快照命中接入。

use crate::decision::JobKind;
use crate::error::EngineError;
use crate::qwen4::Qwen4Model;
use crate::tokenizer::Tokenizer;

use super::Scheduler;
use super::job::JobPhase;

impl Scheduler {
    fn state_prefix_busy(&self, pidx: usize, snap_on: bool) -> bool {
        let j = &self.jobs[pidx];
        if !snap_on || j.is_multimodal || j.prefix_ckpt_len < 64 {
            return false;
        }
        let p = j.prefix_ckpt_len;
        self.jobs.iter().any(|a| {
            a.id != j.id
                && a.phase == JobPhase::Prefill
                && !a.prefix_ckpt_saved
                && a.prompt.len() > p
                && j.prompt.len() > p
                && a.prompt[..p] == j.prompt[..p]
        })
    }

    pub(super) fn assign_slots(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
    ) -> Result<(), EngineError> {
        let mut guard = 0usize;
        while self.b_used < model.max_batch {
            guard += 1;
            if guard > model.max_batch * 32 {
                break;
            }
            let snap_on = model.snap_enabled();
            let mut found = None;
            for i in 0..self.jobs.len() {
                if self.jobs[i].phase == JobPhase::Pending && !self.state_prefix_busy(i, snap_on) {
                    found = Some(i);
                    break;
                }
            }
            let Some(pidx) = found else {
                break;
            };
            let slot = self.b_used;
            let is_gen = self.jobs[pidx].kind.is_generate();
            let is_dec = matches!(self.jobs[pidx].kind, JobKind::Decision(_));
            let (prompt_len, reused_parked) = {
                let j = &self.jobs[pidx];
                let pm = !j.is_multimodal
                    && !model.slot_meta[slot].mrope_present
                    && !model.slot_meta[slot].history.is_empty()
                    && model.slot_meta[slot].history.len() <= j.prompt.len()
                    && j.prompt.starts_with(&model.slot_meta[slot].history);
                let prompt_len = j.prompt.len();
                let reused = if pm {
                    let r = model.slot_pos(slot);
                    let ready = if r == prompt_len {
                        if is_gen {
                            model.slot_last_logits(slot).is_some()
                        } else {
                            model.slot_last_hidden(slot).is_some()
                        }
                    } else {
                        true
                    };
                    if ready { Some(r) } else { None }
                } else {
                    None
                };
                let reused_ok = reused.filter(|r| !is_dec || *r == prompt_len || r % 64 == 0);
                (prompt_len, reused_ok)
            };
            if let Some(reused) = reused_parked {
                tracing::info!(
                    job_id = self.jobs[pidx].id,
                    prompt_tokens = prompt_len,
                    reused_tokens = reused,
                    source = "slot",
                    "前缀缓存命中"
                );
                self.jobs[pidx].cached_prefix = reused;
                self.jobs[pidx].slot = slot;
                self.slot_jobs[slot] = Some(self.jobs[pidx].id);
                self.b_used += 1;
                if reused == prompt_len {
                    self.finish_prompt_done(model, tok, pidx)?;
                } else {
                    self.jobs[pidx].phase = JobPhase::Prefill;
                }
            } else {
                let snap_match = if model.snap_enabled() {
                    let mm_hash = self.jobs[pidx]
                        .mm
                        .as_ref()
                        .map(|m| crate::qwen4::MmHashRef {
                            pos3: &m.pos3,
                            feat_row_at: &m.feat_row_at,
                            row_digests: &m.row_digests,
                        });
                    model
                        .find_snapshot_for_prompt(&self.jobs[pidx].prompt, mm_hash)?
                        .filter(|m| {
                            !(is_dec && (m.token_len >= prompt_len || m.token_len % 64 != 0))
                        })
                } else {
                    None
                };
                let id = self.jobs[pidx].id;
                if let Some(m) = snap_match {
                    tracing::info!(
                        job_id = self.jobs[pidx].id,
                        prompt_tokens = prompt_len,
                        reused_tokens = m.token_len,
                        kind = m.kind,
                        source = if m.kind == 1 { "light_gpu" } else { "full" },
                        "前缀缓存命中"
                    );
                    if m.kind == 1 {
                        let r = model.restore_light_checkpoint(slot, &m);
                        model.release_snap_ref(m.id)?;
                        r?;
                        self.gpu_hit_tokens += u64::try_from(m.token_len).unwrap_or(0);
                        self.jobs[pidx].cached_prefix = m.token_len;
                        self.jobs[pidx].slot = slot;
                        self.slot_jobs[slot] = Some(id);
                        self.b_used += 1;
                        if m.token_len >= prompt_len {
                            self.finish_prompt_done(model, tok, pidx)?;
                        } else {
                            self.jobs[pidx].phase = JobPhase::Prefill;
                        }
                        self.compact_slots(model)?;
                        if self.jobs.iter().any(|j| j.should_stop()) {
                            self.reap_finished(model)?;
                        }
                        continue;
                    }
                    let plan = model.start_slot_restore(slot, &m)?;
                    self.jobs[pidx].cached_prefix = plan.token_len;
                    self.jobs[pidx].phase = JobPhase::Restore;
                    self.jobs[pidx].slot = slot;
                    self.jobs[pidx].restore = Some(plan);
                } else {
                    tracing::info!(
                        job_id = self.jobs[pidx].id,
                        prompt_tokens = prompt_len,
                        "前缀缓存未命中，走冷 prefill"
                    );
                    model.release_and_clear_slot(slot)?;
                    self.jobs[pidx].phase = JobPhase::Prefill;
                    self.jobs[pidx].slot = slot;
                }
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
}
