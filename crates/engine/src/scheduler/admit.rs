//! 调度器的槽位分配与前缀快照命中接入。

use crate::decision::JobKind;
use crate::error::EngineError;
use crate::qwen4::Qwen4Model;
use crate::qwen4::SnapMatch;
use crate::tokenizer::Tokenizer;

use super::Scheduler;
use super::job::JobPhase;

impl Scheduler {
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
            let Some(pidx) = self.next_pending_idx(model.snap_enabled()) else {
                break;
            };
            self.admit_one(model, tok, pidx)?;
            self.compact_slots(model)?;
            if self.jobs.iter().any(|j| j.should_stop()) {
                self.reap_finished(model)?;
            }
        }
        Ok(())
    }

    fn next_pending_idx(&self, snap_on: bool) -> Option<usize> {
        self.jobs
            .iter()
            .position(|j| j.phase == JobPhase::Pending && !self.state_prefix_busy_job(j, snap_on))
    }

    fn state_prefix_busy_job(&self, j: &super::job::Job, snap_on: bool) -> bool {
        if !snap_on || j.prefix_ckpt_len < 64 {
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

    fn parked_reuse(&self, model: &Qwen4Model, slot: usize, pidx: usize) -> Option<usize> {
        let j = &self.jobs[pidx];
        let prompt_len = j.prompt.len();
        let pm = !j.is_multimodal
            && !model.slot_meta[slot].mrope_present
            && !model.slot_meta[slot].history.is_empty()
            && model.slot_meta[slot].history.len() <= prompt_len
            && j.prompt.starts_with(&model.slot_meta[slot].history);
        if !pm {
            return None;
        }
        let r = model.slot_pos(slot);
        let ready = if r == prompt_len {
            if j.kind.is_generate() {
                model.slot_last_logits(slot).is_some()
            } else {
                model.slot_last_hidden(slot).is_some()
            }
        } else {
            true
        };
        if !ready {
            return None;
        }
        let is_dec = matches!(j.kind, JobKind::Decision(_));
        if is_dec && r != prompt_len && !r.is_multiple_of(64) {
            return None;
        }
        Some(r)
    }

    fn admit_one(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
        pidx: usize,
    ) -> Result<(), EngineError> {
        let slot = self.b_used;
        let prompt_len = self.jobs[pidx].prompt.len();
        if let Some(reused) = self.parked_reuse(model, slot, pidx) {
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
            return Ok(());
        }
        let snap_match = if model.snap_enabled() {
            let is_dec = matches!(self.jobs[pidx].kind, JobKind::Decision(_));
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
                    if is_dec {
                        m.token_len < prompt_len && m.token_len.is_multiple_of(64)
                    } else if mm_hash.is_some() {
                        m.token_len > 0
                            && (m.token_len >= prompt_len || m.token_len.is_multiple_of(64))
                    } else {
                        m.token_len > 0
                    }
                })
        } else {
            None
        };
        self.admit_from_snap(model, tok, pidx, slot, prompt_len, snap_match)
    }

    fn admit_from_snap(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
        pidx: usize,
        slot: usize,
        prompt_len: usize,
        snap_match: Option<SnapMatch>,
    ) -> Result<(), EngineError> {
        let id = self.jobs[pidx].id;
        if let Some(m) = snap_match {
            tracing::info!(
                job_id = id,
                prompt_tokens = prompt_len,
                reused_tokens = m.token_len,
                kind = m.kind,
                source = if m.kind == 1 { "light_gpu" } else { "full" },
                "前缀缓存命中"
            );
            if m.kind == 1 {
                return self.admit_light(model, tok, pidx, slot, &m);
            }
            let plan = model.start_slot_restore(slot, &m)?;
            self.jobs[pidx].cached_prefix = plan.token_len;
            self.jobs[pidx].phase = JobPhase::Restore;
            self.jobs[pidx].slot = slot;
            self.jobs[pidx].restore = Some(plan);
        } else {
            tracing::info!(
                job_id = id,
                prompt_tokens = prompt_len,
                "前缀缓存未命中，走冷 prefill"
            );
            model.release_and_clear_slot(slot)?;
            self.jobs[pidx].phase = JobPhase::Prefill;
            self.jobs[pidx].slot = slot;
        }
        self.slot_jobs[slot] = Some(id);
        self.b_used += 1;
        Ok(())
    }

    fn admit_light(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
        pidx: usize,
        slot: usize,
        m: &SnapMatch,
    ) -> Result<(), EngineError> {
        let prompt_len = self.jobs[pidx].prompt.len();
        let r = model.restore_light_checkpoint(slot, m);
        model.release_snap_ref(m.id)?;
        r?;
        self.gpu_hit_tokens += u64::try_from(m.token_len).unwrap_or(0);
        self.jobs[pidx].cached_prefix = m.token_len;
        self.jobs[pidx].slot = slot;
        self.slot_jobs[slot] = Some(self.jobs[pidx].id);
        self.b_used += 1;
        if m.token_len >= prompt_len {
            self.finish_prompt_done(model, tok, pidx)?;
        } else {
            self.jobs[pidx].phase = JobPhase::Prefill;
        }
        Ok(())
    }
}
