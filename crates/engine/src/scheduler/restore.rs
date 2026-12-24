//! 后台 SSD 快照恢复的进度推进与收尾。

use crate::error::EngineError;
use crate::qwen4::{KV_PAGE_TOKENS, Qwen4Model};
use crate::tokenizer::Tokenizer;

use super::Scheduler;
use super::job::JobPhase;

impl Scheduler {
    pub(super) fn progress_restores(
        &mut self,
        model: &mut Qwen4Model,
        tok: &Tokenizer,
    ) -> Result<(), EngineError> {
        while let Some((rid, tag, data)) = model.recv_restore_chunk()? {
            let target = self
                .jobs
                .iter_mut()
                .find(|j| j.restore.as_ref().is_some_and(|p| p.id == rid));
            if let Some(j) = target
                && !j.should_stop()
            {
                let slot = j.slot;
                let plan = j
                    .restore
                    .as_mut()
                    .ok_or_else(|| EngineError::new("恢复计划缺失"))?;
                model.scatter_restore_chunk(slot, plan, tag, &data)?;
            }
        }

        let ready_ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| !j.should_stop() && j.restore.as_ref().is_some_and(|p| p.remaining == 0))
            .map(|j| j.id)
            .collect();
        for jid in ready_ids {
            let Some(idx) = self.job_idx_by_id(jid) else {
                continue;
            };
            let Some(plan) = self.jobs[idx].restore.take() else {
                continue;
            };
            let sid = plan.snapshot_id;
            let gpu_pages = plan.gpu_cached_pages;
            let tlen = plan.token_len;
            let slot = self.jobs[idx].slot;
            model.finish_slot_restore(slot, &plan)?;
            model.release_snap_ref(sid)?;
            let gpu_toks = u64::try_from(gpu_pages * KV_PAGE_TOKENS).unwrap_or(0);
            let total_toks = u64::try_from(tlen).unwrap_or(0);
            self.gpu_hit_tokens += gpu_toks;
            self.ssd_hit_tokens += total_toks.saturating_sub(gpu_toks);
            self.jobs[idx].cached_prefix = tlen;
            if model.slot_pos(slot) >= self.jobs[idx].prompt.len() {
                self.jobs[idx].phase = JobPhase::Decode;
                let lg = model
                    .slot_last_logits(slot)
                    .ok_or_else(|| EngineError::new("恢复快照缺少 logits"))?
                    .to_vec();
                let j = &mut self.jobs[idx];
                j.finish = j.state.consume_logits(&lg, tok, &j.out);
                j.mm = None;
            } else {
                self.jobs[idx].phase = JobPhase::Prefill;
            }
        }

        let abort_ids: Vec<u64> = self
            .jobs
            .iter()
            .filter(|j| j.restore.is_some() && j.should_stop())
            .map(|j| j.id)
            .collect();
        for jid in abort_ids {
            let Some(idx) = self.job_idx_by_id(jid) else {
                continue;
            };
            if let Some(plan) = self.jobs[idx].restore.take() {
                let slot = self.jobs[idx].slot;
                model.abort_slot_restore(slot, &plan)?;
            }
        }
        self.compact_slots(model)?;
        Ok(())
    }
}
