//! 任务收尾处理。

use crate::decision::{DecisionJobSpec, build_answer};
use crate::engine::{DecisionOutput, EngineEvent, FinishReason, JobKind};
use crate::error::EngineError;
use crate::qwen4::Qwen4Model;
use crate::tokenizer::Tokenizer;

use super::Scheduler;
use super::job::JobPhase;

impl Scheduler {
    pub(super) fn finish_prompt_done(
        &mut self,
        model: &Qwen4Model,
        tok: &Tokenizer,
        idx: usize,
    ) -> Result<(), EngineError> {
        let slot = self.jobs[idx].slot;
        match self.jobs[idx].kind.clone() {
            JobKind::Generate => {
                let lg = model
                    .slot_last_logits(slot)
                    .ok_or_else(|| EngineError::new("任务完成缺少 logits"))?
                    .to_vec();
                self.jobs[idx].phase = JobPhase::Decode;
                let out = self.jobs[idx].out.clone();
                match self.jobs[idx].state.consume_logits(&lg, tok, &out) {
                    Ok(f) => self.jobs[idx].finish = f,
                    Err(e) => self.jobs[idx].error = Some(e.message),
                }
                self.jobs[idx].mm = None;
            }
            JobKind::Decision(dspec) => {
                self.finish_decision(model, idx, &dspec);
            }
        }
        Ok(())
    }

    fn finish_decision(&mut self, model: &Qwen4Model, idx: usize, dspec: &DecisionJobSpec) {
        let slot = self.jobs[idx].slot;
        let result = self.build_decision_output(model, idx, slot, dspec);
        let j = &mut self.jobs[idx];
        j.mm = None;
        match result {
            Ok(output) => {
                j.finish = if j.out.send(EngineEvent::Decision { output }).is_ok() {
                    Some(FinishReason::Stop)
                } else {
                    Some(FinishReason::Cancelled)
                };
            }
            Err(e) => {
                j.error = Some(e.message);
            }
        }
    }

    fn build_decision_output(
        &self,
        model: &Qwen4Model,
        idx: usize,
        slot: usize,
        dspec: &DecisionJobSpec,
    ) -> Result<DecisionOutput, EngineError> {
        let h = model
            .slot_last_hidden(slot)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| EngineError::new("决策任务缺少末尾 hidden"))?;
        if dspec.export_hidden {
            if h.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::new("hidden 含非有限值"));
            }
            return Ok(DecisionOutput {
                answer: None,
                hidden: Some(h),
            });
        }
        let head = self.jobs[idx]
            .decision_head
            .as_ref()
            .ok_or_else(|| EngineError::new("决策任务缺少决策头"))?;
        let logits = head.logits(&h, &dspec.active_slots)?;
        let answer = build_answer(
            dspec.q_type,
            &logits,
            head.temperature(dspec.q_type),
            &dspec.choice_keys,
            &dspec.levels,
        )?;
        Ok(DecisionOutput {
            answer: Some(answer),
            hidden: Some(h),
        })
    }
}
