//! 调度任务与单行采样输出状态机。

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;

use crate::decision::DecisionHead;
use crate::engine::{EngineEvent, FinishReason, JobKind, OwnedMmData};
use crate::qwen4::RestorePlan;
use crate::sampler::{SampleParams, Sampler};
use crate::tokenizer::{StreamDecoder, Tokenizer};

#[derive(Debug, Clone, Copy)]
pub struct SpecialIds {
    pub think_start: u32,
    pub think_end: u32,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
    pub eos: u32,
    pub pad: u32,
    pub eot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobPhase {
    Pending,
    Restore,
    Prefill,
    Decode,
}

pub struct RowOutputState {
    sampler: Sampler,
    decoder: StreamDecoder,
    content_all: String,
    in_think: bool,
    grammar: Option<llguidance::TokenParser>,
    pub completion_tokens: usize,
    pub pending_next: u32,
    max_new: usize,
    stop: Vec<String>,
    ids: SpecialIds,
}

impl std::fmt::Debug for RowOutputState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowOutputState")
            .field("completion_tokens", &self.completion_tokens)
            .finish_non_exhaustive()
    }
}

impl RowOutputState {
    pub fn new(
        sample: SampleParams,
        seed: u64,
        last_prompt_tok: u32,
        stop: Vec<String>,
        max_new: usize,
        ids: SpecialIds,
    ) -> Self {
        Self {
            sampler: Sampler::new(sample, seed),
            decoder: StreamDecoder::new(),
            content_all: String::new(),
            in_think: last_prompt_tok == ids.think_start,
            grammar: None,
            completion_tokens: 0,
            pending_next: 0,
            max_new: max_new.max(1),
            stop,
            ids,
        }
    }

    pub fn set_grammar(&mut self, parser: llguidance::TokenParser) {
        self.grammar = Some(parser);
    }

    pub fn consume_logits(
        &mut self,
        logits: &[f32],
        tok: &Tokenizer,
        out: &mpsc::Sender<EngineEvent>,
    ) -> Result<Option<FinishReason>, crate::error::EngineError> {
        if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
            return Err(crate::error::EngineError::new("logits 为空或含非有限值"));
        }
        if let Some(g) = self.grammar.as_mut() {
            let mask = g
                .compute_mask()
                .map_err(|e| crate::error::EngineError::new(format!("约束掩码失败: {e}")))?;
            let mut allowed = Vec::with_capacity(4096);
            mask.iter_set_entries(|i| {
                if let Ok(t) = u32::try_from(i) {
                    allowed.push(t);
                }
            });
            if allowed.is_empty() {
                return Err(crate::error::EngineError::new("约束掩码为空"));
            }
            let t = self.sampler.sample_allowed(logits, &allowed);
            g.consume_token(t)
                .map_err(|e| crate::error::EngineError::new(format!("约束推进失败: {e}")))?;
            self.pending_next = t;
        } else {
            self.pending_next = self.sampler.sample(logits);
        }
        Ok(self.process_pending(tok, out))
    }

    #[must_use]
    pub const fn is_plain_greedy(&self) -> bool {
        self.grammar.is_none()
            && (!self.sampler.params.temperature.is_finite()
                || self.sampler.params.temperature <= 1e-6)
    }

    pub fn consume_greedy_token(
        &mut self,
        token: u32,
        nonfinite: bool,
        tok: &Tokenizer,
        out: &mpsc::Sender<EngineEvent>,
    ) -> Result<Option<FinishReason>, crate::error::EngineError> {
        if nonfinite {
            return Err(crate::error::EngineError::new("logits 为空或含非有限值"));
        }
        self.pending_next = token;
        Ok(self.process_pending(tok, out))
    }

    fn emit_text(&self, out: &mpsc::Sender<EngineEvent>, text: String, reasoning: bool) -> bool {
        out.send(EngineEvent::Text { text, reasoning }).is_ok()
    }

    fn process_pending(
        &mut self,
        tok: &Tokenizer,
        out: &mpsc::Sender<EngineEvent>,
    ) -> Option<FinishReason> {
        if self.completion_tokens >= self.max_new {
            let tail = self.decoder.flush();
            if !tail.is_empty() {
                let _ = self.emit_text(out, tail, self.in_think);
            }
            return Some(FinishReason::Length);
        }
        let tok_id = self.pending_next;
        self.completion_tokens += 1;
        if tok_id == self.ids.eos || tok_id == self.ids.pad || tok_id == self.ids.eot {
            return Some(FinishReason::Stop);
        }
        if !self.in_think
            && (tok_id == self.ids.tool_call_start || tok_id == self.ids.tool_call_end)
        {
            let tail = self.decoder.flush();
            if !tail.is_empty() && !self.emit_text(out, tail, false) {
                return Some(FinishReason::Cancelled);
            }
            let tag = if tok_id == self.ids.tool_call_start {
                "<tool_call>"
            } else {
                "</tool_call>"
            };
            if !self.emit_text(out, tag.to_owned(), false) {
                return Some(FinishReason::Cancelled);
            }
            return None;
        }
        if tok_id == self.ids.think_start || tok_id == self.ids.think_end {
            let tail = self.decoder.flush();
            if !tail.is_empty() && !self.emit_text(out, tail, self.in_think) {
                return Some(FinishReason::Cancelled);
            }
            self.in_think = tok_id == self.ids.think_start;
            return None;
        }

        let raw = tok.decode_bytes(&[tok_id], true);
        let piece = self.decoder.push(&raw);
        if !self.in_think && !piece.is_empty() {
            let cand = format!("{}{}", self.content_all, piece);
            let found = self
                .stop
                .iter()
                .filter(|s| !s.is_empty())
                .filter_map(|s| cand.find(s.as_str()))
                .min();
            if let Some(pos) = found {
                let base_len = self.content_all.len();
                let keep = pos.saturating_sub(base_len).min(piece.len());
                let keep_floor = (0..=keep)
                    .rev()
                    .find(|i| piece.is_char_boundary(*i))
                    .unwrap_or(0);
                let prefix = &piece[..keep_floor];
                if !prefix.is_empty() && !self.emit_text(out, prefix.to_owned(), false) {
                    return Some(FinishReason::Cancelled);
                }
                return Some(FinishReason::Stop);
            }
            self.content_all.push_str(&piece);
        }
        if !piece.is_empty() && !self.emit_text(out, piece, self.in_think) {
            return Some(FinishReason::Cancelled);
        }
        None
    }
}

pub struct Job {
    pub id: u64,
    pub kind: JobKind,
    pub decision_head: Option<Arc<DecisionHead>>,
    pub prefix_ckpt_len: usize,
    pub prefix_ckpt_saved: bool,
    pub prompt: Vec<u32>,
    pub is_multimodal: bool,
    pub mm: Option<OwnedMmData>,
    pub restore: Option<RestorePlan>,
    pub cancel: Arc<AtomicBool>,
    pub out: mpsc::Sender<EngineEvent>,
    pub phase: JobPhase,
    pub slot: usize,
    pub prefill_stall_since: Option<std::time::Instant>,
    pub cached_prefix: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: Option<FinishReason>,
    pub error: Option<String>,
    pub state: RowOutputState,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("id", &self.id)
            .field("phase", &self.phase)
            .field("slot", &self.slot)
            .finish_non_exhaustive()
    }
}

impl Job {
    pub const fn summary(&self, finish: FinishReason) -> crate::engine::GenSummary {
        crate::engine::GenSummary {
            prompt_tokens: self.prompt.len(),
            completion_tokens: self.state.completion_tokens,
            cached_prefix_tokens: self.cached_prefix,
            prefill_ms: self.prefill_ms,
            decode_ms: self.decode_ms,
            finish_reason: finish,
        }
    }

    pub fn should_stop(&self) -> bool {
        self.finish.is_some()
            || self.error.is_some()
            || self.cancel.load(std::sync::atomic::Ordering::Relaxed)
    }
}
