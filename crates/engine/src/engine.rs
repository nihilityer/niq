//! 对外高层推理引擎门面。

use crate::chat::{Message, TemplateOptions, encode_chat};
use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::qwen4::Qwen4Model;
use crate::qwen4::SessionCheckpoint;
use crate::sampler::{SampleParams, Sampler};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use nihility_iq_gguf::format::ModelGguf;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// 引擎配置。
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// 模型首分片路径
    pub model_path: PathBuf,
    /// 最大上下文长度
    pub max_ctx: usize,
    /// 显存专家缓存预算（GB，0 表示纯 CPU 专家）
    pub expert_cache_gb: f64,
    /// 默认采样参数
    pub sample: SampleParams,
    /// 随机种子
    pub seed: u64,
}

/// 结束原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// 命中结束 token 或停止串
    Stop,
    /// 达到生成长度上限
    Length,
    /// 调用方取消
    Cancelled,
}

impl FinishReason {
    /// 接口字符串形式。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// 生成统计。
#[derive(Debug, Clone, Copy)]
pub struct GenSummary {
    /// 提示 token 数
    pub prompt_tokens: usize,
    /// 生成 token 数
    pub completion_tokens: usize,
    /// 复用的前缀 token 数
    pub cached_prefix_tokens: usize,
    /// 预填充毫秒
    pub prefill_ms: f64,
    /// 解码毫秒
    pub decode_ms: f64,
    /// 结束原因
    pub finish_reason: FinishReason,
}

/// 推理引擎。
pub struct Engine {
    model: Qwen4Model,
    tok: Tokenizer,
    default_sample: SampleParams,
    seed: u64,
    req_counter: u64,
    ckpt: Option<SessionCheckpoint>,
    think_start: u32,
    think_end: u32,
    eos_primary: u32,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("max_ctx", &self.model.position())
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// 加载模型并初始化引擎。
    ///
    /// # Errors
    /// GGUF 缺失、GPU 初始化或权重加载失败时返回错误。
    pub fn load(cfg: &EngineConfig) -> Result<Self, EngineError> {
        let gguf = Arc::new(ModelGguf::open(&cfg.model_path).map_err(EngineError::from)?);
        let mcfg = ModelConfig::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let think_start = tok.special_id("<think>")?;
        let think_end = tok.special_id("</think>")?;
        let eos_primary = tok.eos_id;
        let model = Qwen4Model::load(&cfg.model_path, mcfg, cfg.max_ctx, cfg.expert_cache_gb)?;
        Ok(Self {
            model,
            tok,
            default_sample: cfg.sample,
            seed: cfg.seed,
            req_counter: 0,
            ckpt: None,
            think_start,
            think_end,
            eos_primary,
        })
    }

    /// 当前已处理位置。
    #[must_use]
    pub const fn position(&self) -> usize {
        self.model.position()
    }

    /// 分词器引用。
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// 将对话消息按模板编码为 token。
    ///
    /// # Errors
    /// 模板参数或内容非法时返回错误。
    pub fn encode_messages(
        &self,
        messages: &[Message],
        opts: &TemplateOptions,
    ) -> Result<Vec<u32>, EngineError> {
        encode_chat(&self.tok, messages, opts)
    }

    /// 清空会话与前缀缓存。
    ///
    /// # Errors
    /// GPU 状态清零失败时返回错误。
    pub fn reset_session(&mut self) -> Result<(), EngineError> {
        self.model.reset()?;
        self.ckpt = None;
        Ok(())
    }

    /// 流式生成文本。
    ///
    /// 回调参数为 `(文本增量, 是否属于思考内容)`，返回 `false` 表示请求取消。
    ///
    /// # Errors
    /// 上下文超限或 GPU 前向失败时返回错误。
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[u32],
        params: Option<SampleParams>,
        max_new: usize,
        stop: &[String],
        mut on_delta: F,
    ) -> Result<GenSummary, EngineError>
    where
        F: FnMut(&str, bool) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(EngineError::new("提示 token 序列不能为空"));
        }
        self.req_counter = self.req_counter.wrapping_add(1);
        let mut reused = 0usize;
        if let Some(ck) = &self.ckpt {
            let ck_len = ck.history().len();
            if ck_len > 0
                && ck_len < prompt_ids.len()
                && self.model.position() == ck_len
                && prompt_ids.starts_with(ck.history())
            {
                self.model.restore_checkpoint(ck)?;
                reused = ck_len;
            }
        }
        if reused == 0 {
            self.model.reset()?;
        }

        let t0 = Instant::now();
        let logits = self.model.prefill(&prompt_ids[reused..])?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let sample_p = params.unwrap_or(self.default_sample);
        let mut sampler = Sampler::new(sample_p, self.seed.wrapping_add(self.req_counter));
        let last_tok = prompt_ids.last().copied().unwrap_or(0);
        let mut in_think = last_tok == self.think_start;
        let mut decoder = StreamDecoder::new();
        let mut completion_tokens = 0usize;
        let mut finish = FinishReason::Length;
        let mut stop_hit = false;

        let greedy = sample_p.temperature <= 1e-6;
        let t1 = Instant::now();
        let mut next = sampler.sample(&logits);
        let mut content_all = String::new();
        while completion_tokens < max_new {
            let tok_id = next;
            completion_tokens += 1;

            if tok_id == self.eos_primary
                || tok_id == self.tok.pad_id
                || tok_id == self.tok.special_id("<|endoftext|>").unwrap_or(248044)
            {
                if !greedy {
                    drop(self.model.step(tok_id)?);
                }
                finish = FinishReason::Stop;
                stop_hit = true;
                break;
            }

            if tok_id == self.think_start || tok_id == self.think_end {
                let tail = decoder.flush();
                if !tail.is_empty() && !on_delta(&tail, in_think) {
                    finish = FinishReason::Cancelled;
                    break;
                }
                in_think = tok_id == self.think_start;
                next = if greedy {
                    self.model.step_greedy(tok_id)?
                } else {
                    let l = self.model.step(tok_id)?;
                    sampler.sample(&l)
                };
                continue;
            }

            let raw = self.tok.decode_bytes(&[tok_id], true);
            let piece = decoder.push(&raw);
            if !in_think && !piece.is_empty() {
                let cand = format!("{content_all}{piece}");
                let found = stop
                    .iter()
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| cand.find(s.as_str()))
                    .min();
                if let Some(pos) = found {
                    let base_len = content_all.len();
                    let keep = pos.saturating_sub(base_len).min(piece.len());
                    let keep_floor = (0..=keep)
                        .rev()
                        .find(|i| piece.is_char_boundary(*i))
                        .unwrap_or(0);
                    let prefix = &piece[..keep_floor];
                    if !prefix.is_empty() && !on_delta(prefix, false) {
                        finish = FinishReason::Cancelled;
                    } else {
                        finish = FinishReason::Stop;
                    }
                    stop_hit = true;
                    break;
                }
                content_all.push_str(&piece);
            }
            if !piece.is_empty() && !on_delta(&piece, in_think) {
                finish = FinishReason::Cancelled;
                break;
            }
            next = if greedy {
                self.model.step_greedy(tok_id)?
            } else {
                let l = self.model.step(tok_id)?;
                sampler.sample(&l)
            };
        }

        if !stop_hit && finish == FinishReason::Length {
            let tail = decoder.flush();
            if !tail.is_empty() {
                let _ = on_delta(&tail, in_think);
            }
        }

        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        self.ckpt = Some(self.model.save_checkpoint()?);
        Ok(GenSummary {
            prompt_tokens: prompt_ids.len(),
            completion_tokens,
            cached_prefix_tokens: reused,
            prefill_ms,
            decode_ms,
            finish_reason: finish,
        })
    }

    /// 专家缓存槽位数与已分配显存字节数。
    #[must_use]
    pub fn cache_mem_info(&self) -> (usize, usize) {
        (
            self.model.expert_slots_per_layer(),
            self.model.allocated_device_bytes(),
        )
    }

    /// 最近一次单步缓存命中率与平均速度指标。
    #[must_use]
    pub const fn hit_rate(&self) -> f64 {
        self.model.last_hit_rate()
    }

    /// 获取最近单步的分项耗时（毫秒）。
    #[must_use]
    pub const fn last_step_breakdown(&self) -> [f64; 4] {
        [
            self.model.last_stats().step_ms,
            self.model.last_stats().gpu_wait_ms,
            self.model.last_stats().plan_ms,
            self.model.last_stats().cpu_expert_ms,
        ]
    }

    /// 预填充分项耗时（GPU 等待、CPU 专家计算毫秒）。
    #[must_use]
    pub const fn prefill_breakdown_ms(&self) -> [f64; 2] {
        self.model.prefill_breakdown_ms()
    }

    /// 最近一次单步耗时。
    #[must_use]
    pub const fn last_step_ms(&self) -> f64 {
        self.model.last_stats().step_ms
    }
}
