//! 对外高层推理引擎门面（统一走连续批调度器）。

use crate::chat::{Message, TemplateOptions, encode_chat};

mod decision_api;
mod mm;
mod types;
use crate::config::ModelConfig;
use crate::decision::DecisionHead;
pub use crate::decision::{DecisionJobSpec, DecisionOutput, JobKind};
use crate::error::EngineError;
use crate::qwen4::Qwen4Model;
use crate::sampler::SampleParams;
use crate::scheduler::{Scheduler, SpecialIds};
use crate::tokenizer::Tokenizer;
use crate::vision::{ExpandedChat, MultimodalRequest};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

/// 调度与分页池指标。
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct SchedulerMetrics {
    /// 活跃任务数
    pub active_jobs: usize,
    /// 解码批大小
    pub decode_batch: usize,
    /// KV 池总页数
    pub pool_pages_total: usize,
    /// KV 池空闲页数
    pub pool_pages_free: usize,
    /// KV 池缓存页数
    pub pool_pages_cached: usize,
    /// 解码占用毫秒
    pub decode_busy_ms: f64,
    /// GPU 页缓存命中 token 数
    pub gpu_hit_tokens: u64,
    /// SSD 恢复命中 token 数
    pub ssd_hit_tokens: u64,
    /// SSD 快照条目数
    pub ssd_entries: usize,
}

/// 引擎配置。
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// 原生模型目录路径
    pub model_path: PathBuf,
    /// 最大上下文长度
    pub max_ctx: usize,
    /// 显存专家缓存预算上限（GB）
    pub expert_cache_gb: f64,
    /// 默认采样参数
    pub sample: SampleParams,
    /// 随机种子
    pub seed: u64,
    /// 最大并发批大小（1..=4）
    pub max_batch: usize,
    /// 有解码负载时的单块 prefill token 数
    pub prefill_chunk: usize,
    /// KV 分页池显存预算（GB，0 为自动）
    pub kv_pool_gb: f64,
    /// KV 快照目录（可选）
    pub kv_cache_dir: Option<PathBuf>,
    /// KV 快照磁盘预算（GB，0 关闭）
    pub kv_cache_gb: f64,
}

pub use types::{FinishReason, GenSummary};

/// 多模态已展开的 prefill 数据。
#[derive(Debug, Clone)]
pub struct OwnedMmData {
    /// 图像特征
    pub features: Vec<u16>,
    /// 特征行索引
    pub feat_row_at: Vec<i32>,
    /// 特征行内容摘要
    pub row_digests: Vec<[u8; 32]>,
    /// 三维位置
    pub pos3: Vec<[i32; 3]>,
    /// `RoPE` 偏移
    pub rope_delta: i32,
}

/// 调度事件。
#[derive(Debug, Clone)]
pub enum EngineEvent {
    /// 决策前向结果
    Decision {
        /// 决策输出负载
        output: DecisionOutput,
    },
    /// 文本增量
    Text {
        /// 文本内容
        text: String,
        /// 是否思考内容
        reasoning: bool,
    },
    /// 生成结束
    Done {
        /// 统计摘要
        summary: GenSummary,
    },
    /// 请求失败
    Failed {
        /// 错误说明
        message: String,
    },
}

/// 并发调度任务输入。
#[derive(Debug)]
pub struct EngineJobSpec {
    /// 任务种类
    pub kind: JobKind,
    /// 提示 token
    pub prompt_ids: Vec<u32>,
    /// 多模态数据
    pub mm: Option<OwnedMmData>,
    /// 采样参数
    pub sample: SampleParams,
    /// 最大生成 token 数
    pub max_new: usize,
    /// 停止串
    pub stop: Vec<String>,
    /// 取消标志
    pub cancel: Arc<AtomicBool>,
    /// 事件输出通道
    pub out: mpsc::Sender<EngineEvent>,
    /// 共享状态前缀长度
    pub state_prefix_len: Option<usize>,
    /// JSON Schema 约束
    pub json_schema: Option<serde_json::Value>,
}

/// 推理引擎。
pub struct Engine {
    model: Qwen4Model,
    tok: Tokenizer,
    default_sample: SampleParams,
    prefill_chunk: usize,
    max_batch: usize,
    image_token_id: u32,
    model_dir: PathBuf,
    pub(crate) decision_heads: Vec<Arc<DecisionHead>>,
    pub(crate) model_fp: String,
    pub(crate) model_hidden: usize,
    sched: Scheduler,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("max_ctx", &self.model.max_ctx_limit())
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// 加载模型并初始化引擎。
    ///
    /// # Errors
    /// 模型目录缺少文件或 GPU 初始化、显存预算不足时返回错误。
    pub fn load(cfg: &EngineConfig) -> Result<Self, EngineError> {
        let mcfg = ModelConfig::from_dir(&cfg.model_path)?;
        let tok = Tokenizer::from_hf_dir(&cfg.model_path)?;
        let special_ids = SpecialIds {
            think_start: tok.special_id("<think>")?,
            think_end: tok.special_id("</think>")?,
            tool_call_start: tok.special_id("<tool_call>")?,
            tool_call_end: tok.special_id("</tool_call>")?,
            eos: tok.eos_id,
            pad: tok.pad_id,
            eot: tok.special_id("<|endoftext|>").unwrap_or(248044),
        };
        let image_token_id = mcfg.image_token_id;
        let model_hidden = mcfg.hidden;
        let model_fp = crate::decision::compute_model_fingerprint(&cfg.model_path)?;
        let prefill_chunk = if cfg.prefill_chunk >= 128 {
            cfg.prefill_chunk.min(8192)
        } else {
            8192
        };
        let model = Qwen4Model::load(
            &cfg.model_path,
            mcfg,
            cfg.max_ctx,
            cfg.expert_cache_gb,
            cfg.max_batch,
            cfg.kv_pool_gb,
            cfg.kv_cache_dir.clone(),
            cfg.kv_cache_gb,
        )?;
        let grammar_env = crate::grammar::GrammarEnv::new(
            &cfg.model_path,
            [special_ids.eos, special_ids.pad, special_ids.eot],
            tok.vocab_size(),
        )?;
        let mut sched = Scheduler::new(cfg.max_batch, cfg.seed, special_ids);
        sched.set_grammar_env(grammar_env);
        Ok(Self {
            model,
            tok,
            default_sample: cfg.sample,
            prefill_chunk,
            max_batch: cfg.max_batch,
            image_token_id,
            model_dir: cfg.model_path.clone(),
            decision_heads: Vec::new(),
            model_fp,
            model_hidden,
            sched,
        })
    }

    /// 当前已处理位置。
    #[must_use]
    pub fn position(&self) -> usize {
        self.model.slot_pos(0)
    }

    /// 分词器引用。
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// 清空会话与调度队列。
    ///
    /// # Errors
    /// GPU 状态清零失败时返回错误。
    pub fn reset_session(&mut self) -> Result<(), EngineError> {
        self.model.reset()?;
        self.sched.clear();
        Ok(())
    }

    /// 消息模板编码。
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

    /// 多模态消息编码。
    ///
    /// # Errors
    /// 图像占位或模板非法时返回错误。
    pub fn encode_multimodal(
        &self,
        messages: &[Message],
        opts: &TemplateOptions,
        image_token_counts: &[usize],
    ) -> Result<ExpandedChat, EngineError> {
        crate::vision::encode_chat_mm(
            &self.tok,
            messages,
            opts,
            self.image_token_id,
            image_token_counts,
        )
    }

    /// 预编码多模态任务。
    ///
    /// # Errors
    /// 图像预处理或视觉编码失败时返回错误。
    pub fn prepare_multimodal_job(
        &mut self,
        req: MultimodalRequest<'_>,
    ) -> Result<(Vec<u32>, Option<OwnedMmData>), EngineError> {
        self.build_mm_data(req)
    }

    /// 提交调度任务。
    ///
    /// # Errors
    /// 提示为空或超出上下文上限时返回错误。
    pub fn enqueue_job(&mut self, spec: EngineJobSpec) -> Result<u64, EngineError> {
        if spec.prompt_ids.is_empty() && spec.mm.is_none() {
            return Err(EngineError::new("提示 token 序列不能为空"));
        }
        if spec.prompt_ids.len() >= self.model.model_max_ctx() {
            return Err(EngineError::new(format!(
                "提示长度超过最大上下文 {}",
                self.model.model_max_ctx()
            )));
        }
        self.sched.enqueue(spec, &self.decision_heads)
    }

    /// 推进一轮调度。
    ///
    /// # Errors
    /// GPU 前向或分页池操作失败时返回错误。
    pub fn pump(&mut self) -> Result<bool, EngineError> {
        self.sched
            .pump(&mut self.model, &self.tok, self.prefill_chunk)
    }

    /// 是否还有未完成任务。
    #[must_use]
    pub const fn has_work(&self) -> bool {
        self.sched.has_work()
    }

    /// 调度与分页池指标。
    #[must_use]
    pub fn scheduler_metrics(&self) -> SchedulerMetrics {
        let (active_jobs, decode_batch) = self.sched.active_and_batch();
        let (pool_pages_total, pool_pages_free, pool_pages_cached) =
            self.model.kv_pool_page_stats();
        SchedulerMetrics {
            active_jobs,
            decode_batch,
            pool_pages_total,
            pool_pages_free,
            pool_pages_cached,
            decode_busy_ms: self.sched.decode_busy_ms(),
            gpu_hit_tokens: self.sched.cache_hits().0,
            ssd_hit_tokens: self.sched.cache_hits().1,
            ssd_entries: self.model.snap_entry_count(),
        }
    }

    fn run_one_job(
        &mut self,
        prompt_ids: Vec<u32>,
        mm: Option<OwnedMmData>,
        params: Option<SampleParams>,
        max_new: usize,
        stop: &[String],
        on_delta: &mut dyn FnMut(&str, bool) -> bool,
    ) -> Result<GenSummary, EngineError> {
        let (tx, rx) = mpsc::channel::<EngineEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let spec = EngineJobSpec {
            kind: JobKind::Generate,
            prompt_ids,
            mm,
            sample: params.unwrap_or(self.default_sample),
            max_new,
            stop: stop.to_vec(),
            cancel: Arc::clone(&cancel),
            out: tx,
            state_prefix_len: None,
            json_schema: None,
        };
        self.enqueue_job(spec)?;
        let mut summary: Option<GenSummary> = None;
        let mut failure: Option<String> = None;
        while summary.is_none() && failure.is_none() {
            self.pump()?;
            let mut got_event = false;
            loop {
                match rx.try_recv() {
                    Ok(EngineEvent::Text { text, reasoning }) => {
                        got_event = true;
                        if !on_delta(&text, reasoning) {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                    Ok(EngineEvent::Done { summary: s }) => {
                        got_event = true;
                        summary = Some(s);
                    }
                    Ok(EngineEvent::Decision { .. }) => {}
                    Ok(EngineEvent::Failed { message }) => {
                        got_event = true;
                        failure = Some(message);
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            }
            if !got_event && !self.has_work() && summary.is_none() && failure.is_none() {
                failure = Some("推理任务提前结束".to_owned());
            }
        }
        if let Some(msg) = failure {
            return Err(EngineError::new(msg));
        }
        summary.ok_or_else(|| EngineError::new("推理结果缺失"))
    }

    /// 流式生成文本。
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
        self.run_one_job(
            prompt_ids.to_vec(),
            None,
            params,
            max_new,
            stop,
            &mut on_delta,
        )
    }

    /// 多模态端到端生成。
    ///
    /// # Errors
    /// 视觉编码、上下文超限或前向失败时返回错误。
    pub fn generate_multimodal<F>(
        &mut self,
        req: MultimodalRequest<'_>,
        params: Option<SampleParams>,
        max_new: usize,
        stop: &[String],
        mut on_delta: F,
    ) -> Result<GenSummary, EngineError>
    where
        F: FnMut(&str, bool) -> bool,
    {
        let (ids, mm) = self.build_mm_data(req)?;
        self.run_one_job(ids, mm, params, max_new, stop, &mut on_delta)
    }

    /// 专家缓存与显存信息。
    #[must_use]
    pub fn cache_mem_info(&self) -> (usize, usize) {
        (
            self.model.expert_slots_per_layer(),
            self.model.allocated_device_bytes(),
        )
    }

    /// 最近解码命中率。
    #[must_use]
    pub const fn hit_rate(&self) -> f64 {
        self.model.last_hit_rate()
    }

    /// 累计解码占用毫秒。
    #[must_use]
    pub const fn decode_busy_ms(&self) -> f64 {
        self.sched.decode_busy_ms()
    }

    /// 最近单步分项耗时。
    #[must_use]
    pub const fn last_step_breakdown(&self) -> [f64; 4] {
        let st = self.model.last_stats();
        [st.step_ms, st.gpu_wait_ms, st.plan_ms, st.cpu_expert_ms]
    }

    /// 预填充分项耗时。
    #[must_use]
    pub const fn prefill_breakdown_ms(&self) -> [f64; 2] {
        self.model.prefill_breakdown_ms()
    }

    /// 最近单步耗时。
    #[must_use]
    pub const fn last_step_ms(&self) -> f64 {
        self.model.last_stats().step_ms
    }
}
