//! 通道消息类型。

use super::stream::DeltaMsg;
use nihility_iq_engine::chat::{Message, TemplateOptions};
use nihility_iq_engine::decision::{DecisionAnswer, DecisionJobSpec};
use nihility_iq_engine::flywheel::PendingLog;
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::vision::ImageInput;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

/// 对话多模态负载。
pub struct MmJobData {
    pub messages: Vec<Message>,
    pub opts: TemplateOptions,
    pub images: Vec<ImageInput>,
}

/// 文本生成任务。
pub struct GenerateJob {
    pub prompt_ids: Vec<u32>,
    pub mm: Option<MmJobData>,
    pub sample: SampleParams,
    pub max_new: usize,
    pub stop: Vec<String>,
    pub cancel: Arc<AtomicBool>,
    pub out: UnboundedSender<DeltaMsg>,
}

/// 决策响应结果。
#[derive(Debug)]
pub struct DecisionHttpResult {
    /// 决策答案
    pub answer: DecisionAnswer,
    /// 输入 token 数
    pub input_tokens: usize,
    /// 命中缓存数
    pub cached_prefix_tokens: usize,
    /// 预填充毫秒
    pub prefill_ms: f64,
}

/// 决策失败说明。
#[derive(Debug, Clone)]
pub struct DecisionFail {
    /// 是否参数错误
    pub bad_request: bool,
    /// 错误说明
    pub message: String,
}

/// HTTP 决策任务。
#[derive(Debug)]
pub struct DecisionHttpJob {
    /// prompt 文本
    pub prompt_text: String,
    /// 输入图像
    pub images: Arc<Vec<ImageInput>>,
    /// 决策参数
    pub spec: DecisionJobSpec,
    /// 取消标志
    pub cancel: Arc<AtomicBool>,
    /// 结果回传
    pub reply: oneshot::Sender<Result<DecisionHttpResult, DecisionFail>>,
    /// 飞轮记录上下文
    pub log_ctx: Option<PendingLog>,
    /// 共享状态前缀文本
    pub state_prefix_text: Option<String>,
}

/// 热重载后的头信息。
#[derive(Debug, Clone)]
pub struct ReloadedHead {
    /// 头名称
    pub name: String,
    /// 引擎内索引
    pub head_idx: usize,
    /// 选项槽位数
    pub num_slots: usize,
}

/// 热重载头请求。
#[derive(Debug)]
pub struct ReloadHeadsMsg {
    /// 头目录
    pub dir: std::path::PathBuf,
    /// 回传结果
    pub reply: oneshot::Sender<Result<Vec<ReloadedHead>, String>>,
}

/// 工作线程消息。
pub enum WorkerJob {
    /// 生成任务
    Generate(GenerateJob),
    /// 决策任务
    SystemOne(DecisionHttpJob),
    /// 重载决策头
    ReloadHeads(ReloadHeadsMsg),
}
