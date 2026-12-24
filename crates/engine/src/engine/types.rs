//! 生成统计类型。

/// 结束原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// 命中结束标记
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
    /// 前缀复用数
    pub cached_prefix_tokens: usize,
    /// 预填充毫秒
    pub prefill_ms: f64,
    /// 解码毫秒
    pub decode_ms: f64,
    /// 结束原因
    pub finish_reason: FinishReason,
}
