//! GGUF 错误类型。

/// GGUF 错误。
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct GgufError {
    /// 错误说明
    pub message: String,
    /// 底层原因
    #[source]
    pub source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl GgufError {
    /// 新建说明错误。
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }

    /// 附带底层原因。
    #[must_use]
    pub fn with_source(
        message: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }
}

impl From<std::io::Error> for GgufError {
    fn from(value: std::io::Error) -> Self {
        Self::with_source("读写 GGUF 文件失败", value)
    }
}
