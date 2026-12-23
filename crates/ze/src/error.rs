//! `Level Zero` 封装错误类型。

/// `Level Zero` 错误。
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ZeError {
    message: String,
    #[source]
    source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl ZeError {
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

impl From<std::io::Error> for ZeError {
    fn from(value: std::io::Error) -> Self {
        Self::with_source("IO 错误", value)
    }
}
