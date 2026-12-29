//! 引擎错误类型。

/// 推理引擎错误。
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct EngineError {
    /// 错误说明
    pub message: String,
    /// 底层原因
    #[source]
    pub source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl EngineError {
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

    /// 是否为 Level Zero 驱动错误。
    #[must_use]
    pub fn is_level_zero(&self) -> bool {
        let mut cur = std::error::Error::source(self);
        while let Some(err) = cur {
            if err.downcast_ref::<nihility_iq_ze::ZeError>().is_some() {
                return true;
            }
            cur = err.source();
        }
        false
    }
}

impl From<std::io::Error> for EngineError {
    fn from(value: std::io::Error) -> Self {
        Self::with_source("IO 错误", value)
    }
}

impl From<serde_json::Error> for EngineError {
    fn from(value: serde_json::Error) -> Self {
        Self::with_source("JSON 错误", value)
    }
}

impl From<nihility_iq_ze::ZeError> for EngineError {
    fn from(value: nihility_iq_ze::ZeError) -> Self {
        let msg = format!("Level Zero 错误: {value}");
        Self::with_source(msg, value)
    }
}
