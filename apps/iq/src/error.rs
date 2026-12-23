//! 应用错误类型。

use nihility_iq_engine::EngineError;

/// 应用错误。
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct AppError {
    /// 错误说明
    pub message: String,
    /// 底层原因
    #[source]
    pub source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl AppError {
    /// 新建说明错误。
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
}

impl From<EngineError> for AppError {
    fn from(value: EngineError) -> Self {
        Self {
            message: value.message.clone(),
            source: Some(Box::new(value)),
        }
    }
}

impl From<std::io::Error> for AppError {
    fn from(value: std::io::Error) -> Self {
        Self {
            message: "IO 错误".to_owned(),
            source: Some(Box::new(value)),
        }
    }
}

impl From<serde_json::Error> for AppError {
    fn from(value: serde_json::Error) -> Self {
        Self {
            message: "JSON 序列化失败".to_owned(),
            source: Some(Box::new(value)),
        }
    }
}

impl From<nihility_iq_ze::ZeError> for AppError {
    fn from(value: nihility_iq_ze::ZeError) -> Self {
        Self {
            message: "Level Zero 错误".to_owned(),
            source: Some(Box::new(value)),
        }
    }
}
