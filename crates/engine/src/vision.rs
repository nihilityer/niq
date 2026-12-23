//! 图像输入加载与字节解码。

use crate::chat::{self, Message, TemplateOptions};
use crate::error::EngineError;
use crate::tokenizer::Tokenizer;
use base64::Engine as _;
use std::path::Path;

/// 待编码图像（解码后的 RGB 数据）。
#[derive(Debug, Clone)]
pub struct ImageInput {
    pub(crate) rgb: image::RgbImage,
}

impl ImageInput {
    /// 从编码后的图像字节（PNG/JPEG 等）解码。
    ///
    /// # Errors
    /// 图像格式不受支持或数据损坏时返回错误。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EngineError> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| EngineError::new(format!("图像解码失败: {e}")))?;
        Ok(Self { rgb: img.to_rgb8() })
    }

    /// 从本地图像文件路径加载。
    ///
    /// # Errors
    /// 文件不存在或解码失败时返回错误。
    pub fn from_path(path: &Path) -> Result<Self, EngineError> {
        let img = image::open(path)
            .map_err(|e| EngineError::new(format!("打开图像 {} 失败: {e}", path.display())))?;
        Ok(Self { rgb: img.to_rgb8() })
    }

    /// 从 base64 `data:` URL、本地路径或 `file://` 路径加载。
    ///
    /// # Errors
    /// 来源为空、URL 不受支持或图像解码失败时返回错误。
    pub fn from_source(source: &str) -> Result<Self, EngineError> {
        if let Some(rest) = source.strip_prefix("data:") {
            let (_, payload) = rest
                .split_once(',')
                .ok_or_else(|| EngineError::new("data URL 缺少逗号分隔头"))?;
            let clean: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(clean.as_bytes())
                .map_err(|e| EngineError::new(format!("base64 解码失败: {e}")))?;
            return Self::from_bytes(&bytes);
        }
        if source.starts_with("http://") || source.starts_with("https://") {
            return Err(EngineError::new(
                "不支持远程 http(s) 图片 URL，请传 base64 data URL 或本地路径",
            ));
        }
        let path_str = source.strip_prefix("file://").unwrap_or(source);
        Self::from_path(Path::new(path_str))
    }
}

/// 多模态提示编码结果。
#[derive(Debug, Clone)]
pub struct ExpandedChat {
    /// 展开后的 token 编号序列
    pub ids: Vec<u32>,
    /// 各图像占位区间（起始位置, token 数）
    pub image_spans: Vec<(usize, usize)>,
}

/// 编码含图像的对话并把单 `<|image_pad|>` 展开为 `image_token_counts` 指定长度。
///
/// # Errors
/// 图像占位数量与配置数量不符或模板编码失败时返回错误。
pub fn encode_chat_mm(
    tok: &Tokenizer,
    messages: &[Message],
    opts: &TemplateOptions,
    image_token_id: u32,
    image_token_counts: &[usize],
) -> Result<ExpandedChat, EngineError> {
    let segs = chat::render_segments(tok, messages, opts)?;
    let base = chat::encode_segments(tok, &segs)?;
    let placeholders = base.iter().filter(|&&t| t == image_token_id).count();
    if placeholders != image_token_counts.len() {
        return Err(EngineError::new(format!(
            "图像占位数量 {placeholders} 与图像数量 {} 不一致",
            image_token_counts.len()
        )));
    }
    let mut ids = Vec::with_capacity(base.len() + image_token_counts.iter().sum::<usize>());
    let mut image_spans = Vec::with_capacity(image_token_counts.len());
    let mut idx = 0usize;
    for id in base {
        if id == image_token_id {
            let n = image_token_counts[idx];
            let start = ids.len();
            ids.resize(start + n, image_token_id);
            image_spans.push((start, n));
            idx += 1;
        } else {
            ids.push(id);
        }
    }
    Ok(ExpandedChat { ids, image_spans })
}

/// 多模态生成请求（借用消息、模板参数与图像列表）。
#[derive(Debug, Clone, Copy)]
pub struct MultimodalRequest<'a> {
    /// 对话消息列表
    pub messages: &'a [Message],
    /// 模板参数
    pub opts: &'a TemplateOptions,
    /// 输入图像列表（按消息出现顺序）
    pub images: &'a [ImageInput],
}
