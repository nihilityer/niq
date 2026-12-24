//! 对话类型与 Qwen4 模板渲染。

use crate::error::EngineError;
use crate::tokenizer::Tokenizer;
use crate::tool_call::ForcedTool;
use serde::{Deserialize, Serialize};

/// 文本片段。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextPart {
    /// 片段类型
    #[serde(rename = "type")]
    pub part_type: String,
    /// 文本内容
    #[serde(default)]
    pub text: Option<String>,
    /// `OpenAI` 图像 URL 字段
    #[serde(default)]
    pub image_url: Option<ImageUrlField>,
    /// 图像路径或 URL 字段
    #[serde(default)]
    pub image: Option<String>,
    /// 扁平 URL 字段
    #[serde(default)]
    pub url: Option<String>,
}

/// 图像 URL 字段格式。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ImageUrlField {
    /// 直接字符串
    Url(String),
    /// 嵌套 URL 对象
    Obj {
        /// 图片地址
        url: String,
    },
}

impl TextPart {
    /// 若为图像片段则返回其来源字符串。
    #[must_use]
    pub fn image_source(&self) -> Option<String> {
        if self.part_type != "image" && self.part_type != "image_url" {
            return None;
        }
        if let Some(s) = &self.image {
            return Some(s.clone());
        }
        if let Some(u) = &self.url {
            return Some(u.clone());
        }
        match &self.image_url {
            Some(ImageUrlField::Url(u)) => Some(u.clone()),
            Some(ImageUrlField::Obj { url }) => Some(url.clone()),
            None => None,
        }
    }
}

/// 消息内容。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    /// 纯文本
    Text(String),
    /// 分段列表
    Parts(Vec<TextPart>),
}

impl Content {
    fn render(&self) -> Result<String, EngineError> {
        match self {
            Self::Text(s) => Ok(s.clone()),
            Self::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if p.part_type == "text" {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    } else {
                        return Err(EngineError::new(format!(
                            "文本推理不支持的内容片段类型 {}",
                            p.part_type
                        )));
                    }
                }
                Ok(out)
            }
        }
    }
}

/// 工具函数调用。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    /// 函数名
    pub name: String,
    /// 参数
    #[serde(default, deserialize_with = "crate::tool_call::deserialize_arguments")]
    pub arguments: serde_json::Value,
}

/// 助手工具调用。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// 调用编号
    #[serde(default)]
    pub id: Option<String>,
    /// 类型
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    /// 函数体
    pub function: FunctionCall,
}

fn default_tool_type() -> String {
    "function".to_owned()
}

/// 对话消息。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// 角色
    pub role: String,
    /// 内容
    #[serde(default)]
    pub content: Option<Content>,
    /// 推理内容
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// 历史推理别名
    #[serde(default)]
    pub reasoning: Option<String>,
    /// 工具调用
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// 工具响应编号
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// 模板渲染选项。
#[derive(Debug, Clone, Default)]
pub struct TemplateOptions {
    /// 思考开关
    pub enable_thinking: Option<bool>,
    /// 推理强度
    pub reasoning_effort: Option<String>,
    /// 工具列表
    pub tools: Option<Vec<serde_json::Value>>,
    /// 强制工具调用
    pub forced_tool: Option<ForcedTool>,
}

/// 模板片段。
#[derive(Debug, Clone)]
pub enum Segment {
    /// 特殊 token 编号
    Special(u32),
    /// 连续普通文本
    Text(String),
}

#[derive(Debug, Default)]
struct SegBuilder {
    segs: Vec<Segment>,
}

impl SegBuilder {
    fn text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some(Segment::Text(last)) = self.segs.last_mut() {
            last.push_str(s);
        } else {
            self.segs.push(Segment::Text(s.to_owned()));
        }
    }

    fn special(&mut self, tok: &Tokenizer, text: &str) -> Result<(), EngineError> {
        self.segs.push(Segment::Special(tok.special_id(text)?));
        Ok(())
    }

    fn user_content(&mut self, tok: &Tokenizer, c: &Option<Content>) -> Result<(), EngineError> {
        match c {
            None => Ok(()),
            Some(Content::Text(s)) => {
                self.text(s);
                Ok(())
            }
            Some(Content::Parts(parts)) => {
                for p in parts {
                    if p.part_type == "text" {
                        if let Some(t) = &p.text {
                            self.text(t);
                        }
                    } else if p.part_type == "image" || p.part_type == "image_url" {
                        if p.image_source().is_none() {
                            return Err(EngineError::new("图像内容片段缺少图片来源"));
                        }
                        self.special(tok, "<|vision_start|>")?;
                        self.special(tok, "<|image_pad|>")?;
                        self.special(tok, "<|vision_end|>")?;
                    } else {
                        return Err(EngineError::new(format!(
                            "不支持的内容片段类型 {}",
                            p.part_type
                        )));
                    }
                }
                Ok(())
            }
        }
    }
}

fn content_str(c: &Option<Content>) -> Result<String, EngineError> {
    match c {
        None => Ok(String::new()),
        Some(c) => c.render(),
    }
}

fn resolve_effort(opts: &TemplateOptions) -> Result<String, EngineError> {
    let effort_raw = opts.reasoning_effort.as_deref().unwrap_or("high");
    match opts.reasoning_effort.as_deref() {
        Some("xhigh" | "high" | "low" | "off") | None => {}
        Some(other) => {
            return Err(EngineError::new(format!("非法 reasoning_effort: {other}")));
        }
    }
    let effort = match opts.enable_thinking {
        None => effort_raw.to_owned(),
        Some(true) => {
            if effort_raw == "off" {
                return Err(EngineError::new("enable_thinking 与 off 强度冲突"));
            }
            effort_raw.to_owned()
        }
        Some(false) => {
            if let Some(er) = opts.reasoning_effort.as_deref()
                && er != "off"
            {
                return Err(EngineError::new("enable_thinking=false 与非 off 强度冲突"));
            }
            "off".to_owned()
        }
    };
    Ok(effort)
}

fn render_tools(
    b: &mut SegBuilder,
    tok: &Tokenizer,
    tools: &[serde_json::Value],
) -> Result<(), EngineError> {
    b.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n");
    b.text("<tools>\n");
    for tool in tools {
        let obj = tool
            .as_object()
            .ok_or_else(|| EngineError::new("工具定义必须是对象"))?;
        let serialized = if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.contains_key("function")
        {
            serde_json::to_string(tool)?
        } else if let Some(func) = obj.get("function") {
            serde_json::to_string(&serde_json::json!({ "type": "function", "function": func }))?
        } else {
            serde_json::to_string(&serde_json::json!({ "type": "function", "function": tool }))?
        };
        b.text(&serialized);
        b.text("\n");
    }
    b.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    b.special(tok, "<tool_call>")?;
    b.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    b.special(tok, "</tool_call>")?;
    Ok(())
}

fn render_tool_calls(
    b: &mut SegBuilder,
    tok: &Tokenizer,
    calls: &[ToolCall],
) -> Result<(), EngineError> {
    for call in calls {
        b.special(tok, "<tool_call>")?;
        b.text("\n<function=");
        b.text(&call.function.name);
        b.text(">\n");
        let map = if call.function.arguments.is_null() {
            None
        } else if let Some(m) = call.function.arguments.as_object() {
            Some(m)
        } else {
            return Err(EngineError::new("工具 arguments 必须是 JSON 对象"));
        };
        if let Some(map) = map {
            for (k, v) in map {
                b.text("<parameter=");
                b.text(k);
                b.text(">\n");
                match v.as_str() {
                    Some(s) => b.text(s),
                    None => b.text(&v.to_string()),
                }
                b.text("\n</parameter>\n");
            }
        }
        b.text("</function>\n");
        b.special(tok, "</tool_call>")?;
    }
    Ok(())
}

/// 将片段编码为 token id。
///
/// # Errors
/// 分词失败时返回错误。
pub fn encode_segments(tok: &Tokenizer, segments: &[Segment]) -> Result<Vec<u32>, EngineError> {
    let mut ids = Vec::new();
    for seg in segments {
        match seg {
            Segment::Special(id) => ids.push(*id),
            Segment::Text(t) => ids.extend(tok.encode(t)?),
        }
    }
    Ok(ids)
}

/// 按 Qwen4 模板编码为 token id 序列。
///
/// # Errors
/// 模板参数冲突、特殊 token 缺失或内容类型不支持时返回错误。
pub fn encode_chat(
    tok: &Tokenizer,
    messages: &[Message],
    opts: &TemplateOptions,
) -> Result<Vec<u32>, EngineError> {
    let segs = render_segments(tok, messages, opts)?;
    encode_segments(tok, &segs)
}

pub(crate) fn render_segments(
    tok: &Tokenizer,
    messages: &[Message],
    opts: &TemplateOptions,
) -> Result<Vec<Segment>, EngineError> {
    let effort = resolve_effort(opts)?;
    let mut b = SegBuilder::default();

    b.special(tok, "<|im_start|>")?;
    b.text("system\nReasoning effort is set to ");
    b.text(&effort);
    b.text(".");
    if let Some(tools) = opts.tools.as_deref().filter(|t| !t.is_empty()) {
        b.text("\n\n");
        render_tools(&mut b, tok, tools)?;
    }
    b.special(tok, "<|im_end|>")?;
    b.text("\n");

    let ordered = reorder_tool_messages(messages);
    for m in ordered {
        let role = if m.role == "developer" {
            "system"
        } else {
            m.role.as_str()
        };
        match role {
            "user" => {
                b.special(tok, "<|im_start|>")?;
                b.text(role);
                b.text("\n");
                b.user_content(tok, &m.content)?;
                b.special(tok, "<|im_end|>")?;
                b.text("\n");
            }
            "system" => {
                b.special(tok, "<|im_start|>")?;
                b.text(role);
                b.text("\n");
                b.text(&content_str(&m.content)?);
                b.special(tok, "<|im_end|>")?;
                b.text("\n");
            }
            "assistant" => {
                let reasoning = m
                    .reasoning_content
                    .as_deref()
                    .or(m.reasoning.as_deref())
                    .unwrap_or("")
                    .trim();
                let content = content_str(&m.content)?;
                b.special(tok, "<|im_start|>")?;
                b.text("assistant\n");
                b.special(tok, "<think>")?;
                b.text(reasoning);
                b.special(tok, "</think>")?;
                b.text(content.trim());
                if let Some(calls) = m.tool_calls.as_deref().filter(|c| !c.is_empty()) {
                    render_tool_calls(&mut b, tok, calls)?;
                }
                b.special(tok, "<|im_end|>")?;
                b.text("\n");
            }
            "tool" => {
                b.special(tok, "<|im_start|>")?;
                b.text("tool\n");
                b.text(&content_str(&m.content)?);
                b.text("\n");
                b.special(tok, "<|im_end|>")?;
                b.text("\n");
            }
            other => return Err(EngineError::new(format!("不支持的消息角色 {other}"))),
        }
    }

    b.special(tok, "<|im_start|>")?;
    b.text("assistant\n");
    b.special(tok, "<think>")?;
    if effort == "off" || opts.forced_tool.is_some() {
        b.special(tok, "</think>")?;
    }
    match opts.forced_tool.as_ref() {
        Some(ForcedTool::Any) => {
            b.special(tok, "<tool_call>")?;
            b.text("\n");
        }
        Some(ForcedTool::Named(name)) => {
            b.special(tok, "<tool_call>")?;
            b.text("\n<function=");
            b.text(name);
            b.text(">\n");
        }
        None => {}
    }

    Ok(b.segs)
}

fn reorder_tool_messages(messages: &[Message]) -> Vec<&Message> {
    fn flush<'a>(
        out: &mut Vec<&'a Message>,
        pending: &mut Vec<(Option<usize>, &'a Message)>,
        unresolved: &mut bool,
    ) {
        if !*unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, m) in pending.drain(..) {
            out.push(m);
        }
        *unresolved = false;
    }

    let mut out = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Message)> = Vec::new();
    let mut unresolved = false;

    for m in messages {
        if m.role == "tool" {
            let pos = m
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|c| c == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m));
        } else {
            flush(&mut out, &mut pending, &mut unresolved);
            if m.role == "assistant" {
                call_ids = m
                    .tool_calls
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|c| c.id.clone())
                    .collect();
            }
            out.push(m);
        }
    }
    flush(&mut out, &mut pending, &mut unresolved);
    out
}
