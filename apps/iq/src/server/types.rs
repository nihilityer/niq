//! `OpenAI` 兼容协议请求与响应结构。

use nihility_iq_engine::chat::Message;
use serde::{Deserialize, Serialize};

/// 模板关键字参数。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct TemplateKwargs {
    /// 思考开关
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// 推理强度
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

/// 流式选项。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    /// 附带用量统计帧
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// 对话补全请求。
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    /// 模型标识
    #[serde(default)]
    pub model: Option<String>,
    /// 消息列表
    pub messages: Vec<Message>,
    /// 最大生成数
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// 最大生成数别名
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// 温度
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K
    #[serde(default)]
    pub top_k: Option<usize>,
    /// 停止串
    #[serde(default)]
    pub stop: Option<StopField>,
    /// 是否流式
    #[serde(default)]
    pub stream: Option<bool>,
    /// 流式选项
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// 思考开关
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// 推理强度
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// 模板参数
    #[serde(default)]
    pub chat_template_kwargs: Option<TemplateKwargs>,
    /// 工具描述列表
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    /// 工具选择方式
    #[serde(default)]
    pub tool_choice: Option<ToolChoiceField>,
}

/// 工具选择方式。
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ToolChoiceField {
    /// 字符串模式
    Mode(String),
    /// 指定工具对象
    #[allow(dead_code, reason = "仅用于反序列化匹配工具选择类型")]
    Named(serde_json::Value),
}

/// 补全请求。
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    /// 模型标识
    #[serde(default)]
    pub model: Option<String>,
    /// 文本提示
    pub prompt: PromptField,
    /// 最大生成数
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// 温度
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K
    #[serde(default)]
    pub top_k: Option<usize>,
    /// 停止串
    #[serde(default)]
    pub stop: Option<StopField>,
    /// 是否流式
    #[serde(default)]
    pub stream: Option<bool>,
    /// 流式选项
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
}

/// 停止条件输入。
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    /// 单个字符串
    One(String),
    /// 多个字符串
    Many(Vec<String>),
}

/// 提示输入。
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptField {
    /// 单字符串
    Text(String),
    /// 字符串数组
    Batch(Vec<String>),
}

/// 错误内容体。
#[derive(Debug, Serialize)]
pub struct ErrorBody {
    /// 错误信息
    pub message: String,
    /// 错误类别
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// 参数名
    pub param: Option<String>,
    /// 错误码
    pub code: Option<String>,
}

/// 错误响应。
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    /// 错误体
    pub error: ErrorBody,
}

/// 用量统计。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Usage {
    /// 提示 token 数
    pub prompt_tokens: usize,
    /// 补全 token 数
    pub completion_tokens: usize,
    /// 总 token 数
    pub total_tokens: usize,
}

/// 非流式消息体。
#[derive(Debug, Serialize)]
pub struct OutMessage {
    /// 角色
    pub role: &'static str,
    /// 正文
    pub content: Option<String>,
    /// 思考正文
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// 工具调用列表
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OutToolCall>>,
}

/// 非流式工具调用。
#[derive(Debug, Serialize)]
pub struct OutToolCall {
    /// 调用编号
    pub id: String,
    /// 调用类型
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// 函数调用体
    pub function: OutFunctionCall,
}

/// 非流式函数调用体。
#[derive(Debug, Serialize)]
pub struct OutFunctionCall {
    /// 函数名
    pub name: String,
    /// 参数 JSON 串
    pub arguments: String,
}

/// 流式工具调用增量。
#[derive(Debug, Serialize)]
pub struct OutToolCallDelta {
    /// 调用序号
    pub index: usize,
    /// 首帧编号
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 首帧类型
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    /// 函数增量体
    pub function: OutFunctionDelta,
}

/// 流式函数增量体。
#[derive(Debug, Serialize)]
pub struct OutFunctionDelta {
    /// 函数名
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 参数片段
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// 非流式选择项。
#[derive(Debug, Serialize)]
pub struct OutChoice {
    /// 序号
    pub index: u32,
    /// 消息
    pub message: OutMessage,
    /// 结束原因
    pub finish_reason: String,
}

/// 对话非流式响应。
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    /// 请求编号
    pub id: String,
    /// 对象类型
    pub object: &'static str,
    /// 创建时间秒
    pub created: u64,
    /// 模型名
    pub model: String,
    /// 选项列表
    pub choices: Vec<OutChoice>,
    /// 用量
    pub usage: Usage,
}

/// 流式增量体。
#[derive(Debug, Serialize)]
pub struct ChunkDelta {
    /// 角色（首帧）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    /// 文本增量
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// 思考增量
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// 工具调用增量
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OutToolCallDelta>>,
}

/// 流式选择项。
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    /// 序号
    pub index: u32,
    /// 增量体
    pub delta: ChunkDelta,
    /// 结束原因
    pub finish_reason: Option<String>,
}

/// 流式数据帧。
#[derive(Debug, Serialize)]
pub struct ChatChunk {
    /// 请求编号
    pub id: String,
    /// 对象类型
    pub object: &'static str,
    /// 创建时间秒
    pub created: u64,
    /// 模型名
    pub model: String,
    /// 选项列表
    pub choices: Vec<ChunkChoice>,
    /// 可选用量
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// 模型目录项。
#[derive(Debug, Serialize)]
pub struct ModelItem {
    /// 模型编号
    pub id: String,
    /// 对象类型
    pub object: &'static str,
    /// 创建时间
    pub created: u64,
    /// 所有者
    pub owned_by: &'static str,
}

/// 模型列表响应。
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    /// 对象类型
    pub object: &'static str,
    /// 数据列表
    pub data: Vec<ModelItem>,
}

/// 补全非流式选择项。
#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    /// 序号
    pub index: u32,
    /// 文本
    pub text: String,
    /// 结束原因
    pub finish_reason: String,
}

/// 补全非流式响应。
#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    /// 请求编号
    pub id: String,
    /// 对象类型
    pub object: &'static str,
    /// 创建时间秒
    pub created: u64,
    /// 模型名
    pub model: String,
    /// 选项列表
    pub choices: Vec<CompletionChoice>,
    /// 用量
    pub usage: Usage,
}

/// 补全流式帧。
#[derive(Debug, Serialize)]
pub struct CompletionChunk {
    /// 请求编号
    pub id: String,
    /// 对象类型
    pub object: &'static str,
    /// 创建时间秒
    pub created: u64,
    /// 模型名
    pub model: String,
    /// 选项列表
    pub choices: Vec<CompletionStreamChoice>,
    /// 可选用量
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// 补全流式选项体。
#[derive(Debug, Serialize)]
pub struct CompletionStreamChoice {
    /// 序号
    pub index: u32,
    /// 文本增量
    pub text: String,
    /// 结束原因
    pub finish_reason: Option<String>,
}
