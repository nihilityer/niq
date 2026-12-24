//! 非流式聚合与 SSE 响应封装。

use super::stream::{ChannelStream, DeltaMsg, StreamMeta, StreamMode};
use super::types::{
    ChatResponse, CompletionChoice, CompletionResponse, OutChoice, OutFunctionCall, OutMessage,
    OutToolCall, Usage,
};
use super::{AppState, err_resp, next_req_id};
use axum::http::StatusCode;
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Json, Response};
use nihility_iq_engine::engine::GenSummary;
use nihility_iq_engine::tool_call::parse_output;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use tokio::sync::mpsc::UnboundedReceiver;

pub struct StreamSetup {
    pub rx: UnboundedReceiver<DeltaMsg>,
    pub cancel: Arc<AtomicBool>,
    pub model: String,
    pub stream: bool,
    pub include_usage: bool,
    pub mode: StreamMode,
    pub tools: Option<Vec<serde_json::Value>>,
    pub forced_prefix: Option<String>,
    pub single_tool_only: bool,
}

pub(super) async fn respond(state: &AppState, setup: StreamSetup) -> Response {
    if setup.stream {
        let meta = StreamMeta {
            id: next_req_id(state),
            model: setup.model,
            created: state.created,
            mode: setup.mode,
            include_usage: setup.include_usage,
            tools: setup.tools.clone(),
            forced_prefix: setup.forced_prefix.clone(),
            single_tool_only: setup.single_tool_only,
        };
        let s = ChannelStream::new(setup.rx, setup.cancel, meta);
        return Sse::new(s).into_response();
    }
    let tools = setup.tools.clone();
    let forced_prefix = setup.forced_prefix.clone();
    let single_tool_only = setup.single_tool_only;
    match await_full(setup.rx).await {
        Ok((content, reasoning, summary)) => {
            let usage = Usage {
                prompt_tokens: summary.prompt_tokens,
                completion_tokens: summary.completion_tokens,
                total_tokens: summary.prompt_tokens + summary.completion_tokens,
            };
            let reason = summary.finish_reason.as_str().to_owned();
            let id = next_req_id(state);
            match setup.mode {
                StreamMode::Chat => {
                    let parse_input = match &forced_prefix {
                        Some(prefix) => format!("{prefix}{content}"),
                        None => content.clone(),
                    };
                    let mut parsed = parse_output(&parse_input, tools.as_deref());
                    if single_tool_only && !parsed.calls.is_empty() {
                        parsed.calls.truncate(1);
                        parsed.incomplete = false;
                    }
                    let has_calls = !parsed.calls.is_empty();
                    let tool_calls = if has_calls {
                        Some(
                            parsed
                                .calls
                                .into_iter()
                                .map(|c| {
                                    let arguments = c.arguments_json();
                                    OutToolCall {
                                        id: c.id,
                                        kind: "function",
                                        function: OutFunctionCall {
                                            name: c.name,
                                            arguments,
                                        },
                                    }
                                })
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let out_content = if has_calls && parsed.content.is_empty() {
                        None
                    } else {
                        Some(parsed.content)
                    };
                    let finish = if has_calls && !parsed.incomplete {
                        "tool_calls".to_owned()
                    } else {
                        reason
                    };
                    Json(ChatResponse {
                        id,
                        object: "chat.completion",
                        created: state.created,
                        model: setup.model,
                        choices: vec![OutChoice {
                            index: 0,
                            message: OutMessage {
                                role: "assistant",
                                content: out_content,
                                reasoning_content: if reasoning.is_empty() {
                                    None
                                } else {
                                    Some(reasoning)
                                },
                                tool_calls,
                            },
                            finish_reason: finish,
                        }],
                        usage,
                    })
                    .into_response()
                }
                StreamMode::Completion => Json(CompletionResponse {
                    id,
                    object: "text_completion",
                    created: state.created,
                    model: setup.model,
                    choices: vec![CompletionChoice {
                        index: 0,
                        text: content,
                        finish_reason: reason,
                    }],
                    usage,
                })
                .into_response(),
            }
        }
        Err(msg) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, msg, "server_error"),
    }
}

async fn await_full(
    mut rx: UnboundedReceiver<DeltaMsg>,
) -> Result<(String, String, GenSummary), String> {
    let mut content = String::new();
    let mut reasoning = String::new();
    while let Some(msg) = rx.recv().await {
        match msg {
            DeltaMsg::Text {
                text,
                reasoning: is_r,
            } => {
                if is_r {
                    reasoning.push_str(&text);
                } else {
                    content.push_str(&text);
                }
            }
            DeltaMsg::Done { summary } => return Ok((content, reasoning, summary)),
            DeltaMsg::Failed { message } => return Err(message),
        }
    }
    Err("推理流意外关闭".to_owned())
}
