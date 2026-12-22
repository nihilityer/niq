//! 非流式聚合与 SSE 响应封装。

use super::stream::{ChannelStream, DeltaMsg, StreamMeta, StreamMode};
use super::types::{
    ChatResponse, CompletionChoice, CompletionResponse, OutChoice, OutMessage, Usage,
};
use super::{AppState, err_resp, next_req_id};
use axum::http::StatusCode;
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Json, Response};
use nihility_iq_engine::engine::GenSummary;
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
}

pub(super) async fn respond(state: &AppState, setup: StreamSetup) -> Response {
    if setup.stream {
        let meta = StreamMeta {
            id: next_req_id(state),
            model: setup.model,
            created: state.created,
            mode: setup.mode,
            include_usage: setup.include_usage,
        };
        let s = ChannelStream::new(setup.rx, setup.cancel, meta);
        return Sse::new(s).into_response();
    }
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
                StreamMode::Chat => Json(ChatResponse {
                    id,
                    object: "chat.completion",
                    created: state.created,
                    model: setup.model,
                    choices: vec![OutChoice {
                        index: 0,
                        message: OutMessage {
                            role: "assistant",
                            content,
                            reasoning_content: if reasoning.is_empty() {
                                None
                            } else {
                                Some(reasoning)
                            },
                        },
                        finish_reason: reason,
                    }],
                    usage,
                })
                .into_response(),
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
