//! SSE 流式事件转换与断开取消。

use super::types::{
    ChatChunk, ChunkChoice, ChunkDelta, CompletionChunk, CompletionStreamChoice, OutFunctionDelta,
    OutToolCallDelta, Usage,
};
use axum::response::sse::Event;
use nihility_iq_engine::engine::GenSummary;
use nihility_iq_engine::tool_call::{StreamToolEvent, ToolStreamParser};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use tokio::sync::mpsc::UnboundedReceiver;

/// 引擎线程发往 HTTP 层的增量消息。
#[derive(Debug)]
pub enum DeltaMsg {
    /// 文本增量
    Text {
        /// 文本内容
        text: String,
        /// 是否思考内容
        reasoning: bool,
    },
    /// 生成结束
    Done {
        /// 统计摘要
        summary: GenSummary,
    },
    /// 生成出错
    Failed {
        /// 错误说明
        message: String,
    },
}

/// 流模式。
#[derive(Debug, Clone, Copy)]
pub enum StreamMode {
    /// 对话接口
    Chat,
    /// 补全接口
    Completion,
}

/// 流式元信息。
#[derive(Debug, Clone)]
pub struct StreamMeta {
    /// 请求编号
    pub id: String,
    /// 模型名
    pub model: String,
    /// 创建时间秒
    pub created: u64,
    /// 模式
    pub mode: StreamMode,
    /// 是否附带用量帧
    pub include_usage: bool,
    /// 工具描述列表
    pub tools: Option<Vec<serde_json::Value>>,
    /// 预填工具前缀
    pub forced_prefix: Option<String>,
    /// 仅保留单次调用
    pub single_tool_only: bool,
}

/// 带取消保护的 SSE 流。
#[derive(Debug)]
pub struct ChannelStream {
    rx: UnboundedReceiver<DeltaMsg>,
    cancel: Arc<AtomicBool>,
    meta: StreamMeta,
    role_sent: bool,
    ended: bool,
    done_sent: bool,
    tool_parser: Option<ToolStreamParser>,
    tool_index: usize,
    single_tool_only: bool,
    queue: VecDeque<Result<Event, Infallible>>,
}

impl ChannelStream {
    /// 构造流。
    #[must_use]
    pub fn new(rx: UnboundedReceiver<DeltaMsg>, cancel: Arc<AtomicBool>, meta: StreamMeta) -> Self {
        let tool_parser = if matches!(meta.mode, StreamMode::Chat) {
            let mut p = ToolStreamParser::new(meta.tools.as_deref());
            if let Some(prefix) = meta.forced_prefix.as_deref() {
                p.prime(prefix);
            }
            if p.enabled() { Some(p) } else { None }
        } else {
            None
        };
        let single_tool_only = meta.single_tool_only;
        Self {
            rx,
            cancel,
            meta,
            role_sent: false,
            ended: false,
            done_sent: false,
            tool_parser,
            tool_index: 0,
            single_tool_only,
            queue: VecDeque::new(),
        }
    }

    fn push_chat(
        &mut self,
        delta: ChunkDelta,
        finish_reason: Option<String>,
        usage: Option<Usage>,
    ) {
        let ch = ChatChunk {
            id: self.meta.id.clone(),
            object: "chat.completion.chunk",
            created: self.meta.created,
            model: self.meta.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage,
        };
        if let Ok(s) = serde_json::to_string(&ch) {
            self.queue.push_back(Ok(Event::default().data(s)));
        }
    }

    fn push_completion(
        &mut self,
        text: String,
        finish_reason: Option<String>,
        usage: Option<Usage>,
    ) {
        let ch = CompletionChunk {
            id: self.meta.id.clone(),
            object: "text_completion",
            created: self.meta.created,
            model: self.meta.model.clone(),
            choices: vec![CompletionStreamChoice {
                index: 0,
                text,
                finish_reason,
            }],
            usage,
        };
        if let Ok(s) = serde_json::to_string(&ch) {
            self.queue.push_back(Ok(Event::default().data(s)));
        }
    }

    fn push_error(&mut self, message: &str) {
        let body = serde_json::json!({
            "error": {
                "message": message,
                "type": "server_error",
            }
        });
        self.queue
            .push_back(Ok(Event::default().data(body.to_string())));
    }

    fn next_frame(&mut self) -> Poll<Option<Result<Event, Infallible>>> {
        if let Some(ev) = self.queue.pop_front() {
            return Poll::Ready(Some(ev));
        }
        if self.done_sent {
            return Poll::Ready(None);
        }
        if self.ended {
            self.done_sent = true;
            return Poll::Ready(Some(Ok(Event::default().data("[DONE]"))));
        }
        Poll::Pending
    }
}

impl Drop for ChannelStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl futures_util::Stream for ChannelStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            let poll = self.next_frame();
            if !matches!(poll, Poll::Pending) {
                return poll;
            }
            let this = self.as_mut().get_mut();
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    this.ended = true;
                }
                Poll::Ready(Some(DeltaMsg::Text { text, reasoning })) => {
                    if reasoning || this.tool_parser.is_none() {
                        this.handle_text(text, reasoning);
                    } else if let Some(tp) = this.tool_parser.as_mut() {
                        let events = tp.push(&text);
                        for ev in events {
                            this.apply_tool_event(ev);
                        }
                    }
                }
                Poll::Ready(Some(DeltaMsg::Done { summary })) => {
                    this.finish_stream(&summary);
                }
                Poll::Ready(Some(DeltaMsg::Failed { message })) => {
                    this.push_error(&message);
                    this.ended = true;
                }
            }
        }
    }
}

impl ChannelStream {
    fn handle_text(&mut self, text: String, reasoning: bool) {
        match self.meta.mode {
            StreamMode::Chat => {
                let role = if self.role_sent {
                    None
                } else {
                    Some("assistant")
                };
                self.role_sent = true;
                let delta = if reasoning {
                    ChunkDelta {
                        role,
                        content: None,
                        reasoning_content: Some(text),
                        tool_calls: None,
                    }
                } else {
                    ChunkDelta {
                        role,
                        content: Some(text),
                        reasoning_content: None,
                        tool_calls: None,
                    }
                };
                self.push_chat(delta, None, None);
            }
            StreamMode::Completion => self.push_completion(text, None, None),
        }
    }

    fn apply_tool_event(&mut self, ev: StreamToolEvent) {
        match ev {
            StreamToolEvent::Text(t) => self.handle_text(t, false),
            StreamToolEvent::Call(c) => {
                if self.single_tool_only && self.tool_index >= 1 {
                    return;
                }
                let args_json = c.arguments_json();
                let role = if self.role_sent {
                    None
                } else {
                    self.role_sent = true;
                    Some("assistant")
                };
                let delta = ChunkDelta {
                    role,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OutToolCallDelta {
                        index: self.tool_index,
                        id: Some(c.id),
                        kind: Some("function"),
                        function: OutFunctionDelta {
                            name: Some(c.name),
                            arguments: Some(args_json),
                        },
                    }]),
                };
                self.tool_index += 1;
                self.push_chat(delta, None, None);
            }
        }
    }

    fn finish_stream(&mut self, summary: &GenSummary) {
        let mut reason = summary.finish_reason.as_str().to_owned();
        if let Some(tp) = self.tool_parser.as_mut() {
            let (events, truncated) = tp.finish();
            let emitted = tp.emitted_calls();
            for ev in events {
                self.apply_tool_event(ev);
            }
            if !truncated && emitted {
                reason = "tool_calls".to_owned();
            }
        }
        self.handle_done(summary, reason);
    }

    fn handle_done(&mut self, summary: &GenSummary, reason_str: String) {
        let reason = Some(reason_str);
        let usage = Usage {
            prompt_tokens: summary.prompt_tokens,
            completion_tokens: summary.completion_tokens,
            total_tokens: summary.prompt_tokens + summary.completion_tokens,
        };
        match self.meta.mode {
            StreamMode::Chat => {
                self.push_chat(
                    ChunkDelta {
                        role: None,
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    reason,
                    None,
                );
            }
            StreamMode::Completion => self.push_completion(String::new(), reason, None),
        }
        if self.meta.include_usage {
            let obj = match self.meta.mode {
                StreamMode::Chat => "chat.completion.chunk",
                StreamMode::Completion => "text_completion",
            };
            let body = serde_json::json!({
                "id": self.meta.id,
                "object": obj,
                "created": self.meta.created,
                "model": self.meta.model,
                "choices": [],
                "usage": usage,
            });
            self.queue
                .push_back(Ok(Event::default().data(body.to_string())));
        }
        self.ended = true;
    }
}
