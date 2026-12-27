//! `OpenAI` 兼容 HTTP/SSE 服务。

mod job_types;
mod options;
mod respond;
pub mod stream;
mod systemone;
mod systemone_body;
mod systemone_reload;
mod tool_choice;

use tool_choice::resolve_tool_choice;
pub mod types;
mod worker;

use axum::Router;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Json, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use job_types::{GenerateJob, MmJobData, WorkerJob};
use nihility_iq_engine::chat::{TemplateOptions, encode_chat};
use nihility_iq_engine::config::ModelConfig;
use nihility_iq_engine::decision::{DecisionHead, compute_model_fingerprint};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::tokenizer::Tokenizer;
use respond::{StreamSetup, respond};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use stream::{DeltaMsg, StreamMode};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use types::{
    ChatRequest, CompletionRequest, ErrorBody, ErrorResponse, ModelItem, ModelsResponse, StopField,
};
use worker::{MetricsSnapshot, spawn_worker};

pub use options::ServeOptions;

#[derive(Clone, Copy)]
struct HeadSlotInfo {
    head_idx: usize,
    num_slots: usize,
}

struct AppState {
    decision_head_dir: Option<PathBuf>,
    flywheel_enabled: bool,
    model_fp: String,
    ready: Arc<AtomicBool>,
    jobs: Arc<Mutex<std::sync::mpsc::Sender<WorkerJob>>>,
    heads: std::sync::RwLock<BTreeMap<String, HeadSlotInfo>>,
    metrics: Arc<Mutex<MetricsSnapshot>>,
    tokenizer: Arc<Tokenizer>,
    max_ctx: usize,
    model_id: String,
    api_key: Option<String>,
    sample: SampleParams,
    created: u64,
    req_seq: std::sync::atomic::AtomicU64,
}

fn next_req_id(state: &AppState) -> String {
    let n = state.req_seq.fetch_add(1, Ordering::Relaxed);
    format!("req-{n:016x}")
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn err_resp(status: StatusCode, message: impl Into<String>, kind: &'static str) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorBody {
                message: message.into(),
                kind,
                param: None,
                code: None,
            },
        }),
    )
        .into_response()
}

fn auth_guard(state: &AppState, headers: &HeaderMap) -> Option<Response> {
    let expected = state.api_key.as_deref()?;
    let want = format!("Bearer {expected}");
    let ok = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == want);
    if ok {
        None
    } else {
        Some(err_resp(
            StatusCode::UNAUTHORIZED,
            "缺少或无效的 API Key",
            "invalid_request_error",
        ))
    }
}

/// 启动服务并阻塞到退出。
///
/// # Errors
/// 端口绑定失败或服务异常退出时返回错误。
pub async fn run_server(mut opts: ServeOptions) -> Result<(), String> {
    if opts.decision_head_dir.is_none() {
        let builtin = opts.model_path.join("decision-heads");
        if builtin.is_dir() {
            opts.decision_head_dir = Some(builtin);
        }
    }
    let model_fp = compute_model_fingerprint(&opts.model_path).map_err(|e| e.message)?;
    let mut head_list = Vec::new();
    if let Some(dir) = &opts.decision_head_dir {
        let mcfg = ModelConfig::from_dir(&opts.model_path).map_err(|e| e.message)?;
        head_list = DecisionHead::load_all(dir, mcfg.hidden, &model_fp).map_err(|e| e.message)?;
    }
    let flywheel = match &opts.decision_log_dir {
        Some(d) => Some(
            nihility_iq_engine::flywheel::FlywheelLogger::new(d)
                .map_err(|e| format!("初始化飞轮记录失败: {e}"))?,
        ),
        None => None,
    };
    let flywheel_enabled = flywheel.is_some();
    let mut head_map = BTreeMap::new();
    for (idx, h) in head_list.iter().enumerate() {
        head_map.insert(
            h.name().to_owned(),
            HeadSlotInfo {
                head_idx: idx,
                num_slots: h.num_slots(),
            },
        );
    }
    let state = spawn_worker(
        &opts,
        head_list,
        head_map,
        flywheel,
        flywheel_enabled,
        model_fp,
    )?;
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/metrics", get(metrics_handler))
        .merge(
            Router::new()
                .route("/v1/systemone", post(systemone::system_one))
                .route("/v1/systemone/reload", post(systemone_reload::reload_heads))
                .route_layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .with_state(state);
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("绑定地址 {addr} 失败: {e}"))?;
    tracing::info!(addr = %addr, "HTTP 服务已监听");
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("HTTP 服务运行失败: {e}"))
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.ready.load(Ordering::Relaxed) {
        (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))).into_response()
    } else {
        let msg = state
            .metrics
            .lock()
            .ok()
            .and_then(|m| m.worker_error.clone())
            .unwrap_or_else(|| "模型加载中".to_owned());
        err_resp(StatusCode::SERVICE_UNAVAILABLE, msg, "server_error")
    }
}

async fn models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(r) = auth_guard(&state, &headers) {
        return r;
    }
    let mut data = vec![ModelItem {
        id: state.model_id.clone(),
        object: "model",
        created: state.created,
        owned_by: "nihility-iq",
    }];
    let heads_guard = state.heads.read().ok();
    let head_names: Vec<String> = heads_guard
        .as_ref()
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    for name in head_names {
        data.push(ModelItem {
            id: name.clone(),
            object: "model",
            created: state.created,
            owned_by: "nihility-iq-decision",
        });
    }
    Json(ModelsResponse {
        object: "list",
        data,
    })
    .into_response()
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response {
    let snapshot = state.metrics.lock().map(|m| m.clone()).unwrap_or_default();
    Json(snapshot).into_response()
}

fn build_sample(
    state: &AppState,
    temp: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
) -> SampleParams {
    SampleParams {
        temperature: temp.unwrap_or(state.sample.temperature),
        top_k: top_k.unwrap_or(state.sample.top_k),
        top_p: top_p.unwrap_or(state.sample.top_p),
        min_p: state.sample.min_p,
    }
}

fn stop_vec(s: Option<&StopField>) -> Vec<String> {
    match s {
        None => Vec::new(),
        Some(StopField::One(v)) => vec![v.clone()],
        Some(StopField::Many(v)) => v.clone(),
    }
}

fn submit(
    state: &AppState,
    prompt_ids: Vec<u32>,
    mm: Option<MmJobData>,
    sample: SampleParams,
    max_new: usize,
    stop: Vec<String>,
) -> Result<(UnboundedReceiver<DeltaMsg>, Arc<AtomicBool>), Response> {
    if !state.ready.load(Ordering::Relaxed) {
        return Err(err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "模型尚未加载完成",
            "server_error",
        ));
    }
    if mm.is_none() && prompt_ids.is_empty() {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "提示不能为空",
            "invalid_request_error",
        ));
    }
    if mm.is_none() && prompt_ids.len() >= state.max_ctx {
        return Err(err_resp(
            StatusCode::BAD_REQUEST,
            "提示长度超过模型上下文上限",
            "invalid_request_error",
        ));
    }
    let (tx, rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = GenerateJob {
        prompt_ids,
        mm,
        sample,
        max_new: max_new.max(1),
        stop,
        cancel: Arc::clone(&cancel),
        out: tx,
    };
    let send_res = state
        .jobs
        .lock()
        .map_err(|_| {
            err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "任务队列锁错误",
                "server_error",
            )
        })?
        .send(WorkerJob::Generate(job));
    match send_res {
        Ok(()) => Ok((rx, cancel)),
        Err(_) => Err(err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "推理线程已退出",
            "server_error",
        )),
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    if let Some(r) = auth_guard(&state, &headers) {
        return r;
    }
    let req = match payload {
        Ok(Json(r)) => r,
        Err(e) => {
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!("JSON 解析失败: {e}"),
                "invalid_request_error",
            );
        }
    };
    let mut kw = req.chat_template_kwargs.clone().unwrap_or_default();
    if req.enable_thinking.is_some() {
        kw.enable_thinking = req.enable_thinking;
    }
    if req.reasoning_effort.is_some() {
        kw.reasoning_effort = req.reasoning_effort.clone();
    }
    let resolved = match resolve_tool_choice(req.tools.clone(), req.tool_choice.as_ref()) {
        Ok(r) => r,
        Err(msg) => return err_resp(StatusCode::BAD_REQUEST, msg, "invalid_request_error"),
    };
    let tools_opt = resolved.tools.clone();
    let opts = TemplateOptions {
        enable_thinking: kw.enable_thinking,
        reasoning_effort: kw.reasoning_effort,
        tools: tools_opt.clone(),
        forced_tool: resolved.forced_tool,
    };
    let mut image_sources: Vec<String> = Vec::new();
    for m in &req.messages {
        if let Some(nihility_iq_engine::chat::Content::Parts(parts)) = &m.content {
            for part in parts {
                if let Some(src) = part.image_source() {
                    image_sources.push(src);
                } else if part.part_type == "image" || part.part_type == "image_url" {
                    return err_resp(
                        StatusCode::BAD_REQUEST,
                        "图像片段缺少 image_url/url/image 来源",
                        "invalid_request_error",
                    );
                }
            }
        }
    }
    let (prompt_ids, mm_data) = if image_sources.is_empty() {
        match encode_chat(&state.tokenizer, &req.messages, &opts) {
            Ok(ids) => (ids, None),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.message, "invalid_request_error"),
        }
    } else {
        let mut images = Vec::with_capacity(image_sources.len());
        for src in &image_sources {
            match nihility_iq_engine::vision::ImageInput::from_source(src) {
                Ok(im) => images.push(im),
                Err(e) => {
                    return err_resp(StatusCode::BAD_REQUEST, e.message, "invalid_request_error");
                }
            }
        }
        (
            Vec::new(),
            Some(MmJobData {
                messages: req.messages.clone(),
                opts,
                images,
            }),
        )
    };
    let sample = build_sample(&state, req.temperature, req.top_p, req.top_k);
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(512);
    let stop = stop_vec(req.stop.as_ref());
    let (rx, cancel) = match submit(&state, prompt_ids, mm_data, sample, max_new, stop) {
        Ok(pair) => pair,
        Err(r) => return r,
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    respond(
        &state,
        StreamSetup {
            rx,
            cancel,
            model,
            stream: req.stream.unwrap_or(false),
            include_usage: req
                .stream_options
                .as_ref()
                .and_then(|o| o.include_usage)
                .unwrap_or(false),
            mode: StreamMode::Chat,
            tools: tools_opt,
            forced_prefix: resolved.forced_prefix,
            single_tool_only: resolved.single_tool_only,
        },
    )
    .await
}

async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    if let Some(r) = auth_guard(&state, &headers) {
        return r;
    }
    let req = match payload {
        Ok(Json(r)) => r,
        Err(e) => {
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!("JSON 解析失败: {e}"),
                "invalid_request_error",
            );
        }
    };
    let text = match &req.prompt {
        types::PromptField::Text(s) => s.clone(),
        types::PromptField::Batch(v) if v.len() == 1 => v[0].clone(),
        types::PromptField::Batch(_) => {
            return err_resp(
                StatusCode::BAD_REQUEST,
                "当前仅支持单条 prompt",
                "invalid_request_error",
            );
        }
    };
    let prompt_ids = match state.tokenizer.encode(&text) {
        Ok(ids) => ids,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.message, "invalid_request_error"),
    };
    let sample = build_sample(&state, req.temperature, req.top_p, req.top_k);
    let max_new = req.max_tokens.unwrap_or(128);
    let stop = stop_vec(req.stop.as_ref());
    let (rx, cancel) = match submit(&state, prompt_ids, None, sample, max_new, stop) {
        Ok(pair) => pair,
        Err(r) => return r,
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    respond(
        &state,
        StreamSetup {
            rx,
            cancel,
            model,
            stream: req.stream.unwrap_or(false),
            include_usage: req
                .stream_options
                .as_ref()
                .and_then(|o| o.include_usage)
                .unwrap_or(false),
            mode: StreamMode::Completion,
            tools: None,
            forced_prefix: None,
            single_tool_only: false,
        },
    )
    .await
}
