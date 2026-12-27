//! 决策接口。

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use nihility_iq_engine::decision::{
    DecisionAnswer, DecisionJobSpec, DecisionPrompt, JVal, MapEntries, python_json_dumps,
    strip_asset_refs,
};
use nihility_iq_engine::vision::ImageInput;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::oneshot;

use super::job_types::{DecisionHttpJob, WorkerJob};
use super::{AppState, auth_guard, err_resp, systemone_body};
use nihility_iq_engine::flywheel::{PendingLog, criteria_to_dataset_json};
use std::collections::HashMap;

const MAX_QUESTIONS_PER_REQ: usize = 256;
const JOB_TIMEOUT_SECS: u64 = 300;

#[derive(Debug, Deserialize)]
struct QuestionInput {
    #[serde(rename = "type")]
    qtype: String,
    instructions: JVal,
    #[serde(default)]
    criteria: Option<JVal>,
}

#[derive(Debug, Deserialize)]
struct AssetInput {
    #[serde(rename = "type")]
    asset_type: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    data_base64: Option<String>,
    #[serde(default)]
    part: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SystemOneRequest {
    model: String,
    state: JVal,
    questions: MapEntries<QuestionInput>,
    #[serde(default)]
    assets: Option<MapEntries<AssetInput>>,
    #[serde(default)]
    images: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct UsageOut {
    input_tokens: usize,
    output_tokens: usize,
}

#[derive(Debug, Serialize)]
struct SystemOneResponse {
    model: String,
    answers: MapEntries<DecisionAnswer>,
    usage: UsageOut,
    request_id: String,
}

fn text_of(v: &JVal) -> String {
    v.as_str()
        .map_or_else(|| python_json_dumps(v), str::to_owned)
}

fn raw_bytes_of_source(src: &str) -> Option<Vec<u8>> {
    if let Some(rest) = src.strip_prefix("data:") {
        let (_, payload) = rest.split_once(',')?;
        let clean: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        return base64::engine::general_purpose::STANDARD
            .decode(clean.as_bytes())
            .ok();
    }
    let p = src.strip_prefix("file://").unwrap_or(src);
    std::fs::read(p).ok()
}

type InputsOut = (String, Arc<Vec<ImageInput>>, Vec<Vec<u8>>);

fn build_inputs(
    req: &SystemOneRequest,
    part_files: &HashMap<String, Vec<u8>>,
) -> Result<InputsOut, String> {
    let mut images: Vec<ImageInput> = Vec::new();
    let mut raw_list: Vec<Vec<u8>> = Vec::new();
    if let Some(srcs) = &req.images {
        for src in srcs {
            let im = ImageInput::from_source(src).map_err(|e| e.message)?;
            raw_list.push(raw_bytes_of_source(src).unwrap_or_default());
            images.push(im);
        }
    }
    let mut asset_keys = Vec::new();
    if let Some(assets) = &req.assets {
        for (key, a) in &assets.0 {
            if a.asset_type != "image" {
                return Err(format!("暂仅支持 image 资产: {key}"));
            }
            let im = if let Some(part) = &a.part {
                let raw = part_files
                    .get(part)
                    .ok_or_else(|| format!("multipart 中找不到资产 {key} 对应的部件 {part}"))?;
                raw_list.push(raw.clone());
                ImageInput::from_bytes(raw).map_err(|e| e.message)?
            } else {
                if let Some(f) = &a.format
                    && !matches!(f.as_str(), "png" | "jpg" | "jpeg")
                {
                    return Err(format!("资产 {key} format 不支持: {f}"));
                }
                let b64 = a
                    .data_base64
                    .as_ref()
                    .ok_or_else(|| format!("资产 {key} 缺少 data_base64 或 part"))?;
                let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(clean.as_bytes())
                    .map_err(|e| format!("资产 {key} base64 解码失败: {e}"))?;
                raw_list.push(bytes.clone());
                ImageInput::from_bytes(&bytes).map_err(|e| e.message)?
            };
            images.push(im);
            asset_keys.push(key.clone());
        }
    }
    let state_val = if asset_keys.is_empty() {
        req.state.clone()
    } else {
        strip_asset_refs(&req.state, &asset_keys)
    };
    Ok((text_of(&state_val), Arc::new(images), raw_list))
}

fn question_prompt(
    q: &QuestionInput,
    state_text: &str,
    num_slots: usize,
) -> Result<(DecisionPrompt, String), String> {
    let instr = text_of(&q.instructions);
    match q.qtype.as_str() {
        "noul" => {
            let (t, f) = match &q.criteria {
                None | Some(JVal::Null) => (None, None),
                Some(JVal::Obj(_)) => {
                    let c = q.criteria.as_ref();
                    (
                        c.and_then(|v| v.get("true").cloned()),
                        c.and_then(|v| v.get("false").cloned()),
                    )
                }
                Some(_) => return Err("noul criteria 必须是对象".to_owned()),
            };
            let cj = criteria_to_dataset_json(
                "noul",
                q.criteria.as_ref().unwrap_or(&JVal::Null),
                (JVal::Str("Yes".to_owned()), JVal::Str("No".to_owned())),
            );
            let dp = DecisionPrompt::new_noul(state_text.to_owned(), instr, t, f, num_slots)
                .map_err(|e| e.message)?;
            Ok((dp, cj))
        }
        "choice" => match &q.criteria {
            Some(JVal::Obj(pairs)) => {
                let cj = criteria_to_dataset_json(
                    "choice",
                    &q.criteria.clone().unwrap_or(JVal::Null),
                    (JVal::Null, JVal::Null),
                );
                DecisionPrompt::new_choice(state_text.to_owned(), instr, pairs.clone(), num_slots)
                    .map(|dp| (dp, cj))
                    .map_err(|e| e.message)
            }
            _ => Err("choice criteria 必须是对象".to_owned()),
        },
        "score" => match &q.criteria {
            Some(JVal::Arr(vals)) => {
                let cj = criteria_to_dataset_json(
                    "score",
                    &q.criteria.clone().unwrap_or(JVal::Null),
                    (JVal::Null, JVal::Null),
                );
                DecisionPrompt::new_score(state_text.to_owned(), instr, vals.clone(), num_slots)
                    .map(|dp| (dp, cj))
                    .map_err(|e| e.message)
            }
            _ => Err("score criteria 必须是数组".to_owned()),
        },
        other => Err(format!("不支持的题型 {other}（仅支持 noul/choice/score）")),
    }
}

pub(super) async fn system_one(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(r) = auth_guard(&state, &headers) {
        return r;
    }
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let ce = headers
        .get(axum::http::header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok());
    let (req, part_files) = match systemone_body::parse_request_body(ct, ce, &body) {
        Ok(v) => v,
        Err(msg) => return err_resp(StatusCode::BAD_REQUEST, msg, "invalid_request_error"),
    };
    if !state.ready.load(Ordering::Relaxed) {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "模型尚未加载完成",
            "server_error",
        );
    }
    let (head_idx, num_slots) = {
        let Ok(heads) = state.heads.read() else {
            return err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "决策头表锁错误",
                "server_error",
            );
        };
        if heads.is_empty() {
            return err_resp(
                StatusCode::SERVICE_UNAVAILABLE,
                "未加载决策头（模型目录需包含 decision-heads 子目录，或通过 --decision-head-dir 指定）",
                "server_error",
            );
        }
        let Some(hinfo) = heads.get(&req.model) else {
            let avail: Vec<&str> = heads.keys().map(String::as_str).collect();
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!(
                    "未找到决策头 model={}，可用头: {}",
                    req.model,
                    avail.join(", ")
                ),
                "invalid_request_error",
            );
        };
        (hinfo.head_idx, hinfo.num_slots)
    };

    if req.questions.0.is_empty() || req.questions.0.len() > MAX_QUESTIONS_PER_REQ {
        return err_resp(
            StatusCode::BAD_REQUEST,
            format!("questions 数量须在 1..={MAX_QUESTIONS_PER_REQ} 之间"),
            "invalid_request_error",
        );
    }
    let mut seen = BTreeSet::new();
    for (qid, _) in &req.questions.0 {
        if !seen.insert(qid.as_str()) {
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!("questions 键重复: {qid}"),
                "invalid_request_error",
            );
        }
    }

    let (state_text, images, raw_images) = match build_inputs(&req, &part_files) {
        Ok(v) => v,
        Err(msg) => {
            return err_resp(StatusCode::BAD_REQUEST, msg, "invalid_request_error");
        }
    };
    let mut prompts = Vec::with_capacity(req.questions.0.len());
    for (qid, q) in &req.questions.0 {
        match question_prompt(q, &state_text, num_slots) {
            Ok((dp, cj)) => prompts.push((qid.clone(), dp, cj, text_of(&q.instructions))),
            Err(msg) => {
                return err_resp(
                    StatusCode::BAD_REQUEST,
                    format!("问题 {qid} 非法: {msg}"),
                    "invalid_request_error",
                );
            }
        }
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let mut pending = Vec::with_capacity(prompts.len());
    for (qid, dp, criteria_json, instr_text) in prompts {
        let (tx, rx) = oneshot::channel();
        let log_ctx = if state.flywheel_enabled {
            Some(PendingLog {
                head: req.model.clone(),
                model_fingerprint: state.model_fp.clone(),
                q_type: dp.q_type().as_str().to_owned(),
                state_text: state_text.clone(),
                instructions_text: instr_text,
                criteria_json,
                images_raw: raw_images.clone(),
            })
        } else {
            None
        };
        let job = DecisionHttpJob {
            prompt_text: dp.prompt_text(images.len()),
            images: Arc::clone(&images),
            spec: DecisionJobSpec {
                head_idx,
                q_type: dp.q_type(),
                active_slots: dp.active_slots(),
                choice_keys: dp.choice_keys(),
                levels: dp.score_levels().to_vec(),
                export_hidden: false,
            },
            cancel: Arc::clone(&cancel),
            reply: tx,
            log_ctx,
            state_prefix_text: Some(dp.state_prefix_text(images.len())),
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
            })
            .and_then(|txs| {
                txs.send(WorkerJob::SystemOne(job)).map_err(|_| {
                    err_resp(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "推理线程已退出",
                        "server_error",
                    )
                })
            });
        if let Err(r) = send_res {
            cancel.store(true, Ordering::Relaxed);
            return r;
        }
        pending.push((qid, rx));
    }

    let mut answers = Vec::with_capacity(pending.len());
    let mut input_tokens = 0usize;
    for (qid, rx) in pending {
        let res = tokio::time::timeout(Duration::from_secs(JOB_TIMEOUT_SECS), rx).await;
        match res {
            Ok(Ok(Ok(val))) => {
                tracing::info!(
                    question = %qid,
                    input_tokens = val.input_tokens,
                    cached_prefix_tokens = val.cached_prefix_tokens,
                    prefill_ms = val.prefill_ms,
                    "SystemOne 决策完成"
                );
                input_tokens = input_tokens.saturating_add(val.input_tokens);
                answers.push((qid, val.answer));
            }
            Ok(Ok(Err(fail))) => {
                cancel.store(true, Ordering::Relaxed);
                let status = if fail.bad_request {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return err_resp(
                    status,
                    fail.message,
                    if fail.bad_request {
                        "invalid_request_error"
                    } else {
                        "server_error"
                    },
                );
            }
            Ok(Err(_closed)) => {
                cancel.store(true, Ordering::Relaxed);
                return err_resp(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "推理任务通道关闭",
                    "server_error",
                );
            }
            Err(_elapsed) => {
                cancel.store(true, Ordering::Relaxed);
                return err_resp(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "决策请求超时",
                    "server_error",
                );
            }
        }
    }

    let request_id = format!("req-{:016x}", state.req_seq.fetch_add(1, Ordering::Relaxed));
    Json(SystemOneResponse {
        model: req.model,
        answers: MapEntries(answers),
        usage: UsageOut {
            input_tokens,
            output_tokens: 0,
        },
        request_id,
    })
    .into_response()
}
