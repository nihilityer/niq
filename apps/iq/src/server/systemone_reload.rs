//! 热重载接口。

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;

use super::job_types::{ReloadHeadsMsg, WorkerJob};
use super::{AppState, auth_guard, err_resp};

#[derive(Debug, Serialize)]
struct ReloadOk {
    reloaded: Vec<String>,
}

pub(super) async fn reload_heads(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(r) = auth_guard(&state, &headers) {
        return r;
    }
    let Some(dir) = state.decision_head_dir.clone() else {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "未配置 --decision-head-dir",
            "invalid_request_error",
        );
    };
    let (tx, rx) = oneshot::channel();
    let msg = WorkerJob::ReloadHeads(ReloadHeadsMsg { dir, reply: tx });
    let send_res = match state.jobs.lock() {
        Ok(guard) => guard.send(msg),
        Err(_) => {
            return err_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                "任务队列锁错误",
                "server_error",
            );
        }
    };
    if send_res.is_err() {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "推理线程已退出",
            "server_error",
        );
    }
    match tokio::time::timeout(Duration::from_secs(30), rx).await {
        Ok(Ok(Ok(infos))) => {
            let mut map = std::collections::BTreeMap::new();
            let mut names = Vec::with_capacity(infos.len());
            for info in &infos {
                map.insert(
                    info.name.clone(),
                    super::HeadSlotInfo {
                        head_idx: info.head_idx,
                        num_slots: info.num_slots,
                    },
                );
                names.push(info.name.clone());
            }
            names.sort();
            match state.heads.write() {
                Ok(mut w) => {
                    *w = map;
                    Json(ReloadOk { reloaded: names }).into_response()
                }
                Err(_) => err_resp(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "决策头表锁错误",
                    "server_error",
                ),
            }
        }
        Ok(Ok(Err(msg))) => err_resp(StatusCode::BAD_REQUEST, msg, "invalid_request_error"),
        _ => err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "热重载超时或通道关闭",
            "server_error",
        ),
    }
}
