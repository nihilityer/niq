//! 推理工作线程与指标维护（连续批调度泵）。

use super::stream::DeltaMsg;
use super::{AppState, ServeOptions, epoch_secs};
use nihility_iq_engine::chat::{Message, TemplateOptions};
use nihility_iq_engine::engine::{Engine, EngineConfig, EngineEvent, EngineJobSpec, GenSummary};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::tokenizer::Tokenizer;
use nihility_iq_engine::vision::{ImageInput, MultimodalRequest};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;

pub struct MmJobData {
    pub messages: Vec<Message>,
    pub opts: TemplateOptions,
    pub images: Vec<ImageInput>,
}

pub struct GenerateJob {
    pub prompt_ids: Vec<u32>,
    pub mm: Option<MmJobData>,
    pub sample: SampleParams,
    pub max_new: usize,
    pub stop: Vec<String>,
    pub cancel: Arc<AtomicBool>,
    pub out: UnboundedSender<DeltaMsg>,
}

/// 服务指标快照。
#[derive(Debug, Clone, Default, Serialize)]
pub struct MetricsSnapshot {
    /// 完成请求数
    pub requests_total: u64,
    /// 累计提示 token
    pub prompt_tokens_total: u64,
    /// 累计生成 token
    pub completion_tokens_total: u64,
    /// 最近预填充速度
    pub last_prefill_tps: f64,
    /// 最近解码速度
    pub last_decode_tps: f64,
    /// 最近预填充毫秒
    pub last_prefill_ms: f64,
    /// 最近解码毫秒
    pub last_decode_ms: f64,
    /// 最近复用前缀 token 数
    pub last_cached_prefix_tokens: usize,
    /// 最近专家命中率
    pub last_hit_rate: f64,
    /// 工作线程错误信息
    pub worker_error: Option<String>,
    /// 活跃调度请求数
    pub active_requests: usize,
    /// 当前解码批大小
    pub decode_batch: usize,
    /// GPU 页缓存命中 token 累计
    pub gpu_hit_tokens: u64,
    /// SSD 恢复命中 token 累计
    pub ssd_hit_tokens: u64,
    /// SSD 快照条目数
    pub ssd_cache_entries: usize,
}

struct JobCtx {
    out: UnboundedSender<DeltaMsg>,
    rx: mpsc::Receiver<EngineEvent>,
    cancel: Arc<AtomicBool>,
    done: bool,
}

pub fn spawn_worker(opts: &ServeOptions) -> Result<Arc<AppState>, String> {
    let tok = Arc::new(Tokenizer::from_hf_dir(&opts.model_path).map_err(|e| e.message)?);

    let (tx, rx) = mpsc::channel::<GenerateJob>();
    let ready = Arc::new(AtomicBool::new(false));
    let metrics = Arc::new(Mutex::new(MetricsSnapshot::default()));
    let engine_cfg = EngineConfig {
        model_path: opts.model_path.clone(),
        max_ctx: opts.max_ctx,
        expert_cache_gb: opts.expert_cache_gb,
        sample: opts.sample,
        seed: 42,
        max_batch: opts.max_batch,
        prefill_chunk: opts.prefill_chunk,
        kv_pool_gb: opts.kv_pool_gb,
        kv_cache_dir: opts.kv_cache_dir.clone(),
        kv_cache_gb: opts.kv_cache_gb,
    };
    let ready_c = Arc::clone(&ready);
    let metrics_c = Arc::clone(&metrics);

    std::thread::Builder::new()
        .name("niq-engine".to_owned())
        .spawn(move || run_engine_worker(&engine_cfg, &rx, &ready_c, &metrics_c))
        .map_err(|e| format!("启动推理线程失败: {e}"))?;

    Ok(Arc::new(AppState {
        ready,
        jobs: Arc::new(Mutex::new(tx)),
        metrics,
        tokenizer: tok,
        max_ctx: opts.max_ctx,
        model_id: opts.model_id.clone(),
        api_key: opts.api_key.clone(),
        sample: opts.sample,
        created: epoch_secs(),
        req_seq: std::sync::atomic::AtomicU64::new(1),
    }))
}

fn submit_one(engine: &mut Engine, job: GenerateJob, ctxs: &mut Vec<JobCtx>) {
    let GenerateJob {
        prompt_ids,
        mm,
        sample,
        max_new,
        stop,
        cancel,
        out,
    } = job;
    let (prompt_ids, mm_data) = match mm {
        Some(mm) => {
            let req = MultimodalRequest {
                messages: &mm.messages,
                opts: &mm.opts,
                images: &mm.images,
            };
            match engine.prepare_multimodal_job(req) {
                Ok(pair) => pair,
                Err(e) => {
                    drop(out.send(DeltaMsg::Failed { message: e.message }));
                    return;
                }
            }
        }
        None => (prompt_ids, None),
    };
    let (tx, rx) = mpsc::channel::<EngineEvent>();
    let spec = EngineJobSpec {
        prompt_ids,
        mm: mm_data,
        sample,
        max_new,
        stop,
        cancel: Arc::clone(&cancel),
        out: tx,
    };
    match engine.enqueue_job(spec) {
        Ok(_) => ctxs.push(JobCtx {
            out,
            rx,
            cancel,
            done: false,
        }),
        Err(e) => {
            drop(out.send(DeltaMsg::Failed { message: e.message }));
        }
    }
}

fn drain_ctxs(ctxs: &mut Vec<JobCtx>, metrics: &Arc<Mutex<MetricsSnapshot>>, engine: &Engine) {
    for ctx in ctxs.iter_mut() {
        loop {
            match ctx.rx.try_recv() {
                Ok(EngineEvent::Text { text, reasoning }) => {
                    if ctx.out.send(DeltaMsg::Text { text, reasoning }).is_err() {
                        ctx.cancel.store(true, Ordering::Relaxed);
                        ctx.done = true;
                        break;
                    }
                }
                Ok(EngineEvent::Done { summary }) => {
                    drop(ctx.out.send(DeltaMsg::Done { summary }));
                    update_metrics(metrics, engine, &summary);
                    ctx.done = true;
                    break;
                }
                Ok(EngineEvent::Failed { message }) => {
                    drop(ctx.out.send(DeltaMsg::Failed { message }));
                    ctx.done = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    ctx.done = true;
                    break;
                }
            }
        }
    }
    ctxs.retain(|c| !c.done);
}

fn update_live_metrics(metrics: &Arc<Mutex<MetricsSnapshot>>, engine: &Engine) {
    let sm = engine.scheduler_metrics();
    if let Ok(mut m) = metrics.lock() {
        m.active_requests = sm.active_jobs;
        m.decode_batch = sm.decode_batch;
        m.gpu_hit_tokens = sm.gpu_hit_tokens;
        m.ssd_hit_tokens = sm.ssd_hit_tokens;
        m.ssd_cache_entries = sm.ssd_entries;
    }
}

fn run_engine_worker(
    cfg: &EngineConfig,
    rx: &mpsc::Receiver<GenerateJob>,
    ready: &AtomicBool,
    metrics: &Arc<Mutex<MetricsSnapshot>>,
) {
    let mut engine = match Engine::load(cfg) {
        Ok(e) => e,
        Err(err) => {
            if let Ok(mut m) = metrics.lock() {
                m.worker_error = Some(err.message.clone());
            }
            tracing::error!(error = %err.message, "引擎加载失败");
            return;
        }
    };
    ready.store(true, Ordering::Relaxed);
    tracing::info!("推理引擎加载完成");

    let mut ctxs: Vec<JobCtx> = Vec::new();
    let mut incoming_closed = false;
    loop {
        loop {
            match rx.try_recv() {
                Ok(job) => submit_one(&mut engine, job, &mut ctxs),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    incoming_closed = true;
                    break;
                }
            }
        }

        if !engine.has_work() && ctxs.is_empty() {
            if incoming_closed {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(job) => submit_one(&mut engine, job, &mut ctxs),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }

        match engine.pump() {
            Ok(_) => {}
            Err(e) => {
                if let Ok(mut m) = metrics.lock() {
                    m.worker_error = Some(e.message.clone());
                }
                ready.store(false, Ordering::Relaxed);
                for ctx in &ctxs {
                    drop(ctx.out.send(DeltaMsg::Failed {
                        message: e.message.clone(),
                    }));
                }
                tracing::error!(error = %e.message, "推理调度致命错误");
                return;
            }
        }
        drain_ctxs(&mut ctxs, metrics, &engine);
        update_live_metrics(metrics, &engine);
    }
}

fn update_metrics(metrics: &Arc<Mutex<MetricsSnapshot>>, engine: &Engine, summary: &GenSummary) {
    if let Ok(mut m) = metrics.lock() {
        m.requests_total += 1;
        m.prompt_tokens_total += u64::try_from(summary.prompt_tokens).unwrap_or(0);
        m.completion_tokens_total += u64::try_from(summary.completion_tokens).unwrap_or(0);
        m.last_prefill_ms = summary.prefill_ms;
        m.last_decode_ms = summary.decode_ms;
        let pref_n = summary
            .prompt_tokens
            .saturating_sub(summary.cached_prefix_tokens);
        m.last_prefill_tps = if summary.prefill_ms > 0.0 {
            pref_n as f64 * 1000.0 / summary.prefill_ms
        } else {
            0.0
        };
        m.last_decode_tps = if summary.decode_ms > 0.0 {
            summary.completion_tokens as f64 * 1000.0 / summary.decode_ms
        } else {
            0.0
        };
        m.last_cached_prefix_tokens = summary.cached_prefix_tokens;
        m.last_hit_rate = engine.hit_rate();
    }
}
