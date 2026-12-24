//! 推理工作线程与指标维护。

use super::stream::DeltaMsg;
use super::{AppState, ServeOptions, epoch_secs};
use nihility_iq_engine::chat::{Message, TemplateOptions};
use nihility_iq_engine::engine::{Engine, EngineConfig, GenSummary};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::tokenizer::Tokenizer;
use nihility_iq_engine::vision::{ImageInput, MultimodalRequest};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
    /// GPU 页缓存命中 token 累计
    pub gpu_hit_tokens: u64,
    /// SSD 恢复命中 token 累计
    pub ssd_hit_tokens: u64,
    /// SSD 快照条目数
    pub ssd_cache_entries: usize,
}

pub fn spawn_worker(opts: &ServeOptions) -> Result<Arc<AppState>, String> {
    let tok = Arc::new(Tokenizer::from_hf_dir(&opts.model_path).map_err(|e| e.message)?);

    let (tx, rx) = std::sync::mpsc::channel::<GenerateJob>();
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

fn run_engine_worker(
    cfg: &EngineConfig,
    rx: &std::sync::mpsc::Receiver<GenerateJob>,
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

    while let Ok(job) = rx.recv() {
        let out = job.out.clone();
        let cancel = Arc::clone(&job.cancel);
        let mut cb = move |text: &str, reasoning: bool| -> bool {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            out.send(DeltaMsg::Text {
                text: text.to_owned(),
                reasoning,
            })
            .is_ok()
        };
        let res = match &job.mm {
            Some(mm) => engine.generate_multimodal(
                MultimodalRequest {
                    messages: &mm.messages,
                    opts: &mm.opts,
                    images: &mm.images,
                },
                Some(job.sample),
                job.max_new,
                &job.stop,
                &mut cb,
            ),
            None => engine.generate(
                &job.prompt_ids,
                Some(job.sample),
                job.max_new,
                &job.stop,
                &mut cb,
            ),
        };
        match res {
            Ok(summary) => {
                update_metrics(metrics, &engine, &summary);
                if job.out.send(DeltaMsg::Done { summary }).is_err() {
                    tracing::debug!("结果接收通道已关闭");
                }
            }
            Err(e) => {
                if job
                    .out
                    .send(DeltaMsg::Failed { message: e.message })
                    .is_err()
                {
                    tracing::debug!("结果接收通道已关闭");
                }
            }
        }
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
        let sm = engine.scheduler_metrics();
        m.gpu_hit_tokens = sm.gpu_hit_tokens;
        m.ssd_hit_tokens = sm.ssd_hit_tokens;
        m.ssd_cache_entries = sm.ssd_entries;
    }
}
