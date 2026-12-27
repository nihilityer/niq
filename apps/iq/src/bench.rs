//! 预填充与解码吞吐基准（含并发批基准）。

use super::commands::{ModelArgs, make_engine_cfg};
use crate::error::AppError;
use nihility_iq_engine::engine::Engine;
use nihility_iq_engine::sampler::SampleParams;
use std::io::{self, Write};

/// `bench` 参数集合。
pub struct BenchArgs {
    /// 模型参数
    pub model: ModelArgs,
    /// 预填充 token 数
    pub pp: usize,
    /// 解码 token 数
    pub tg: usize,
    /// 并发请求数（1..=4）
    pub batch: usize,
    /// 单块 prefill token 数
    pub prefill_chunk: usize,
}

/// 执行吞吐基准测试。
pub fn bench(args: &BenchArgs) -> Result<(), AppError> {
    let sample = SampleParams {
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
    };
    let mut cfg = make_engine_cfg(&args.model, sample)?;
    if !(1..=4).contains(&args.batch) {
        return Err(AppError::new("--batch 需在 1..=4 范围内".to_owned()));
    }
    cfg.max_batch = args.batch;
    cfg.prefill_chunk = args.prefill_chunk.clamp(128, 8192);
    let mut engine = Engine::load(&cfg)?;
    let base = engine.tokenizer().encode(
        "人工智能正在改变世界，我们需要高效稳定的本地推理引擎。Rust 语言提供了安全与速度。",
    )?;
    let mut prompt_ids = Vec::with_capacity(args.pp.max(1));
    while prompt_ids.len() < args.pp.max(1) {
        prompt_ids.extend_from_slice(&base);
    }
    prompt_ids.truncate(args.pp.max(1));

    let warm_ids: Vec<u32> = prompt_ids.iter().take(8).copied().collect();
    let _ = engine.generate(&warm_ids, None, 4, &[], |_t, _r| true)?;

    engine.reset_session()?;
    if !(1..=4).contains(&args.batch) {
        return Err(AppError::new("--batch 需在 1..=4 范围内".to_owned()));
    }
    let report = if args.batch == 1 {
        let summary = engine.generate(&prompt_ids, None, args.tg.max(1), &[], |_t, _r| true)?;
        let prefill_tps = if summary.prefill_ms > 0.0 {
            summary.prompt_tokens as f64 * 1000.0 / summary.prefill_ms
        } else {
            0.0
        };
        let decode_tps = if summary.decode_ms > 0.0 {
            summary.completion_tokens as f64 * 1000.0 / summary.decode_ms
        } else {
            0.0
        };
        serde_json::json!({
            "batch": 1,
            "prefill_tokens": summary.prompt_tokens,
            "decode_tokens": summary.completion_tokens,
            "prefill_ms": summary.prefill_ms,
            "decode_ms": summary.decode_ms,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "expert_hit_rate": engine.hit_rate(),
            "expert_slots_per_layer": engine.cache_mem_info().0,
            "vram_allocated_mb": engine.cache_mem_info().1 / 1_000_000,
            "prefill_gpu_wait_ms": engine.prefill_breakdown_ms()[0],
            "decode_busy_ms": engine.decode_busy_ms(),
        })
    } else {
        run_bench_batch(&mut engine, &prompt_ids, args.pp, args.tg, args.batch)?
    };
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

fn run_bench_batch(
    engine: &mut Engine,
    base_prompt: &[u32],
    pp: usize,
    tg: usize,
    batch: usize,
) -> Result<serde_json::Value, AppError> {
    let t_all = std::time::Instant::now();
    let mut rxs = Vec::with_capacity(batch);
    let mut expected_prompt_tokens = 0usize;
    for i in 0..batch {
        let mut ids = engine
            .tokenizer()
            .encode(&format!("独立测试会话编号 {i}："))?;
        ids.extend_from_slice(base_prompt);
        ids.truncate(pp.max(1));
        expected_prompt_tokens += ids.len();
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let spec = nihility_iq_engine::engine::EngineJobSpec {
            kind: nihility_iq_engine::engine::JobKind::Generate,
            prompt_ids: ids,
            mm: None,
            sample: SampleParams {
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            },
            max_new: tg.max(1),
            stop: Vec::new(),
            cancel,
            out: tx,
            state_prefix_len: None,
            json_schema: None,
        };
        engine.enqueue_job(spec)?;
        rxs.push(rx);
    }
    let mut done_count = 0usize;
    let mut completion_total = 0usize;
    let mut cached_total = 0usize;
    let mut errors = Vec::new();
    while done_count < batch {
        let more = engine.pump()?;
        for rx in &rxs {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    nihility_iq_engine::engine::EngineEvent::Done { summary } => {
                        done_count += 1;
                        completion_total += summary.completion_tokens;
                        cached_total += summary.cached_prefix_tokens;
                    }
                    nihility_iq_engine::engine::EngineEvent::Failed { message } => {
                        done_count += 1;
                        errors.push(message);
                    }
                    nihility_iq_engine::engine::EngineEvent::Text { .. }
                    | nihility_iq_engine::engine::EngineEvent::Decision { .. } => {}
                }
            }
        }
        if !more && done_count < batch {
            for rx in &rxs {
                while let Ok(ev) = rx.try_recv() {
                    if let nihility_iq_engine::engine::EngineEvent::Done { summary } = ev {
                        done_count += 1;
                        completion_total += summary.completion_tokens;
                        cached_total += summary.cached_prefix_tokens;
                    }
                }
            }
            if done_count < batch {
                return Err(AppError::new(format!(
                    "批基准未收齐结果：{done_count}/{batch}"
                )));
            }
        }
    }
    let wall_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let decode_busy_ms = engine.decode_busy_ms();
    let sched = engine.scheduler_metrics();
    Ok(serde_json::json!({
        "batch": batch,
        "prefill_tokens": expected_prompt_tokens,
        "decode_tokens": completion_total,
        "wall_ms": wall_ms,
        "cached_prefix_tokens": cached_total,
        "aggregate_decode_tps": if decode_busy_ms > 0.0 { completion_total as f64 * 1000.0 / decode_busy_ms } else { 0.0 },
        "aggregate_wall_tps": if wall_ms > 0.0 { completion_total as f64 * 1000.0 / wall_ms } else { 0.0 },
        "per_stream_decode_tps": if decode_busy_ms > 0.0 { (completion_total / batch) as f64 * 1000.0 / decode_busy_ms } else { 0.0 },
        "expert_hit_rate": engine.hit_rate(),
        "expert_slots_per_layer": engine.cache_mem_info().0,
        "vram_allocated_mb": engine.cache_mem_info().1 / 1_000_000,
        "pool_pages": [sched.pool_pages_total, sched.pool_pages_free, sched.pool_pages_cached],
        "errors": errors,
    }))
}
