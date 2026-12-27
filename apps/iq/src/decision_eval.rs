//! 决策前向与评估。

use crate::decision_cmd::DecisionArgs;
use crate::error::AppError;
use nihility_iq_engine::config::ModelConfig;
use nihility_iq_engine::decision::{
    DEFAULT_NUM_SLOTS, DatasetRecord, DecisionHead, QuestionType, compute_model_fingerprint,
    softmax_with_temp,
};
use nihility_iq_engine::engine::{Engine, EngineConfig, EngineEvent, EngineJobSpec, JobKind};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::vision::ImageInput;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

#[derive(Debug, Deserialize, Serialize)]
struct ShardMeta {
    dim: usize,
    sample_ids: Vec<String>,
}

struct BatchOut {
    hidden: Vec<f32>,
    prefill_ms: f64,
    cached_tokens: usize,
    prompt_tokens: usize,
}

fn build_engine(args: &DecisionArgs) -> Result<Engine, AppError> {
    let cfg = EngineConfig {
        model_path: args.model.model.clone(),
        max_ctx: args.model.ctx,
        expert_cache_gb: args.model.vram_expert_gb,
        sample: SampleParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
        },
        seed: 42,
        max_batch: args.max_batch.clamp(1, 4),
        prefill_chunk: args.prefill_chunk,
        kv_pool_gb: args.model.kv_pool_gb,
        kv_cache_dir: args.kv_cache_dir.clone(),
        kv_cache_gb: args.kv_cache_gb,
    };
    Ok(Engine::load(&cfg)?)
}

fn prepare_one(
    engine: &mut Engine,
    rec: &DatasetRecord,
    pack: &Path,
) -> Result<
    (
        String,
        Vec<u32>,
        Option<nihility_iq_engine::engine::OwnedMmData>,
    ),
    AppError,
> {
    let dp = rec.to_prompt(DEFAULT_NUM_SLOTS)?;
    let prompt_text = dp.prompt_text(rec.images.len());
    let mut images = Vec::with_capacity(rec.images.len());
    for p in rec.image_paths(pack) {
        images.push(ImageInput::from_path(&p)?);
    }
    let (ids, mm) = engine.prepare_raw_mm(&prompt_text, &images)?;
    Ok((prompt_text, ids, mm))
}

fn run_batch_hidden(
    engine: &mut Engine,
    records: &[DatasetRecord],
    pack: &Path,
) -> Result<Vec<BatchOut>, AppError> {
    let mut pending = Vec::with_capacity(records.len());
    for rec in records {
        let (_prompt, ids, mm) = prepare_one(engine, rec, pack)?;
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        engine.enqueue_job(EngineJobSpec {
            kind: JobKind::Decision(nihility_iq_engine::decision::DecisionJobSpec::hidden_export()),
            prompt_ids: ids,
            mm,
            sample: SampleParams {
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
            },
            max_new: 1,
            stop: Vec::new(),
            cancel,
            out: tx,
            state_prefix_len: None,
            json_schema: None,
        })?;
        pending.push((rx, None, None));
    }

    let mut stalls = 0usize;
    while pending.iter().any(|(_, h, s)| h.is_none() || s.is_none()) {
        engine.pump()?;
        let mut progressed = false;
        for (rx, h, summary) in &mut pending {
            if summary.is_some() {
                continue;
            }
            loop {
                match rx.try_recv() {
                    Ok(EngineEvent::Decision { output }) => {
                        *h = output.hidden;
                        progressed = true;
                    }
                    Ok(EngineEvent::Done { summary: s }) => {
                        *summary = Some(s);
                        progressed = true;
                        break;
                    }
                    Ok(EngineEvent::Failed { message }) => {
                        return Err(AppError::new(format!("决策前向失败: {message}")));
                    }
                    Ok(EngineEvent::Text { .. }) => {}
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        return Err(AppError::new("决策前向通道意外关闭"));
                    }
                }
            }
        }
        stalls = if progressed { 0 } else { stalls + 1 };
        if stalls > 100_000 {
            return Err(AppError::new("决策前向长时间无进展"));
        }
    }

    let mut out = Vec::with_capacity(pending.len());
    for (_, h, summary) in pending {
        let s = summary.ok_or_else(|| AppError::new("缺少生成统计"))?;
        let hidden = h.ok_or_else(|| AppError::new("缺少 hidden 输出"))?;
        out.push(BatchOut {
            hidden,
            prefill_ms: s.prefill_ms,
            cached_tokens: s.cached_prefix_tokens,
            prompt_tokens: s.prompt_tokens,
        });
    }
    Ok(out)
}

fn log_shard_saved(
    prefill_ms: f64,
    prompt_tokens: usize,
    shard: usize,
    total_shards: usize,
    done_rows: usize,
    elapsed_s: f64,
) {
    tracing::info!(
        shard,
        total_shards,
        done_rows,
        shard_prefill_ms = prefill_ms,
        shard_prompt_tokens = prompt_tokens,
        elapsed_s,
        "hidden 分片已保存"
    );
}

fn shard_complete(dir: &Path, idx: usize, recs: &[DatasetRecord]) -> bool {
    let json_path = dir.join(format!("shard_{idx:05}.json"));
    let bin_path = dir.join(format!("shard_{idx:05}.bin"));
    let Ok(raw) = std::fs::read(&json_path) else {
        return false;
    };
    let Ok(meta) = serde_json::from_slice::<ShardMeta>(&raw) else {
        return false;
    };
    let expected_ids: Vec<&str> = recs.iter().map(|r| r.sample_id.as_str()).collect();
    let got_ids: Vec<&str> = meta.sample_ids.iter().map(String::as_str).collect();
    if meta.dim != 2048 || got_ids != expected_ids {
        return false;
    }
    let expected_bytes = u64::try_from(recs.len().saturating_mul(2048 * 4)).unwrap_or(u64::MAX);
    std::fs::metadata(&bin_path).is_ok_and(|m| m.len() == expected_bytes)
}

pub fn run_dump_hidden(args: &DecisionArgs, records: &[DatasetRecord]) -> Result<(), AppError> {
    let dir = args
        .dump_hidden
        .as_ref()
        .ok_or_else(|| AppError::new("缺少 --dump-hidden 目录"))?;
    std::fs::create_dir_all(dir)?;
    let shard_size = args.shard_size.max(1);
    let total_shards = records.len().div_ceil(shard_size);
    let mut engine: Option<Engine> = None;
    let t0 = Instant::now();
    let mut done_rows = 0usize;

    for (si, chunk) in records.chunks(shard_size).enumerate() {
        if shard_complete(dir, si, chunk) {
            done_rows += chunk.len();
            tracing::info!(shard = si, "跳过已完成 hidden 分片");
            continue;
        }
        if engine.is_none() {
            engine = Some(build_engine(args)?);
        }
        let eng = engine
            .as_mut()
            .ok_or_else(|| AppError::new("引擎初始化失败"))?;
        let outs = run_batch_hidden(eng, chunk, &args.pack)?;
        let mut bin = Vec::with_capacity(outs.len() * 2048 * 4);
        for o in &outs {
            if o.hidden.len() != 2048 {
                return Err(AppError::new("导出 hidden 维度不是 2048"));
            }
            for v in &o.hidden {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let meta = ShardMeta {
            dim: 2048,
            sample_ids: chunk.iter().map(|r| r.sample_id.clone()).collect(),
        };
        let bin_tmp = dir.join(format!("shard_{si:05}.bin.tmp"));
        let json_tmp = dir.join(format!("shard_{si:05}.json.tmp"));
        std::fs::write(&bin_tmp, &bin)?;
        std::fs::write(&json_tmp, serde_json::to_vec_pretty(&meta)?)?;
        std::fs::rename(&bin_tmp, dir.join(format!("shard_{si:05}.bin")))?;
        std::fs::rename(&json_tmp, dir.join(format!("shard_{si:05}.json")))?;
        done_rows += chunk.len();
        let shard_prefill_ms: f64 = outs.iter().map(|o| o.prefill_ms).sum();
        let shard_prompt_tokens: usize = outs.iter().map(|o| o.prompt_tokens).sum();
        log_shard_saved(
            shard_prefill_ms,
            shard_prompt_tokens,
            si + 1,
            total_shards,
            done_rows,
            t0.elapsed().as_secs_f64(),
        );
    }
    Ok(())
}

pub fn run_export_refs(args: &DecisionArgs, records: &[DatasetRecord]) -> Result<(), AppError> {
    let path = args
        .export_refs
        .as_ref()
        .ok_or_else(|| AppError::new("缺少 --export-refs 路径"))?;
    let mcfg = ModelConfig::from_dir(&args.model.model)?;
    let mut engine = build_engine(args)?;
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    for rec in records {
        let (prompt_text, ids, _) = prepare_one(&mut engine, rec, &args.pack)?;
        let mut counts = Vec::new();
        let mut run = 0usize;
        for &t in &ids {
            if t == mcfg.image_token_id {
                run += 1;
            } else if run > 0 {
                counts.push(run);
                run = 0;
            }
        }
        if run > 0 {
            counts.push(run);
        }
        let obj = serde_json::json!({
            "sample_id": rec.sample_id,
            "images": rec.images,
            "ids": ids,
            "image_token_counts": counts,
            "prompt_text": prompt_text,
        });
        serde_json::to_writer(&mut w, &obj)?;
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

struct TypeStats {
    n: usize,
    acc: usize,
    tce_raw: f64,
    tce_cal: f64,
    gce_raw: f64,
    gce_cal: f64,
    score_n: usize,
    score_abs: f64,
    bins_raw: Vec<Vec<(f64, f64)>>,
    bins_cal: Vec<Vec<(f64, f64)>>,
}

fn top1(probs: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > probs[best] {
            best = i;
        }
    }
    best
}

fn bin10(p: f64) -> usize {
    let scaled = (p * 10.0).clamp(0.0, 10.0);
    (0..10).find(|i| scaled < (*i as f64 + 1.0)).unwrap_or(9)
}

impl TypeStats {
    fn new() -> Self {
        Self {
            n: 0,
            acc: 0,
            tce_raw: 0.0,
            tce_cal: 0.0,
            gce_raw: 0.0,
            gce_cal: 0.0,
            score_n: 0,
            score_abs: 0.0,
            bins_raw: vec![Vec::new(); 10],
            bins_cal: vec![Vec::new(); 10],
        }
    }

    fn add(
        &mut self,
        q_type: QuestionType,
        raw_p: &[f64],
        cal_p: &[f64],
        target: &[f64],
        gold: usize,
    ) {
        self.n += 1;
        let raw_pred = top1(raw_p);
        let cal_pred = top1(cal_p);
        if cal_pred == gold {
            self.acc += 1;
        }
        for (i, &cp) in cal_p.iter().enumerate() {
            let y = target.get(i).copied().unwrap_or(0.0);
            let rp = raw_p.get(i).copied().unwrap_or(1e-12).max(1e-12);
            self.tce_raw -= y * rp.ln();
            self.tce_cal -= y * cp.max(1e-12).ln();
        }
        self.gce_raw -= raw_p.get(gold).copied().unwrap_or(1e-12).max(1e-12).ln();
        self.gce_cal -= cal_p.get(gold).copied().unwrap_or(1e-12).max(1e-12).ln();
        if q_type == QuestionType::Score {
            self.score_n += 1;
            let sc: f64 = cal_p.iter().enumerate().map(|(i, &cp)| i as f64 * cp).sum();
            self.score_abs += (sc - gold as f64).abs();
        }
        let r_ok = if raw_pred == gold { 1.0 } else { 0.0 };
        let c_ok = if cal_pred == gold { 1.0 } else { 0.0 };
        self.bins_raw[bin10(raw_p[raw_pred])].push((raw_p[raw_pred], r_ok));
        self.bins_cal[bin10(cal_p[cal_pred])].push((cal_p[cal_pred], c_ok));
    }

    fn ece(bins: &[Vec<(f64, f64)>], n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let mut e = 0.0;
        for b in bins {
            if b.is_empty() {
                continue;
            }
            let ac = b.iter().map(|x| x.0).sum::<f64>() / b.len() as f64;
            let ap = b.iter().map(|x| x.1).sum::<f64>() / b.len() as f64;
            e += (b.len() as f64 / n as f64) * (ac - ap).abs();
        }
        e
    }

    fn summary(&self) -> serde_json::Value {
        let n = self.n.max(1) as f64;
        serde_json::json!({
            "n": self.n,
            "top1_acc": self.acc as f64 / n,
            "target_ce_t1": self.tce_raw / n,
            "target_ce_cal": self.tce_cal / n,
            "gold_ce_t1": self.gce_raw / n,
            "gold_ce_cal": self.gce_cal / n,
            "ece_t1": Self::ece(&self.bins_raw, self.n),
            "ece_cal": Self::ece(&self.bins_cal, self.n),
            "score_mae": if self.score_n > 0 { self.score_abs / self.score_n as f64 } else { 0.0 },
        })
    }
}

pub fn run_eval(args: &DecisionArgs, records: &[DatasetRecord]) -> Result<(), AppError> {
    let head_dir = args
        .decision_head_dir
        .as_ref()
        .ok_or_else(|| AppError::new("评测模式需指定 --decision-head-dir"))?;
    let mcfg = ModelConfig::from_dir(&args.model.model)?;
    let fp = compute_model_fingerprint(&args.model.model)?;
    let heads = DecisionHead::load_all(head_dir, mcfg.hidden, &fp)?;
    let head = match &args.head {
        Some(name) => heads
            .iter()
            .find(|h| h.name() == name.as_str())
            .ok_or_else(|| AppError::new(format!("未找到指定决策头 {name}")))?,
        None => heads
            .first()
            .ok_or_else(|| AppError::new("决策头列表为空"))?,
    };

    let mut engine = build_engine(args)?;
    let mut by_type: HashMap<QuestionType, TypeStats> = HashMap::new();
    for qt in [
        QuestionType::Noul,
        QuestionType::Choice,
        QuestionType::Score,
    ] {
        by_type.insert(qt, TypeStats::new());
    }
    let mut overall = TypeStats::new();
    let mut out_writer = match &args.out {
        Some(p) => Some(BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };

    for chunk in records.chunks(args.max_batch.clamp(1, 4)) {
        let outs = run_batch_hidden(&mut engine, chunk, &args.pack)?;
        for (rec, out) in chunk.iter().zip(outs.iter()) {
            let dp = rec.to_prompt(head.num_slots())?;
            let active = dp.active_slots();
            let logits = head.logits(&out.hidden, &active)?;
            let raw_p = softmax_with_temp(&logits, 1.0)?;
            let cal_p = softmax_with_temp(&logits, head.temperature(rec.q_type))?;
            let (target_full, _) = rec.target_probs(head.num_slots())?;
            let target: Vec<f64> = active.iter().map(|s| target_full[*s]).collect();
            let tsum: f64 = target.iter().sum();
            let target_norm: Vec<f64> = if tsum > 1e-9 {
                target.iter().map(|t| t / tsum).collect()
            } else {
                target.clone()
            };
            let gold = rec.gold_slot()?;
            let gold_idx = gold.min(raw_p.len().saturating_sub(1));
            if let Some(st) = by_type.get_mut(&rec.q_type) {
                st.add(rec.q_type, &raw_p, &cal_p, &target_norm, gold_idx);
            }
            overall.add(rec.q_type, &raw_p, &cal_p, &target_norm, gold_idx);

            if let Some(w) = &mut out_writer {
                let row = serde_json::json!({
                    "sample_id": rec.sample_id,
                    "q_type": rec.q_type.as_str(),
                    "logits": logits,
                    "gold_slot": gold_idx,
                    "target": target_norm,
                    "prefill_ms": out.prefill_ms,
                    "cached_tokens": out.cached_tokens,
                    "prompt_tokens": out.prompt_tokens,
                });
                writeln!(w, "{row}")?;
            }
        }
    }
    if let Some(mut w) = out_writer {
        w.flush()?;
    }

    let per_type = serde_json::json!({
        "noul": by_type.get(&QuestionType::Noul).map(TypeStats::summary).unwrap_or(serde_json::Value::Null),
        "choice": by_type.get(&QuestionType::Choice).map(TypeStats::summary).unwrap_or(serde_json::Value::Null),
        "score": by_type.get(&QuestionType::Score).map(TypeStats::summary).unwrap_or(serde_json::Value::Null),
    });
    let summary = serde_json::json!({
        "model_fingerprint": fp,
        "head": head.name(),
        "count": records.len(),
        "overall": overall.summary(),
        "by_type": per_type,
    });
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{}", serde_json::to_string_pretty(&summary)?)?;
    Ok(())
}
