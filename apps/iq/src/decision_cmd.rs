//! 离线决策命令。

use crate::commands::ModelArgs;
use crate::error::AppError;
use clap::Args;
use nihility_iq_engine::config::ModelConfig;
use nihility_iq_engine::decision::{
    DEFAULT_NUM_SLOTS, DatasetRecord, DecisionHead, QuestionType, build_answer,
    compute_model_fingerprint, softmax_with_temp,
};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

/// 决策命令参数。
#[derive(Debug, Args)]
pub struct DecisionArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    /// 数据集包根目录
    #[arg(long, default_value = "models/systemone_multimodal_v1")]
    pub pack: PathBuf,
    /// 数据切分名
    #[arg(long, default_value = "val")]
    pub split: String,
    /// 最多处理条数
    #[arg(long)]
    pub limit: Option<usize>,
    /// 按来源过滤
    #[arg(long)]
    pub source: Option<String>,
    /// 决策头根目录
    #[arg(long)]
    pub decision_head_dir: Option<PathBuf>,
    /// 指定头名称
    #[arg(long)]
    pub head: Option<String>,
    /// 输出 JSONL 路径
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// 隐藏态导出目录
    #[arg(long)]
    pub dump_hidden: Option<PathBuf>,
    /// 分片条数
    #[arg(long, default_value_t = 512)]
    pub shard_size: usize,
    /// 参考清单路径
    #[arg(long)]
    pub export_refs: Option<PathBuf>,
    /// 仅自检决策头
    #[arg(long, default_value_t = false)]
    pub check_head: bool,
    /// 仅导出 prompt
    #[arg(long, default_value_t = false)]
    pub check_prompts: bool,
    /// 并发槽位数
    #[arg(long, default_value_t = 4)]
    pub max_batch: usize,
    /// 预填充分块数
    #[arg(long, default_value_t = 4096)]
    pub prefill_chunk: usize,
    /// KV 快照目录
    #[arg(long)]
    pub kv_cache_dir: Option<PathBuf>,
    /// 快照预算 GB
    #[arg(long, default_value_t = 0.0)]
    pub kv_cache_gb: f64,
}

fn load_records(args: &DecisionArgs) -> Result<Vec<DatasetRecord>, AppError> {
    let mut out = Vec::new();
    for sp in args
        .split
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let path = args.pack.join("data").join(format!("{sp}.jsonl"));
        let text = std::fs::read_to_string(&path)?;
        for (ln, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let rec: DatasetRecord = serde_json::from_str(line).map_err(|e| {
                AppError::new(format!("解析 {} 第 {} 行失败: {e}", path.display(), ln + 1))
            })?;
            if let Some(src) = &args.source
                && &rec.source != src
            {
                continue;
            }
            if args.limit.is_some_and(|l| out.len() >= l) {
                return Ok(out);
            }
            out.push(rec);
        }
    }
    Ok(out)
}

fn check_prompts_only(args: &DecisionArgs, records: &[DatasetRecord]) -> Result<(), AppError> {
    let num_slots = DEFAULT_NUM_SLOTS;

    let write_prompts = |w: &mut dyn Write| -> Result<(), AppError> {
        for rec in records {
            let dp = rec.to_prompt(num_slots)?;
            let prompt = dp.prompt_text(rec.images.len());
            let line = serde_json::json!({
                "sample_id": rec.sample_id,
                "prompt": prompt,
            });
            writeln!(w, "{line}")?;
        }
        w.flush()?;
        Ok(())
    };
    if let Some(out) = &args.out {
        let mut w = BufWriter::new(std::fs::File::create(out)?);
        write_prompts(&mut w)
    } else {
        let mut w = std::io::stdout().lock();
        write_prompts(&mut w)
    }
}

fn run_check_head(args: &DecisionArgs) -> Result<(), AppError> {
    let dir = args
        .decision_head_dir
        .as_ref()
        .ok_or_else(|| AppError::new("--check-head 需要同时指定 --decision-head-dir"))?;
    let mcfg = ModelConfig::from_dir(&args.model.model)?;
    let fp = compute_model_fingerprint(&args.model.model)?;
    let heads = DecisionHead::load_all(dir, mcfg.hidden, &fp)?;

    let h: Vec<f32> = (0..mcfg.hidden)
        .map(|j| (j % 97) as f32 * 0.013 - 0.61)
        .collect();
    let mut head_summaries = Vec::new();
    for head in &heads {
        let noul_lg = head.logits(&h, &[0, 1])?;
        let choice_active: Vec<usize> = (0..7).collect();
        let choice_lg = head.logits(&h, &choice_active)?;
        let choice_keys: Vec<String> = (0..7).map(|i| format!("k{i}")).collect();
        let levels: Vec<nihility_iq_engine::decision::JVal> = (0..5)
            .map(|i| nihility_iq_engine::decision::JVal::Str(format!("level {i}")))
            .collect();
        let score_lg = head.logits(&h, &[0, 1, 2, 3, 4])?;

        let ans_noul = build_answer(
            QuestionType::Noul,
            &noul_lg,
            head.temperature(QuestionType::Noul),
            &[],
            &[],
        )?;
        let ans_choice = build_answer(
            QuestionType::Choice,
            &choice_lg,
            head.temperature(QuestionType::Choice),
            &choice_keys,
            &[],
        )?;
        let ans_score = build_answer(
            QuestionType::Score,
            &score_lg,
            head.temperature(QuestionType::Score),
            &[],
            &levels,
        )?;
        let p_choice = softmax_with_temp(&choice_lg, head.temperature(QuestionType::Choice))?;

        head_summaries.push(serde_json::json!({
            "name": head.name(),
            "num_slots": head.num_slots(),
            "noul_logits": noul_lg,
            "choice7_logits": choice_lg,
            "score5_logits": score_lg,
            "noul_answer": ans_noul,
            "choice_answer": ans_choice,
            "score_answer": ans_score,
            "choice7_probs_t1": p_choice,
        }));
    }
    let out = serde_json::json!({
        "model_fingerprint": fp,
        "heads": head_summaries,
    });
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{}", serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

/// 运行决策命令。
///
/// # Errors
/// 执行失败时报错。
pub fn run(args: &DecisionArgs) -> Result<(), AppError> {
    if args.check_head {
        return run_check_head(args);
    }
    let records = load_records(args)?;
    if args.check_prompts {
        return check_prompts_only(args, &records);
    }
    if args.export_refs.is_some() {
        return crate::decision_eval::run_export_refs(args, &records);
    }
    if args.dump_hidden.is_some() {
        return crate::decision_eval::run_dump_hidden(args, &records);
    }
    crate::decision_eval::run_eval(args, &records)
}
