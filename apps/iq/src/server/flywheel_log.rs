//! 飞轮日志记录器。

use nihility_iq_engine::decision::{DecisionAnswer, JVal, python_json_dumps};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SEG_SIZE: usize = 64;
const FLUSH_IDLE_SECS: u64 = 2;

/// 飞轮上下文。
#[derive(Debug, Clone)]
pub struct PendingLog {
    /// 头名称
    pub head: String,
    /// 模型指纹
    pub model_fingerprint: String,
    /// 题型字符串
    pub q_type: String,
    /// state 文本
    pub state_text: String,
    /// 问题正文
    pub instructions_text: String,
    /// 选项 JSON 串
    pub criteria_json: String,
    /// 图像原始字节
    pub images_raw: Vec<Vec<u8>>,
}

struct LogItem {
    meta: PendingLog,
    answer: DecisionAnswer,
    hidden: Vec<f32>,
}

/// 日志器句柄。
#[derive(Clone)]
pub struct FlywheelLogger {
    tx: SyncSender<LogItem>,
    dropped: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    errors: Arc<AtomicU64>,
}

impl FlywheelLogger {
    /// 创建并启动写线程。
    ///
    /// # Errors
    /// 初始化失败时报错。
    pub fn new(dir: &Path) -> Result<Self, String> {
        ensure_dir(dir)?;
        ensure_dir(&dir.join("images"))?;
        let (tx, rx) = sync_channel::<LogItem>(4096);
        let dropped = Arc::new(AtomicU64::new(0));
        let written = Arc::new(AtomicU64::new(0));
        let errors = Arc::new(AtomicU64::new(0));
        let d_c = Arc::clone(&dropped);
        let w_c = Arc::clone(&written);
        let e_c = Arc::clone(&errors);
        let dir_owned = dir.to_path_buf();
        std::thread::Builder::new()
            .name("niq-flywheel-log".to_owned())
            .spawn(move || writer_loop(&dir_owned, &rx, &w_c, &e_c, &d_c))
            .map_err(|e| format!("启动飞轮日志线程失败: {e}"))?;
        Ok(Self {
            tx,
            dropped,
            written,
            errors,
        })
    }

    /// 非阻塞提交一条记录。
    pub fn submit(&self, meta: PendingLog, answer: DecisionAnswer, hidden: Vec<f32>) {
        if hidden.len() != 2048 {
            self.errors.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let item = LogItem {
            meta,
            answer,
            hidden,
        };
        if self.tx.try_send(item).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 读取写入统计。
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.written.load(Ordering::Relaxed),
            self.dropped.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
        )
    }
}

fn ensure_dir(p: &Path) -> Result<(), String> {
    let mut last_err = None;
    for attempt in 0..4 {
        match fs::create_dir_all(p) {
            Ok(()) if p.is_dir() => return Ok(()),
            Ok(()) => last_err = Some("目录未生效".to_owned()),
            Err(e) => last_err = Some(e.to_string()),
        }
        if attempt < 3 {
            std::thread::sleep(Duration::from_millis(80));
        }
    }
    Err(format!(
        "创建目录 {} 失败: {}",
        p.display(),
        last_err.unwrap_or_default()
    ))
}

fn writer_loop(
    dir: &Path,
    rx: &Receiver<LogItem>,
    written: &Arc<AtomicU64>,
    errors: &Arc<AtomicU64>,
    dropped: &Arc<AtomicU64>,
) {
    let mut seq = next_segment_seq(dir);
    let mut buf: Vec<LogItem> = Vec::with_capacity(SEG_SIZE);
    loop {
        match rx.recv_timeout(Duration::from_secs(FLUSH_IDLE_SECS)) {
            Ok(item) => {
                buf.push(item);
                if buf.len() >= SEG_SIZE {
                    flush_one(dir, &mut buf, &mut seq, written, errors);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if !buf.is_empty() {
                    flush_one(dir, &mut buf, &mut seq, written, errors);
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                if !buf.is_empty() {
                    flush_one(dir, &mut buf, &mut seq, written, errors);
                }
                break;
            }
        }
    }
    let total_err = errors.load(Ordering::Relaxed) + dropped.load(Ordering::Relaxed);
    if total_err > 0 {
        tracing::warn!(total_err, "飞轮日志线程退出时存在失败计数");
    }
}

fn next_segment_seq(dir: &Path) -> u64 {
    let mut max_idx: Option<u64> = None;
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.filter_map(Result::ok) {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix("seg_")
                && let Some(num) = rest.strip_suffix(".jsonl")
                && let Ok(v) = num.parse::<u64>()
            {
                max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
            }
        }
    }
    max_idx.map_or(0, |v| v + 1)
}

fn flush_one(
    dir: &Path,
    buf: &mut Vec<LogItem>,
    seq: &mut u64,
    written: &Arc<AtomicU64>,
    errors: &Arc<AtomicU64>,
) {
    let items = std::mem::take(buf);
    let n = items.len();
    match write_segment(dir, *seq, &items) {
        Ok(()) => {
            written.fetch_add(n as u64, Ordering::Relaxed);
            *seq += 1;
        }
        Err(e) => {
            errors.fetch_add(n as u64, Ordering::Relaxed);
            tracing::error!(error = %e, count = n, "飞轮分段写盘失败");
        }
    }
}

fn write_segment(dir: &Path, seq: u64, items: &[LogItem]) -> Result<(), String> {
    let stem = format!("seg_{seq:06}");
    let bin_tmp = dir.join(format!("{stem}.bin.tmp"));
    let bin_fin = dir.join(format!("{stem}.bin"));
    let jl_tmp = dir.join(format!("{stem}.jsonl.tmp"));
    let jl_fin = dir.join(format!("{stem}.jsonl"));

    let mut bin_bytes = Vec::with_capacity(items.len() * 8192);
    let mut lines = String::new();
    for (row, item) in items.iter().enumerate() {
        for v in &item.hidden {
            bin_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let h_finite = item.hidden.iter().all(|v| v.is_finite());
        let (mut img_rel, state_hash_part) = save_images(dir, &item.meta.images_raw)?;
        let state_id = state_group_id(&item.meta.state_text, &state_hash_part);
        let (pred_gold, pred_probs, conf, top_p) = answer_summary(&item.answer);
        let sample_id = unique_sample_id(seq, row);
        let val = json!({
            "sample_id": sample_id,
            "state_id": state_id,
            "split": "",
            "modality": if img_rel.is_empty() { "text" } else { "image" },
            "q_type": item.meta.q_type,
            "source": "Flywheel",
            "lang": "",
            "state": item.meta.state_text,
            "images": std::mem::take(&mut img_rel),
            "instructions": item.meta.instructions_text,
            "criteria": item.meta.criteria_json,
            "gold": pred_gold,
            "pred_gold": pred_gold,
            "pred_probs": pred_probs,
            "confidence": conf,
            "top_prob": top_p,
            "teacher_probs": null,
            "meta": "{}",
            "head": item.meta.head,
            "model_fingerprint": item.meta.model_fingerprint,
            "ts": now_secs(),
            "h_finite": h_finite,
            "h_row": row,
        });
        lines.push_str(&val.to_string());
        lines.push('\n');
    }

    fs::write(&bin_tmp, &bin_bytes).map_err(|e| format!("写 bin 失败: {e}"))?;
    fs::write(&jl_tmp, lines.as_bytes()).map_err(|e| format!("写 jsonl 失败: {e}"))?;
    fs::rename(&bin_tmp, &bin_fin).map_err(|e| format!("改名 bin 失败: {e}"))?;
    fs::rename(&jl_tmp, &jl_fin).map_err(|e| format!("改名 jsonl 失败: {e}"))?;
    Ok(())
}

fn save_images(dir: &Path, raw_list: &[Vec<u8>]) -> Result<(Vec<String>, Vec<String>), String> {
    let mut rels = Vec::with_capacity(raw_list.len());
    let mut hashes = Vec::with_capacity(raw_list.len());
    for raw in raw_list {
        let ext = if raw.starts_with(b"\x89PNG") {
            "png"
        } else {
            "jpg"
        };
        let hex = hex_of(raw);
        let fname = format!("img_{hex}.{ext}");
        let rel = format!("images/{fname}");
        let target = dir.join(&rel);
        if !target.is_file() {
            let tmp = dir.join(format!("images/{fname}.tmp"));
            fs::write(&tmp, raw).map_err(|e| format!("写图像失败: {e}"))?;
            fs::rename(&tmp, &target).map_err(|e| format!("改名图像失败: {e}"))?;
        }
        rels.push(rel);
        hashes.push(hex);
    }
    Ok((rels, hashes))
}

fn state_group_id(state_text: &str, img_hashes: &[String]) -> String {
    let mut h = Sha256::new();
    h.update(state_text.as_bytes());
    for ih in img_hashes {
        h.update(b"\0");
        h.update(ih.as_bytes());
    }
    let d = h.finalize();
    let s = to_hex(&d);
    format!("fw_{}", &s[..16])
}

fn answer_summary(ans: &DecisionAnswer) -> (String, Vec<f64>, f64, f64) {
    match ans {
        DecisionAnswer::Noul { noul } => {
            let p = *noul;
            let pg = if p >= 0.5 { "true" } else { "false" };
            (
                pg.to_owned(),
                vec![1.0 - p, p],
                (2.0 * p - 1.0).abs(),
                p.max(1.0 - p),
            )
        }
        DecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } => {
            let probs: Vec<f64> = probabilities.0.iter().map(|(_, p)| *p).collect();
            let maxp = probs.iter().copied().fold(0.0, f64::max);
            (choice.clone(), probs, *confidence, maxp)
        }
        DecisionAnswer::Score {
            confidence,
            probabilities,
            ..
        } => {
            let probs: Vec<f64> = probabilities.0.iter().map(|(_, p)| *p).collect();
            let mut best_idx = 0usize;
            let mut best_p = f64::NEG_INFINITY;
            for (i, &pv) in probs.iter().enumerate() {
                if pv > best_p {
                    best_p = pv;
                    best_idx = i;
                }
            }
            (best_idx.to_string(), probs, *confidence, best_p)
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn unique_sample_id(seq: u64, row: usize) -> String {
    static BOOT_NANOS: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    let boot = BOOT_NANOS.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    });
    format!("log_{:x}_{seq:06}_{row:03}", *boot)
}

fn to_hex(b: &[u8]) -> String {
    b.iter()
        .map(|v| format!("{v:02x}"))
        .collect::<Vec<_>>()
        .join("")
}

fn hex_of(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    to_hex(&h.finalize())
}

/// 选项转JSON。
#[must_use]
pub fn criteria_to_dataset_json(qtype: &str, c: &JVal, default_noul: (JVal, JVal)) -> String {
    match qtype {
        "noul" => {
            let (t, f) = if let Some(v) = c.get("true") {
                (v.clone(), c.get("false").cloned().unwrap_or(default_noul.1))
            } else {
                default_noul
            };
            python_json_dumps(&JVal::Obj(vec![
                ("true".to_owned(), t),
                ("false".to_owned(), f),
            ]))
        }
        _ => python_json_dumps(c),
    }
}
