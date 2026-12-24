//! 线性决策头实现。

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;

use crate::error::EngineError;
use crate::st::StStore;

use super::json::{JVal, MapEntries};
use super::types::QuestionType;

const HEAD_FORMAT_VERSION: u32 = 1;

/// 分题型温度。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Temperatures {
    /// 是非温度
    pub noul: f32,
    /// 选择温度
    pub choice: f32,
    /// 评分温度
    pub score: f32,
}

impl Temperatures {
    /// 取题型温度。
    #[must_use]
    pub const fn for_type(&self, q_type: QuestionType) -> f32 {
        match q_type {
            QuestionType::Noul => self.noul,
            QuestionType::Choice => self.choice,
            QuestionType::Score => self.score,
        }
    }

    fn validate(&self) -> Result<(), EngineError> {
        for (name, t) in [
            ("noul", self.noul),
            ("choice", self.choice),
            ("score", self.score),
        ] {
            if !t.is_finite() || t <= 0.0 {
                return Err(EngineError::new(format!("决策头温度 {name}={t} 非法")));
            }
        }
        Ok(())
    }
}

/// 决策头配置文件。
#[derive(Debug, Clone, Deserialize)]
pub struct HeadConfig {
    /// 格式版本
    pub format_version: u32,
    /// 槽位数量
    pub num_slots: usize,
    /// 输入维度
    pub hidden_size: usize,
    /// 题型温度
    pub temperatures: Temperatures,
    /// 模型指纹
    #[serde(default)]
    pub model_fingerprint: String,
    /// 基座来源
    #[serde(default)]
    pub base_model: String,
}

/// CPU 线性决策头。
#[derive(Clone)]
pub struct DecisionHead {
    name: String,
    config: HeadConfig,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl fmt::Debug for DecisionHead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecisionHead")
            .field("name", &self.name)
            .field("num_slots", &self.config.num_slots)
            .field("hidden_size", &self.config.hidden_size)
            .finish_non_exhaustive()
    }
}

/// 计算模型指纹。
///
/// # Errors
/// 读取失败时报错。
pub fn compute_model_fingerprint(dir: &Path) -> Result<String, EngineError> {
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let bytes = std::fs::read(dir.join(name))?;
        h.update(name.as_bytes());
        h.update([0u8]);
        h.update(&bytes);
    }
    let digest = h.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    Ok(s)
}

impl DecisionHead {
    /// 从单个头目录加载。
    ///
    /// # Errors
    /// 校验失败时报错。
    pub fn load(dir: &Path, expected_hidden: usize, model_fp: &str) -> Result<Self, EngineError> {
        let cfg_bytes = std::fs::read(dir.join("config.json"))?;
        let config: HeadConfig = serde_json::from_slice(&cfg_bytes)?;
        if config.format_version != HEAD_FORMAT_VERSION {
            return Err(EngineError::new(format!(
                "决策头 {} 格式版本 {} 不支持",
                dir.display(),
                config.format_version
            )));
        }
        if config.hidden_size != expected_hidden {
            return Err(EngineError::new(format!(
                "决策头输入维度 {} 与模型 hidden {} 不一致",
                config.hidden_size, expected_hidden
            )));
        }
        if config.num_slots == 0 {
            return Err(EngineError::new("决策头 num_slots 不能为 0"));
        }
        config.temperatures.validate()?;
        if !config.model_fingerprint.is_empty() && config.model_fingerprint != model_fp {
            return Err(EngineError::new(format!(
                "决策头 {} 绑定模型指纹与当前模型不匹配",
                dir.display()
            )));
        }

        let head_file = dir.join("head.safetensors");
        if !head_file.is_file() {
            return Err(EngineError::new(format!(
                "缺少头权重 {}",
                head_file.display()
            )));
        }
        let store = StStore::open(dir)?;
        let wt = store.tensor("weight")?;
        if wt.shape != vec![config.num_slots, config.hidden_size] {
            return Err(EngineError::new(format!(
                "决策头 weight 形状 {:?} 应为 [{}, {}]",
                wt.shape, config.num_slots, config.hidden_size
            )));
        }
        let bt = store.tensor("bias")?;
        if bt.shape != vec![config.num_slots] {
            return Err(EngineError::new(format!(
                "决策头 bias 形状 {:?} 应为 [{}]",
                bt.shape, config.num_slots
            )));
        }
        let weight = store.bf16_f32("weight")?;
        let bias = store.bf16_f32("bias")?;
        if weight.len() != config.num_slots * config.hidden_size || bias.len() != config.num_slots {
            return Err(EngineError::new("决策头权重元素数不符"));
        }
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| EngineError::new("决策头目录名非法"))?
            .to_owned();
        Ok(Self {
            name,
            config,
            weight,
            bias,
        })
    }

    /// 批量加载子头。
    ///
    /// # Errors
    /// 目录非法时报错。
    pub fn load_all(
        root: &Path,
        expected_hidden: usize,
        model_fp: &str,
    ) -> Result<Vec<Self>, EngineError> {
        if !root.is_dir() {
            return Err(EngineError::new(format!(
                "决策头目录不存在: {}",
                root.display()
            )));
        }
        let mut subdirs = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let p = entry?.path();
            if p.is_dir() {
                subdirs.push(p);
            }
        }
        subdirs.sort();
        if subdirs.is_empty() {
            return Err(EngineError::new(format!(
                "决策头目录下无子头: {}",
                root.display()
            )));
        }
        let mut heads = Vec::with_capacity(subdirs.len());
        for d in subdirs {
            heads.push(Self::load(&d, expected_hidden, model_fp)?);
        }
        heads.sort_by(|a, b| a.name.cmp(&b.name));
        for w in heads.windows(2) {
            if w[0].name == w[1].name {
                return Err(EngineError::new(format!("决策头重名: {}", w[0].name)));
            }
        }
        Ok(heads)
    }

    /// 头名称。
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 槽位总数。
    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.config.num_slots
    }

    /// 题型温度。
    #[must_use]
    pub const fn temperature(&self, q_type: QuestionType) -> f32 {
        self.config.temperatures.for_type(q_type)
    }

    /// 计算原始分数。
    ///
    /// # Errors
    /// 维度越界时报错。
    pub fn logits(&self, h: &[f32], active_slots: &[usize]) -> Result<Vec<f32>, EngineError> {
        if h.len() != self.config.hidden_size {
            return Err(EngineError::new("决策头输入 hidden 长度不符"));
        }
        if active_slots.is_empty() {
            return Err(EngineError::new("激活槽位不能为空"));
        }
        let mut out = Vec::with_capacity(active_slots.len());
        for &slot in active_slots {
            if slot >= self.config.num_slots {
                return Err(EngineError::new(format!(
                    "槽位 {slot} 超出决策头槽位数 {}",
                    self.config.num_slots
                )));
            }
            let base = slot * self.config.hidden_size;
            let mut acc = self.bias[slot];
            for (w, &x) in self.weight[base..base + self.config.hidden_size]
                .iter()
                .zip(h.iter())
            {
                acc += w * x;
            }
            out.push(acc);
        }
        Ok(out)
    }
}

/// 温度 softmax。
///
/// # Errors
/// 输入非法时报错。
pub fn softmax_with_temp(logits: &[f32], temperature: f32) -> Result<Vec<f64>, EngineError> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(EngineError::new("softmax 温度非法"));
    }
    if logits.is_empty() || logits.iter().any(|l| !l.is_finite()) {
        return Err(EngineError::new("logits 为空或含非有限值"));
    }
    let t = f64::from(temperature);
    let scaled: Vec<f64> = logits.iter().map(|&l| f64::from(l) / t).collect();
    let max_z = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|z| (z - max_z).exp()).collect();
    let sum: f64 = exps.iter().sum();
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

fn argmax_first(probs: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > probs[best] {
            best = i;
        }
    }
    best
}

/// 决策答案负载。
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    /// 是非答案
    Noul {
        /// 肯定概率
        noul: f64,
    },
    /// 选择答案
    Choice {
        /// 选中项键
        choice: String,
        /// 置信度
        confidence: f64,
        /// 选项概率分布
        probabilities: MapEntries<f64>,
    },
    /// 评分答案
    Score {
        /// 期望等级位置
        score: f64,
        /// 置信度
        confidence: f64,
        /// 等级说明表
        legend: MapEntries<JVal>,
        /// 等级概率分布
        probabilities: MapEntries<f64>,
    },
}

/// 组装决策答案。
///
/// # Errors
/// 计算失败时报错。
pub fn build_answer(
    q_type: QuestionType,
    logits: &[f32],
    temperature: f32,
    choice_keys: &[String],
    levels: &[JVal],
) -> Result<DecisionAnswer, EngineError> {
    let probs = softmax_with_temp(logits, temperature)?;
    match q_type {
        QuestionType::Noul => {
            if logits.len() != 2 {
                return Err(EngineError::new("noul logits 长度必须为 2"));
            }
            Ok(DecisionAnswer::Noul { noul: probs[1] })
        }
        QuestionType::Choice => {
            let n = choice_keys.len();
            if n < 2 || logits.len() != n {
                return Err(EngineError::new("choice 选项数与 logits 长度不符"));
            }
            let best = argmax_first(&probs);
            let pmax = probs[best];
            let nf = n as f64;
            let conf = ((pmax - 1.0 / nf) / (1.0 - 1.0 / nf)).clamp(0.0, 1.0);
            let entries = choice_keys.iter().cloned().zip(probs).collect();
            Ok(DecisionAnswer::Choice {
                choice: choice_keys[best].clone(),
                confidence: conf,
                probabilities: MapEntries(entries),
            })
        }
        QuestionType::Score => {
            let n = levels.len();
            if n < 2 || logits.len() != n {
                return Err(EngineError::new("score 等级数与 logits 长度不符"));
            }
            let nf = n as f64;
            let mid = (nf - 1.0) / 2.0;
            let mut score = 0.0f64;
            let mut mad_unif = 0.0f64;
            for (i, &p) in probs.iter().enumerate() {
                let idx = i as f64;
                score += idx * p;
                mad_unif += (idx - mid).abs() / nf;
            }
            let best = argmax_first(&probs);
            let bf = best as f64;
            let mut dev = 0.0f64;
            for (i, &p) in probs.iter().enumerate() {
                dev += p * (i as f64 - bf).abs();
            }
            let conf = if mad_unif > 0.0 {
                (1.0 - dev / mad_unif).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let probs_out = probs
                .into_iter()
                .enumerate()
                .map(|(i, p)| (i.to_string(), p))
                .collect();
            let legend_out = levels
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, v)| (i.to_string(), v))
                .collect();
            Ok(DecisionAnswer::Score {
                score,
                confidence: conf,
                legend: MapEntries(legend_out),
                probabilities: MapEntries(probs_out),
            })
        }
    }
}
