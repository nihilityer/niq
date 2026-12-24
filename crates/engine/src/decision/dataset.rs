//! 数据集记录编码。

use serde::Deserialize;
use std::path::PathBuf;

use crate::error::EngineError;

use super::json::JVal;
use super::prompt::DecisionPrompt;
use super::types::QuestionType;

/// 数据集包单条记录。
#[derive(Debug, Clone, Deserialize)]
pub struct DatasetRecord {
    /// 样本唯一 ID
    pub sample_id: String,
    /// 状态分组 ID
    pub state_id: String,
    /// 所属切分
    pub split: String,
    /// 模态
    pub modality: String,
    /// 题型
    pub q_type: QuestionType,
    /// 数据来源
    pub source: String,
    /// 语言
    pub lang: String,
    /// 文本状态
    pub state: String,
    /// 相对图像路径
    #[serde(default)]
    pub images: Vec<String>,
    /// 问题正文
    pub instructions: String,
    /// 选项或等级定义
    pub criteria: JVal,
    /// 金标值
    pub gold: String,
    /// 教师软标签
    #[serde(default)]
    pub teacher_probs: Option<JVal>,
}

impl DatasetRecord {
    /// 解析选项定义。
    ///
    /// # Errors
    /// 解析失败时报错。
    pub fn parsed_criteria(&self) -> Result<JVal, EngineError> {
        match &self.criteria {
            JVal::Str(s) => JVal::from_json_str(s),
            other => Ok(other.clone()),
        }
    }

    /// 转为 prompt。
    ///
    /// # Errors
    /// 格式非法时报错。
    pub fn to_prompt(&self, num_slots: usize) -> Result<DecisionPrompt, EngineError> {
        let crit = self.parsed_criteria()?;
        match self.q_type {
            QuestionType::Noul => {
                if crit.get("true").is_none() || crit.get("false").is_none() {
                    return Err(EngineError::new("noul criteria 需包含 true 与 false"));
                }
                DecisionPrompt::new_noul(
                    self.state.clone(),
                    self.instructions.clone(),
                    crit.get("true").cloned(),
                    crit.get("false").cloned(),
                    num_slots,
                )
            }
            QuestionType::Choice => match crit {
                JVal::Obj(pairs) => DecisionPrompt::new_choice(
                    self.state.clone(),
                    self.instructions.clone(),
                    pairs,
                    num_slots,
                ),
                _ => Err(EngineError::new("choice criteria 必须是对象")),
            },
            QuestionType::Score => match crit {
                JVal::Arr(vals) => DecisionPrompt::new_score(
                    self.state.clone(),
                    self.instructions.clone(),
                    vals,
                    num_slots,
                ),
                _ => Err(EngineError::new("score criteria 必须是数组")),
            },
        }
    }

    /// 金标槽位下标。
    ///
    /// # Errors
    /// 金标非法时报错。
    pub fn gold_slot(&self) -> Result<usize, EngineError> {
        match self.q_type {
            QuestionType::Noul => {
                let low = self.gold.to_lowercase();
                Ok(if matches!(low.as_str(), "true" | "1" | "yes") {
                    1
                } else {
                    0
                })
            }
            QuestionType::Score => self
                .gold
                .parse::<usize>()
                .map_err(|_| EngineError::new("score gold 非整数索引")),
            QuestionType::Choice => {
                let crit = self.parsed_criteria()?;
                match crit {
                    JVal::Obj(pairs) => pairs
                        .iter()
                        .position(|(k, _)| k == &self.gold)
                        .ok_or_else(|| EngineError::new("choice gold 不在 criteria 键中")),
                    _ => Err(EngineError::new("choice criteria 必须是对象")),
                }
            }
        }
    }

    /// 目标概率向量。
    ///
    /// # Errors
    /// 标签非法时报错。
    pub fn target_probs(&self, num_slots: usize) -> Result<(Vec<f64>, Vec<usize>), EngineError> {
        let prompt = self.to_prompt(num_slots)?;
        let slots = prompt.active_slots();
        let mut probs = vec![0.0f64; num_slots];
        if let Some(tp_raw) = &self.teacher_probs {
            let tp = match tp_raw {
                JVal::Str(s) => JVal::from_json_str(s)?,
                other => other.clone(),
            };
            let raw: Vec<f64> = match self.q_type {
                QuestionType::Noul => {
                    let pt = tp
                        .get("true")
                        .or_else(|| tp.get("1"))
                        .and_then(JVal::as_f64)
                        .unwrap_or(0.5);
                    vec![1.0 - pt, pt]
                }
                QuestionType::Score => (0..slots.len())
                    .map(|i| tp.get(&i.to_string()).and_then(JVal::as_f64).unwrap_or(0.0))
                    .collect(),
                QuestionType::Choice => {
                    let crit = self.parsed_criteria()?;
                    let keys = match &crit {
                        JVal::Obj(pairs) => {
                            pairs.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>()
                        }
                        _ => Vec::new(),
                    };
                    keys.iter()
                        .map(|k| tp.get(k).and_then(JVal::as_f64).unwrap_or(0.0))
                        .collect()
                }
            };
            let sum: f64 = raw.iter().sum();
            if sum > 1e-9 {
                for (slot, val) in slots.iter().zip(raw.iter()) {
                    if let Some(p) = probs.get_mut(*slot) {
                        *p = val / sum;
                    }
                }
                return Ok((probs, slots));
            }
        }
        let gi = self.gold_slot()?;
        if gi >= num_slots {
            return Err(EngineError::new("gold 槽位超出 num_slots"));
        }
        probs[gi] = 1.0;
        Ok((probs, slots))
    }

    /// 解析图像完整路径。
    #[must_use]
    pub fn image_paths(&self, pack_root: &std::path::Path) -> Vec<PathBuf> {
        self.images.iter().map(|rel| pack_root.join(rel)).collect()
    }
}
