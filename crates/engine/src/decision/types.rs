//! 决策任务公共类型。

use serde::{Deserialize, Serialize};

use super::head::DecisionAnswer;
use super::json::JVal;

/// 决策题型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    /// 是非概率
    Noul,
    /// 封闭选择
    Choice,
    /// 有序评分
    Score,
}

impl QuestionType {
    /// 题型字符串。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

/// 决策任务参数。
#[derive(Debug, Clone)]
pub struct DecisionJobSpec {
    /// 决策头索引
    pub head_idx: usize,
    /// 题型
    pub q_type: QuestionType,
    /// 激活槽位
    pub active_slots: Vec<usize>,
    /// choice 选项键
    pub choice_keys: Vec<String>,
    /// score 等级说明
    pub levels: Vec<JVal>,
    /// 仅导出 hidden
    pub export_hidden: bool,
    /// state 前缀长
    pub state_prefix_len: Option<usize>,
}

impl DecisionJobSpec {
    /// 构造导出参数。
    #[must_use]
    pub fn hidden_export() -> Self {
        Self {
            head_idx: 0,
            q_type: QuestionType::Noul,
            active_slots: vec![0, 1],
            choice_keys: Vec::new(),
            levels: Vec::new(),
            export_hidden: true,
            state_prefix_len: None,
        }
    }
}

/// 任务种类。
#[derive(Debug, Clone)]
pub enum JobKind {
    /// 文本生成
    Generate,
    /// 决策前向
    Decision(DecisionJobSpec),
}

impl JobKind {
    /// 是否为生成任务。
    #[must_use]
    pub const fn is_generate(&self) -> bool {
        matches!(self, Self::Generate)
    }
}

/// 决策输出负载。
#[derive(Debug, Clone)]
pub struct DecisionOutput {
    /// 格式化答案
    pub answer: Option<DecisionAnswer>,
    /// 原始末尾 hidden
    pub hidden: Option<Vec<f32>>,
}
