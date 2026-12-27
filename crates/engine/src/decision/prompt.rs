//! 决策提示词模板。

use crate::error::EngineError;

use super::json::{JVal, python_json_dumps};
use super::types::QuestionType;

/// 单图占位文本。
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// 决策提示后缀。
pub const DECISION_SUFFIX: &str = "\n[decision]:";
/// 默认槽位数上限。
pub const DEFAULT_NUM_SLOTS: usize = 64;

/// 已解析的决策问题。
#[derive(Debug, Clone)]
pub struct DecisionPrompt {
    q_type: QuestionType,
    state_text: String,
    instructions: String,
    options: Vec<(String, JVal)>,
    levels: Vec<JVal>,
    active: Vec<usize>,
}

/// 构造统一状态前缀文本。
#[must_use]
pub fn build_state_prefix_text(state_text: &str, image_count: usize) -> String {
    let vis_part = IMAGE_PLACEHOLDER.repeat(image_count);
    let sep = if !vis_part.is_empty() && !state_text.is_empty() {
        "\n"
    } else {
        ""
    };
    let combined = format!("{vis_part}{sep}{state_text}");
    let state_body = combined.trim();
    format!("[state]\n{state_body}\n[/state]")
}

fn pos_label_choice(idx: usize) -> String {
    const LETTERS: [char; 26] = [
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
        'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    ];
    if let Some(&c) = LETTERS.get(idx) {
        return c.to_string();
    }
    format!("X{idx}")
}

fn desc_text(v: &JVal) -> String {
    match v.as_str() {
        Some(s) => s.to_owned(),
        None => python_json_dumps(v),
    }
}

impl DecisionPrompt {
    /// 构造是非题。
    ///
    /// # Errors
    /// 槽位不足时报错。
    pub fn new_noul(
        state_text: String,
        instructions: String,
        true_desc: Option<JVal>,
        false_desc: Option<JVal>,
        num_slots: usize,
    ) -> Result<Self, EngineError> {
        if num_slots < 2 {
            return Err(EngineError::new("决策头槽位数不足 2"));
        }
        let t = true_desc.unwrap_or_else(|| JVal::Str("Yes".to_owned()));
        let f = false_desc.unwrap_or_else(|| JVal::Str("No".to_owned()));
        Ok(Self {
            q_type: QuestionType::Noul,
            state_text,
            instructions,
            options: vec![("true".to_owned(), t), ("false".to_owned(), f)],
            levels: Vec::new(),
            active: vec![0, 1],
        })
    }

    /// 构造选择题。
    ///
    /// # Errors
    /// 选项超限时报错。
    pub fn new_choice(
        state_text: String,
        instructions: String,
        options: Vec<(String, JVal)>,
        num_slots: usize,
    ) -> Result<Self, EngineError> {
        let k = options.len();
        if !(2..=num_slots).contains(&k) {
            return Err(EngineError::new(format!(
                "choice 选项数 {k} 超出范围 2..={num_slots}"
            )));
        }
        let active = (0..k).collect();
        Ok(Self {
            q_type: QuestionType::Choice,
            state_text,
            instructions,
            options,
            levels: Vec::new(),
            active,
        })
    }

    /// 构造评分题。
    ///
    /// # Errors
    /// 等级超限时报错。
    pub fn new_score(
        state_text: String,
        instructions: String,
        levels: Vec<JVal>,
        num_slots: usize,
    ) -> Result<Self, EngineError> {
        let n = levels.len();
        if !(2..=10).contains(&n) || n > num_slots {
            return Err(EngineError::new(format!(
                "score 等级数 {n} 超出范围 2..={}",
                10.min(num_slots)
            )));
        }
        let active = (0..n).collect();
        Ok(Self {
            q_type: QuestionType::Score,
            state_text,
            instructions,
            options: Vec::new(),
            levels,
            active,
        })
    }

    /// 题型。
    #[must_use]
    pub const fn q_type(&self) -> QuestionType {
        self.q_type
    }

    /// 激活槽位列表。
    #[must_use]
    pub fn active_slots(&self) -> Vec<usize> {
        self.active.clone()
    }

    /// 选项键顺序。
    #[must_use]
    pub fn choice_keys(&self) -> Vec<String> {
        self.options.iter().map(|(k, _)| k.clone()).collect()
    }

    /// 等级说明列表。
    #[must_use]
    pub fn score_levels(&self) -> &[JVal] {
        &self.levels
    }

    /// 生成模板文本。
    #[must_use]
    pub fn prompt_text(&self, image_count: usize) -> String {
        format!(
            "{}{}",
            self.state_prefix_text(image_count),
            self.suffix_text()
        )
    }

    /// 前缀提示文本。
    #[must_use]
    pub fn state_prefix_text(&self, image_count: usize) -> String {
        build_state_prefix_text(&self.state_text, image_count)
    }

    fn suffix_text(&self) -> String {
        let mut lines = vec!["[question]".to_owned(), self.instructions.clone()];
        if self.q_type == QuestionType::Score {
            lines.push("Levels:".to_owned());
            for (i, desc) in self.levels.iter().enumerate() {
                lines.push(format!("{i}. {}", desc_text(desc)));
            }
        } else {
            lines.push("Options:".to_owned());
            for (k, (_, desc)) in self.options.iter().enumerate() {
                lines.push(format!("{}. {}", pos_label_choice(k), desc_text(desc)));
            }
        }
        lines.push("[/question]".to_owned());
        let mut out = String::from("\n");
        out.push_str(&lines.join("\n"));
        out.push_str(DECISION_SUFFIX);
        out
    }
}
