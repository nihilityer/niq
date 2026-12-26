//! 决策前向接口。

use super::{Engine, EngineError, OwnedMmData};
use crate::decision::DecisionHead;
use crate::vision::ImageInput;
use std::path::Path;
use std::sync::Arc;

impl Engine {
    /// 设置决策头列表。
    pub fn set_decision_heads(&mut self, heads: Vec<DecisionHead>) {
        self.decision_heads = heads.into_iter().map(Arc::new).collect();
    }

    /// 热重载决策头，返回 (名称, 索引, 槽位数)。
    ///
    /// # Errors
    /// 加载失败时报错。
    pub fn reload_decision_heads(
        &mut self,
        dir: &Path,
    ) -> Result<Vec<(String, usize, usize)>, EngineError> {
        let fresh = DecisionHead::load_all(dir, self.model_hidden, &self.model_fp)?;
        let infos: Vec<(String, usize, usize)> = fresh
            .iter()
            .enumerate()
            .map(|(i, h)| (h.name().to_owned(), i, h.num_slots()))
            .collect();
        self.set_decision_heads(fresh);
        Ok(infos)
    }

    /// 决策头名称列表。
    #[must_use]
    pub fn decision_head_names(&self) -> Vec<String> {
        self.decision_heads
            .iter()
            .map(|h| h.name().to_owned())
            .collect()
    }

    /// 编码原始多模态提示。
    ///
    /// # Errors
    /// 编码失败时报错。
    pub fn prepare_raw_mm(
        &mut self,
        text: &str,
        images: &[ImageInput],
    ) -> Result<(Vec<u32>, Option<OwnedMmData>), EngineError> {
        let base = self.encode_raw_base_ids(text)?;
        self.build_mm_from_base(base, images)
    }

    /// 编码原始分词。
    ///
    /// # Errors
    /// 分词失败时报错。
    pub fn encode_raw_prompt(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        self.encode_raw_base_ids(text)
    }
}
