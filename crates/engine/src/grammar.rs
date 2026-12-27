//! JSON Schema 词级约束解码。

use std::path::Path;
use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::earley::SlicedBiasComputer;
use llguidance::toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie};
use llguidance::{ParserFactory, TokenParser};
use serde_json::Value;

use crate::error::EngineError;

/// 约束解码共享环境（编译词表与语法工厂）。
pub struct GrammarEnv {
    factory: ParserFactory,
}

impl std::fmt::Debug for GrammarEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarEnv").finish_non_exhaustive()
    }
}

impl GrammarEnv {
    /// 按模型目录词表与结束 token 构造共享环境。
    ///
    /// # Errors
    /// `tokenizer.json` 读取失败或词表无法解析时报错。
    pub fn new(
        model_dir: &Path,
        eos_ids: [u32; 3],
        vocab_size: usize,
    ) -> Result<Self, EngineError> {
        let raw = std::fs::read(model_dir.join("tokenizer.json"))?;
        let tj: Value = serde_json::from_slice(&raw)
            .map_err(|e| EngineError::with_source("解析 tokenizer.json 失败", e))?;
        let mut words = llguidance::token_bytes_from_tokenizer_json(&tj)
            .map_err(|e| EngineError::new(format!("词表字节解析失败: {e}")))?;
        words.resize(vocab_size, Vec::new());
        words.truncate(vocab_size);
        let vocab_u32 =
            u32::try_from(vocab_size).map_err(|_| EngineError::new("词表大小超出 u32"))?;
        let info = TokRxInfo::new(vocab_u32, eos_ids[0]);
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&eos_ids);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new(
            &tok_env,
            InferenceCapabilities::default(),
            &SlicedBiasComputer::general_slices(),
        )
        .map_err(|e| EngineError::new(format!("约束语法工厂初始化失败: {e}")))?;
        factory.quiet();
        Ok(Self { factory })
    }

    /// 按 JSON Schema 创建单任务约束解析器。
    ///
    /// # Errors
    /// Schema 无法编译为约束语法时报错。
    pub fn parser_for(&self, schema: &Value) -> Result<TokenParser, EngineError> {
        let mut parser = self
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(schema.clone()))
            .map_err(|e| EngineError::new(format!("JSON Schema 约束编译失败: {e}")))?;
        parser.start_without_prompt();
        Ok(parser)
    }
}
