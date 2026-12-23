//! 模型超参数配置（从标准 HF `config.json` 解析）。

use crate::error::EngineError;
use serde::Deserialize;
use std::path::Path;

/// Qwen4 文本模型超参数。
#[derive(Debug, Clone, Copy)]
pub struct ModelConfig {
    /// 词表大小
    pub vocab_size: usize,
    /// 主干层数
    pub n_layer: usize,
    /// 隐藏维度
    pub hidden: usize,
    /// 旋转频率底数
    pub rope_theta: f32,
    /// 归一化精度
    pub rms_eps: f32,
    /// 专家总数
    pub n_expert: usize,
    /// 激活专家数
    pub n_expert_used: usize,
    /// 索引器预算（token 数）
    pub indexer_top_k: u32,
    /// PLE 层号（0 起始）
    pub ple_layer: Option<usize>,
    /// 视觉塔配置（无视觉时为空）
    pub vision: Option<VisionConfig>,
    /// 图像占位 token 编号
    pub image_token_id: u32,
}

/// 视觉塔超参数。
#[derive(Debug, Clone, Copy)]
pub struct VisionConfig {
    /// 视觉隐藏维度
    pub hidden_size: usize,
    /// 视觉层数
    pub depth: usize,
    /// 注意力头数
    pub num_heads: usize,
    /// 中间层维度
    pub intermediate_size: usize,
    /// 补丁边长
    pub patch_size: usize,
    /// 时间补丁长度
    pub temporal_patch_size: usize,
    /// 空间合并比例
    pub spatial_merge_size: usize,
    /// 输出文本维度
    pub out_hidden_size: usize,
    /// 位置嵌入总数
    pub num_position_embeddings: usize,
}

#[derive(Debug, Deserialize)]
struct HfVisionConfig {
    hidden_size: usize,
    depth: usize,
    num_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
}

impl From<HfVisionConfig> for VisionConfig {
    fn from(v: HfVisionConfig) -> Self {
        Self {
            hidden_size: v.hidden_size,
            depth: v.depth,
            num_heads: v.num_heads,
            intermediate_size: v.intermediate_size,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            spatial_merge_size: v.spatial_merge_size,
            out_hidden_size: v.out_hidden_size,
            num_position_embeddings: v.num_position_embeddings,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RopeParams {
    #[serde(default)]
    rope_theta: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct HfTextConfig {
    #[serde(default)]
    model_type: Option<String>,
    num_hidden_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    rope_parameters: Option<RopeParams>,
    #[serde(default)]
    indexer_budget: Option<u32>,
    #[serde(default)]
    ple_layer_ids: Option<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct HfConfigEnvelope {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    text_config: Option<HfTextConfig>,
    #[serde(default)]
    vision_config: Option<HfVisionConfig>,
    #[serde(default)]
    image_token_id: Option<u32>,
}

fn parse_f32(v: f64) -> Result<f32, EngineError> {
    if !v.is_finite() {
        return Err(EngineError::new("配置浮点数非有限值"));
    }
    #[allow(clippy::cast_possible_truncation, reason = "配置转单精度")]
    Ok(v as f32)
}

impl ModelConfig {
    /// 从模型目录的标准 `config.json` 解析。
    ///
    /// # Errors
    /// 文件读取失败、JSON 非法或架构不受支持时返回错误。
    pub fn from_dir(dir: &Path) -> Result<Self, EngineError> {
        let bytes = std::fs::read(dir.join("config.json"))?;
        let env: HfConfigEnvelope = serde_json::from_slice(&bytes)?;
        let tc: HfTextConfig = match env.text_config {
            Some(t) => t,
            None => serde_json::from_slice(&bytes)?,
        };
        let mt = tc.model_type.as_deref().or(env.model_type.as_deref());
        if let Some(m) = mt
            && !m.starts_with("qwen4")
        {
            return Err(EngineError::new(format!("不支持模型架构 model_type={m}")));
        }
        let theta = tc
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(10_000_000.0);
        let ple_layer = match tc.ple_layer_ids.as_ref().and_then(|ids| ids.first()) {
            Some(&id) => Some(
                usize::try_from(id.saturating_sub(1))
                    .map_err(|_| EngineError::new("PLE 层号溢出"))?,
            ),
            None => None,
        };
        Ok(Self {
            vocab_size: tc.vocab_size,
            n_layer: tc.num_hidden_layers,
            hidden: tc.hidden_size,
            rope_theta: parse_f32(theta)?,
            rms_eps: parse_f32(tc.rms_norm_eps)?,
            n_expert: tc.num_experts,
            n_expert_used: tc.num_experts_per_tok,
            indexer_top_k: tc.indexer_budget.unwrap_or(2048),
            ple_layer,
            vision: env.vision_config.map(VisionConfig::from),
            image_token_id: env.image_token_id.unwrap_or(248056),
        })
    }
}
