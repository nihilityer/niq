//! 模型超参数配置。

use crate::error::EngineError;
use nihility_iq_gguf::format::{ModelGguf, Value};

/// Qwen4 文本模型超参数。
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// 词表大小
    pub vocab_size: usize,
    /// 主干层数
    pub n_layer: usize,
    /// 隐藏维度
    pub hidden: usize,
    /// 注意力头数
    pub n_head: usize,
    /// 缓存头数
    pub n_kv_head: usize,
    /// 注意力头维度
    pub head_dim: usize,
    /// 旋转维度
    pub rope_dim: usize,
    /// 旋转分段
    pub rope_sections: Vec<u32>,
    /// 旋转频率底数
    pub rope_theta: f32,
    /// 归一化精度
    pub rms_eps: f32,
    /// 专家总数
    pub n_expert: usize,
    /// 激活专家数
    pub n_expert_used: usize,
    /// 单专家中间维
    pub moe_inter: usize,
    /// 共享专家中间维
    pub shared_inter: usize,
    /// 线性注意力标志
    pub recurrent_layers: Vec<bool>,
    /// GDN 卷积核长
    pub ssm_conv_kernel: usize,
    /// GDN 状态维度
    pub ssm_state_size: usize,
    /// GDN K 头数
    pub ssm_k_heads: usize,
    /// GDN V 头数
    pub ssm_v_heads: usize,
    /// 超连接流数
    pub hc_count: usize,
    /// 超连接低秩维
    pub hc_low_rank: usize,
    /// 索引器头数
    pub indexer_n_head: usize,
    /// 索引器键维度
    pub indexer_head_dim: usize,
    /// 索引器预算
    pub indexer_top_k: u32,
    /// 块压缩比
    pub compress_ratios: Vec<u32>,
    /// PLE 层号
    pub ple_layer: Option<usize>,
    /// PLE ngram 长度
    pub ple_ngram_size: usize,
    /// PLE 每组头数
    pub ple_heads_per_ngram: usize,
    /// PLE 卷积核长
    pub ple_conv_kernel: usize,
    /// PLE EOS 编号
    pub ple_eos_id: u32,
    /// PLE 行维度
    pub ple_head_dim: usize,
    /// PLE 乘数表
    pub ple_multipliers: Vec<u64>,
    /// PLE 偏移表
    pub ple_offsets: Vec<u64>,
    /// PLE 词表尺寸表
    pub ple_vocab_sizes: Vec<u64>,
}

fn need_u64(gguf: &ModelGguf, key: &str) -> Result<u64, EngineError> {
    gguf.meta_u64(key)
        .ok_or_else(|| EngineError::new(format!("缺少必需元数据 {key}")))
}

fn need_usize(gguf: &ModelGguf, key: &str) -> Result<usize, EngineError> {
    usize::try_from(need_u64(gguf, key)?)
        .map_err(|_| EngineError::new(format!("元数据 {key} 超出 usize")))
}

fn u32_vec(gguf: &ModelGguf, key: &str) -> Result<Vec<u32>, EngineError> {
    let arr = gguf
        .meta(key)
        .and_then(Value::as_array)
        .ok_or_else(|| EngineError::new(format!("缺少数组元数据 {key}")))?;
    arr.iter()
        .map(|v| {
            v.as_u32()
                .ok_or_else(|| EngineError::new(format!("{key} 含非整数项")))
        })
        .collect()
}

fn u64_vec(gguf: &ModelGguf, key: &str) -> Result<Vec<u64>, EngineError> {
    let arr = gguf
        .meta(key)
        .and_then(Value::as_array)
        .ok_or_else(|| EngineError::new(format!("缺少数组元数据 {key}")))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| EngineError::new(format!("{key} 含非整数项")))
        })
        .collect()
}

impl ModelConfig {
    /// 从 GGUF 元数据解析。
    ///
    /// # Errors
    /// 缺少架构元数据或数值非法时返回错误。
    #[allow(clippy::cast_possible_truncation, reason = "配置转单精度")]
    pub fn from_gguf(gguf: &ModelGguf) -> Result<Self, EngineError> {
        let arch = gguf
            .meta_str("general.architecture")
            .ok_or_else(|| EngineError::new("缺少 general.architecture"))?;
        if arch != "qwen4exp" {
            return Err(EngineError::new(format!("不支持模型架构 {arch}")));
        }
        let block_count = need_usize(gguf, "qwen4exp.block_count")?;
        let nextn = need_usize(gguf, "qwen4exp.nextn_predict_layers").unwrap_or(0);
        if block_count <= nextn {
            return Err(EngineError::new("block_count 不大于 nextn 层数"));
        }
        let n_layer = block_count - nextn;
        let hidden = need_usize(gguf, "qwen4exp.embedding_length")?;
        let n_head = need_usize(gguf, "qwen4exp.attention.head_count")?;
        let n_kv_head = need_usize(gguf, "qwen4exp.attention.head_count_kv")?;
        let head_dim = need_usize(gguf, "qwen4exp.attention.key_length")?;
        let rope_dim = need_usize(gguf, "qwen4exp.rope.dimension_count")?;
        let rope_sections = u32_vec(gguf, "qwen4exp.rope.dimension_sections")?;
        let rope_theta =
            gguf.meta_f64("qwen4exp.rope.freq_base")
                .ok_or_else(|| EngineError::new("缺少 rope.freq_base"))? as f32;
        let rms_eps = gguf
            .meta_f64("qwen4exp.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;

        let mut recurrent_layers = match gguf
            .meta("qwen4exp.attention.recurrent_layers")
            .and_then(Value::as_array)
        {
            Some(arr) => {
                let mut v = Vec::with_capacity(arr.len());
                for item in arr {
                    v.push(item.as_bool().unwrap_or(false));
                }
                v
            }
            None => {
                let interval = need_usize(gguf, "qwen4exp.full_attention_interval")?;
                (0..block_count).map(|i| (i + 1) % interval != 0).collect()
            }
        };
        recurrent_layers.truncate(n_layer);
        if recurrent_layers.len() != n_layer {
            return Err(EngineError::new("recurrent_layers 长度与层数不符"));
        }

        let ssm_conv_kernel = need_usize(gguf, "qwen4exp.ssm.conv_kernel")?;
        let ssm_state_size = need_usize(gguf, "qwen4exp.ssm.state_size")?;
        let ssm_k_heads = need_usize(gguf, "qwen4exp.ssm.group_count")?;
        let ssm_v_heads = need_usize(gguf, "qwen4exp.ssm.time_step_rank")?;
        let hc_count = need_usize(gguf, "qwen4exp.hyper_connection.count")?;
        let hc_low_rank = need_usize(gguf, "qwen4exp.hyper_connection.low_rank")?;
        let indexer_n_head = need_usize(gguf, "qwen4exp.attention.indexer.head_count")?;
        let indexer_head_dim = need_usize(gguf, "qwen4exp.attention.indexer.key_length")?;
        let indexer_top_k = u32::try_from(need_u64(gguf, "qwen4exp.attention.indexer.top_k")?)
            .map_err(|_| EngineError::new("indexer.top_k 超出 u32"))?;
        let compress_ratios = u32_vec(gguf, "qwen4exp.attention.compress_ratios")?;
        if compress_ratios.len() < n_layer {
            return Err(EngineError::new("compress_ratios 长度不足"));
        }

        let ple_layers = u32_vec(gguf, "qwen4exp.ple.layers").unwrap_or_default();
        let ple_layer = ple_layers
            .first()
            .map(|v| usize::try_from(*v))
            .transpose()
            .map_err(|_| EngineError::new("PLE 层号溢出"))?;
        let ple_multipliers = if ple_layer.is_some() {
            u64_vec(gguf, "qwen4exp.ple.layer_multipliers")?
        } else {
            Vec::new()
        };
        let ple_offsets = if ple_layer.is_some() {
            u64_vec(gguf, "qwen4exp.ple.head_offsets")?
        } else {
            Vec::new()
        };
        let ple_vocab_sizes = if ple_layer.is_some() {
            u64_vec(gguf, "qwen4exp.ple.head_vocab_sizes")?
        } else {
            Vec::new()
        };

        Ok(Self {
            vocab_size: need_usize(gguf, "qwen4exp.vocab_size").unwrap_or(248320),
            n_layer,
            hidden,
            n_head,
            n_kv_head,
            head_dim,
            rope_dim,
            rope_sections,
            rope_theta,
            rms_eps,
            n_expert: need_usize(gguf, "qwen4exp.expert_count")?,
            n_expert_used: need_usize(gguf, "qwen4exp.expert_used_count")?,
            moe_inter: need_usize(gguf, "qwen4exp.expert_feed_forward_length")?,
            shared_inter: need_usize(gguf, "qwen4exp.expert_shared_feed_forward_length")?,
            recurrent_layers,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_k_heads,
            ssm_v_heads,
            hc_count,
            hc_low_rank,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            compress_ratios,
            ple_layer,
            ple_ngram_size: gguf
                .meta_u64("qwen4exp.ple.ngram_size")
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0),
            ple_heads_per_ngram: gguf
                .meta_u64("qwen4exp.ple.heads_per_ngram")
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0),
            ple_conv_kernel: gguf
                .meta_u64("qwen4exp.ple.conv_kernel")
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0),
            ple_eos_id: gguf.meta_u32("qwen4exp.ple.eos_token_id").unwrap_or(248044),
            ple_head_dim: gguf
                .meta_u64("qwen4exp.embedding_length_per_layer_input")
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0),
            ple_multipliers,
            ple_offsets,
            ple_vocab_sizes,
        })
    }
}
