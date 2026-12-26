//! 启动参数定义。

use super::SampleParams;
use std::path::PathBuf;

/// 服务启动参数。
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// 监听地址
    pub host: String,
    /// 监听端口
    pub port: u16,
    /// 模型路径
    pub model_path: PathBuf,
    /// 最大上下文长度
    pub max_ctx: usize,
    /// 专家缓存 GB
    pub expert_cache_gb: f64,
    /// 模型对外标识
    pub model_id: String,
    /// 可选 API Key
    pub api_key: Option<String>,
    /// 默认采样参数
    pub sample: SampleParams,
    /// 最大并发批大小
    pub max_batch: usize,
    /// 分块 token 数
    pub prefill_chunk: usize,
    /// KV 分页池预算
    pub kv_pool_gb: f64,
    /// KV 快照目录
    pub kv_cache_dir: Option<PathBuf>,
    /// KV 快照预算
    pub kv_cache_gb: f64,
    /// 决策头目录（可选）
    pub decision_head_dir: Option<PathBuf>,
    /// 飞轮记录目录
    pub decision_log_dir: Option<PathBuf>,
}
