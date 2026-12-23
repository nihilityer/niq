//! 基于纯 Rust Level Zero 与内置 XMX/ESIMD 内核的 Qwen4-35B-A3B 模型前向。

use crate::config::ModelConfig;
use crate::error::EngineError;
use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList, ZeQueue};
use std::rc::Rc;

mod dgraph;
mod experts;
mod gdn;
mod hc;
mod hot_experts;
mod layer;
mod model;
mod moe;
mod moe_routed;
mod ple;
mod ple_fwd;
mod qsa;
mod scratch;
mod types;
mod vision_enc;
mod vision_pre;

use vision_enc::VisionEncoder;
mod weights;

pub use experts::ExpertStore;

use experts::DecodeExpertCache;
use ple::PleStore;
use scratch::{DScratch, PScratch};
use weights::{ModelWeights, Uploader};

/// 单步性能统计。
#[derive(Debug, Clone, Copy, Default)]
pub struct StepStats {
    /// GPU 等待毫秒
    pub gpu_wait_ms: f64,
    /// 计划与上传毫秒
    pub plan_ms: f64,
    /// CPU 专家耗时毫秒
    pub cpu_expert_ms: f64,
    /// 总步耗时毫秒
    pub step_ms: f64,
}

#[derive(Debug)]
pub struct QsaKv {
    pub k: DevBuf,
    pub v: DevBuf,
    pub ik: DevBuf,
    pub ck: DevBuf,
}

/// 会话状态快照。
pub struct SessionCheckpoint {
    backup_gdn_s: Vec<u8>,
    backup_gdn_cs: Vec<u8>,
    backup_gdn_heads: Vec<u8>,
    backup_ple_conv: Vec<u8>,
    history: Vec<u32>,
}

impl SessionCheckpoint {
    /// 快照对应的 token 历史。
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }
}

impl std::fmt::Debug for SessionCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCheckpoint")
            .field("history_len", &self.history.len())
            .finish_non_exhaustive()
    }
}

/// Qwen4 L0 前向模型。
pub struct MmPrefillData<'a> {
    pub features: &'a [u16],
    pub feat_row_at: &'a [i32],
    pub pos3: &'a [[i32; 3]],
    pub rope_delta: i32,
}

pub struct Qwen4Model {
    ctx: ZeContext,
    queue: Rc<ZeQueue>,
    imm: ZeList,
    kt: KernelTable,
    up: Uploader,
    weights: ModelWeights,
    estore: ExpertStore,
    ecache: DecodeExpertCache,
    dgraph: Option<dgraph::DecodeGraph>,
    ple: PleStore,
    cfg: ModelConfig,
    max_ctx: usize,
    kv_stride: usize,
    block_topk: usize,
    ps: PScratch,
    ds: DScratch,
    gdn_s: DevBuf,
    gdn_cs: DevBuf,
    gdn_heads: DevBuf,
    qsa_kv: Vec<QsaKv>,
    ple_conv: DevBuf,
    h_ctrl: HostBuf,
    d_ctrl: DevBuf,
    h_rids: HostBuf,
    h_rw: HostBuf,
    h_logits: HostBuf,
    h_embed: HostBuf,
    history: Vec<u32>,
    last_hit_rate: f64,
    last_stats: StepStats,
    prefill_wait_ms: f64,
    prefill_plan_ms: f64,
    vision_enc: Option<VisionEncoder>,
    rope_delta: i32,
    mrope_present: bool,
    mrope_dev: DevBuf,
    mrope_host: HostBuf,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("position", &self.history.len())
            .field("max_ctx", &self.max_ctx)
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// 当前已处理 token 数。
    #[must_use]
    pub const fn position(&self) -> usize {
        self.history.len()
    }

    /// 每层常驻专家缓存槽位数。
    #[must_use]
    pub const fn expert_slots_per_layer(&self) -> usize {
        self.ecache.slots_per_layer
    }

    /// 当前显存缓冲分配字节数。
    #[must_use]
    pub fn allocated_device_bytes(&self) -> usize {
        self.ctx.allocated_device_bytes()
    }

    /// 最近一次解码专家命中率。
    #[must_use]
    pub const fn last_hit_rate(&self) -> f64 {
        self.last_hit_rate
    }

    /// 最近一次单步统计。
    #[must_use]
    pub const fn last_stats(&self) -> StepStats {
        self.last_stats
    }

    /// 最近预填充分项耗时（GPU 等待毫秒、计划毫秒）。
    #[must_use]
    pub const fn prefill_breakdown_ms(&self) -> [f64; 2] {
        [self.prefill_wait_ms, self.prefill_plan_ms]
    }

    fn write_ctrl(&mut self, pos: usize) -> Result<usize, EngineError> {
        let p32 = i32::try_from(pos).map_err(|_| EngineError::new("位置超出 i32"))?;
        let gc = types::GraphControl {
            step: p32,
            seq_len: p32 + 1,
            abort_flag: 0,
            reserved0: self.rope_delta,
            alpha: 1.0,
            beta: 0.0,
            eps: 1e-5,
            reserved1: 0.0,
            slots: [0; 8],
        };
        self.h_ctrl.write_at_bytes(0, bytemuck::bytes_of(&gc))?;
        Ok(self.h_ctrl.addr())
    }

    fn clear_recurrent_states(&mut self) -> Result<(), EngineError> {
        let sb = self.gdn_s.size();
        let cb = self.gdn_cs.size();
        self.imm.zero(self.gdn_s.addr(), sb)?;
        self.imm.zero(self.gdn_cs.addr(), cb)?;
        self.imm
            .zero(self.gdn_heads.addr(), self.gdn_heads.size())?;
        self.imm.zero(self.ple_conv.addr(), self.ple_conv.size())?;
        self.imm.exec_sync()?;
        Ok(())
    }

    fn reset_internal(&mut self) -> Result<(), EngineError> {
        self.clear_recurrent_states()?;
        self.history.clear();
        self.rope_delta = 0;
        self.mrope_present = false;
        self.last_hit_rate = 0.0;
        self.last_stats = StepStats::default();
        Ok(())
    }
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        if self.queue.sync().is_err() {
            // 忽略析构期同步错误。
        }
    }
}
