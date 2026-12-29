//! 基于纯 Rust Level Zero 与内置 XMX/ESIMD 内核的 Qwen4-35B-A3B 模型前向。

use crate::config::ModelConfig;
use crate::error::EngineError;
use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList, ZeQueue};
use std::rc::Rc;

mod batch_graph;
mod bscratch;
mod experts;
mod gdn;
mod hc;
mod hot_experts;
mod kv_hash;
mod kv_persist;
mod kv_pool;
mod kv_restore;
mod kv_snap_fmt;
mod kv_snap_io;
mod kv_xfer;
mod layer;
mod model;
mod moe;
mod moe_routed;
mod ple;
mod ple_fwd;
mod prefill;
mod qsa;
mod scratch;
mod slots;
mod snap_store;
mod types;
mod vision_enc;
mod vision_pre;
mod vit_cache;

use vision_enc::VisionEncoder;
mod weights;

pub use experts::ExpertStore;
pub use kv_hash::MmHashRef;
pub use kv_restore::RestorePlan;
pub use types::KV_PAGE_TOKENS;

use bscratch::BScratch;
use experts::DecodeExpertCache;
use kv_pool::PagedKvPool;
use ple::PleStore;
use scratch::PScratch;
use slots::{SlotMeta, SlotStorage};
use snap_store::KvSnapshotStore;
pub use snap_store::SnapMatch;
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

/// 多模态 prefill 数据。
pub struct MmPrefillData<'a> {
    /// 图像特征
    pub features: &'a [u16],
    /// 特征行索引
    pub feat_row_at: &'a [i32],
    /// 特征行内容摘要
    pub row_digests: &'a [[u8; 32]],
    /// 三维位置
    pub pos3: &'a [[i32; 3]],
    /// `RoPE` 偏移
    pub rope_delta: i32,
}

/// Qwen4 L0 前向模型。
pub struct Qwen4Model {
    pub(crate) ctx: ZeContext,
    pub(crate) queue: Rc<ZeQueue>,
    pub(crate) imm: ZeList,
    pub(crate) kt: KernelTable,
    pub(crate) up: Uploader,
    pub(crate) weights: ModelWeights,
    pub(crate) estore: ExpertStore,
    pub(crate) ecache: DecodeExpertCache,
    pub(crate) bgraph: Option<batch_graph::BatchDecodeGraph>,
    pub(crate) ple: PleStore,
    pub(crate) cfg: ModelConfig,
    pub(crate) max_ctx: usize,
    pub(crate) block_topk: usize,
    pub(crate) max_batch: usize,
    pub(crate) ps: PScratch,
    pub(crate) bs: BScratch,
    pub(crate) kv_pool: PagedKvPool,
    pub(crate) slots_buf: SlotStorage,
    pub(crate) slot_meta: Vec<SlotMeta>,
    pub(crate) snapshots: Option<KvSnapshotStore>,
    pub(crate) next_restore_id: u64,
    pub(crate) h_ctrl: HostBuf,
    pub(crate) d_ctrl: DevBuf,
    pub(crate) d_gdn_heads: DevBuf,
    pub(crate) h_gdn_heads: HostBuf,
    pub(crate) h_rids: HostBuf,
    pub(crate) h_rw: HostBuf,
    pub(crate) h_logits: HostBuf,
    pub(crate) h_hidden: HostBuf,
    pub(crate) h_embed: HostBuf,
    pub(crate) last_hit_rate: f64,
    pub(crate) last_stats: StepStats,
    pub(crate) prefill_wait_ms: f64,
    pub(crate) prefill_plan_ms: f64,
    pub(crate) vision_enc: Option<VisionEncoder>,
    pub(crate) mrope_dev: DevBuf,
    pub(crate) mrope_host: HostBuf,
    pub(crate) vit_cache: vit_cache::VitFeatureCache,
    pub(crate) last_greedy: Vec<(u32, bool)>,
    pub(crate) phys_slot: Vec<usize>,
}

impl std::fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("max_ctx", &self.max_ctx)
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    /// 专家槽位数。
    #[must_use]
    pub const fn expert_slots_per_layer(&self) -> usize {
        self.ecache.slots_per_layer
    }

    /// 当前显存分配。
    #[must_use]
    pub fn allocated_device_bytes(&self) -> usize {
        self.ctx.allocated_device_bytes()
    }

    /// 最近解码命中率。
    #[must_use]
    pub const fn last_hit_rate(&self) -> f64 {
        self.last_hit_rate
    }

    /// 最近单步统计。
    #[must_use]
    pub const fn last_stats(&self) -> StepStats {
        self.last_stats
    }

    /// 预填充分项耗时。
    #[must_use]
    pub const fn prefill_breakdown_ms(&self) -> [f64; 2] {
        [self.prefill_wait_ms, self.prefill_plan_ms]
    }

    pub(crate) const fn max_ctx_limit(&self) -> usize {
        self.max_ctx
    }

    pub(crate) fn kv_pool_page_stats(&self) -> (usize, usize, usize) {
        (
            self.kv_pool.total_pages,
            self.kv_pool.free_page_count(),
            self.kv_pool.cached_page_count(),
        )
    }

    pub(crate) fn write_slot_ctrl(
        &mut self,
        slot: usize,
        step: usize,
        seq_len: usize,
        rope_delta: i32,
    ) -> Result<usize, EngineError> {
        let p32 = i32::try_from(step).map_err(|_| EngineError::new("位置超出 i32"))?;
        let s32 = i32::try_from(seq_len).map_err(|_| EngineError::new("长度超出 i32"))?;
        let gc = types::GraphControl {
            step: p32,
            seq_len: s32,
            abort_flag: 0,
            reserved0: rope_delta,
            alpha: 1.0,
            beta: 0.0,
            eps: 1e-5,
            reserved1: 0.0,
            slots: [0; 8],
        };
        self.h_ctrl
            .write_at_bytes(slot * 64, bytemuck::bytes_of(&gc))?;
        Ok(self.h_ctrl.offset_addr(slot * 64))
    }
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        drop(self.queue.sync());
        self.shutdown_snapshots();
    }
}
