//! 模型几何常量与 GPU 共享结构体。

pub const HIDDEN: usize = 2048;
pub const HC_GROUPS: usize = 4;
pub const HC_WIDTH: usize = HIDDEN * HC_GROUPS;
pub const HC_LOW_RANK: usize = 256;
pub const N_LAYERS: usize = 40;
pub const N_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const MOE_WAVE_B: usize = 64;

pub const GDN_Q_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_D: usize = 128;
pub const GDN_QKV_DIM: usize = (2 * GDN_Q_HEADS + GDN_V_HEADS) * GDN_D;
pub const GDN_QKVZ_DIM: usize = GDN_QKV_DIM + GDN_V_HEADS * GDN_D;
pub const GDN_ALL_DIM: usize = GDN_QKVZ_DIM + 2 * GDN_V_HEADS;
pub const GDN_LIN_N_PAD: usize = 12544;
pub const GDN_AB_N_PAD: usize = 256;

pub const QSA_Q_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_ROPE_DIM: usize = 64;
pub const QSA_Q_DIM: usize = QSA_Q_HEADS * QSA_HEAD_DIM;
pub const QSA_KV_DIM: usize = QSA_KV_HEADS * QSA_HEAD_DIM;
pub const QSA_QKV_ROWS: usize = 2 * QSA_Q_DIM + 2 * QSA_KV_DIM;
pub const IDX_ROWS: usize = 640;
pub const IDX_N_PAD: usize = 768;
pub const IDX_Q_DIM: usize = 512;
pub const BLOCK_SIZE: usize = 4;
pub const BLOCK_TOPK: usize = 512;
pub const SCORE_STRIDE: usize = 16384 + 256;
pub const SDPA_SPLIT: usize = 64;
pub const PART_STRIDE: usize = 272;

pub const VOCAB: usize = 248320;

pub const KV_PAGE_TOKENS: usize = 64;
pub const KV_PAGE_SHIFT: i32 = 6;
pub const CK_UNITS_PER_PAGE: usize = KV_PAGE_TOKENS / BLOCK_SIZE;
pub const CK_PAGE_SHIFT: i32 = 4;
pub const KV_XFER_TOKENS: usize = 8192;
pub const MAX_BATCH_LIMIT: usize = 4;
pub const GDN_LAYERS: usize = N_LAYERS - N_LAYERS / 4;
pub const GDN_S_LAYER_BYTES: usize = GDN_V_HEADS * GDN_D * GDN_D * 4;
pub const GDN_CS_LAYER_BYTES: usize = 3 * GDN_QKV_DIM * 4;
pub const PLE_CONV_BYTES: usize = 9 * HC_WIDTH * 4;

pub const I6_GU_W_BYTES: usize = 1024 * 2048 * 3 / 4;
pub const I6_GU_S_BYTES: usize = 1024 * 32 * 2;
pub const I6_DN_W_BYTES: usize = 2048 * 512 * 3 / 4;
pub const I6_DN_S_BYTES: usize = 2048 * 8 * 2;
pub const I6_GU_S_OFF: usize = I6_GU_W_BYTES;
pub const I6_DN_W_OFF: usize = I6_GU_S_OFF + I6_GU_S_BYTES;
pub const I6_DN_S_OFF: usize = I6_DN_W_OFF + I6_DN_W_BYTES;
pub const INT6_SLAB_BYTES: usize = I6_DN_S_OFF + I6_DN_S_BYTES;
pub const PLE_INT8_ROW_BYTES: usize = 130;

pub const GEMMA_EPS: f32 = 1e-6;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GraphControl {
    pub step: i32,
    pub seq_len: i32,
    pub abort_flag: i32,
    pub reserved0: i32,
    pub alpha: f32,
    pub beta: f32,
    pub eps: f32,
    pub reserved1: f32,
    pub slots: [i32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExpertSlotDesc {
    pub packed: u64,
    pub scales: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExpertMoeSlotDesc {
    pub gu_packed: u64,
    pub gu_scales: u64,
    pub dn_packed: u64,
    pub dn_scales: u64,
}

const _: () = assert!(std::mem::size_of::<GraphControl>() == 64);
const _: () = assert!(std::mem::size_of::<ExpertSlotDesc>() == 16);
const _: () = assert!(std::mem::size_of::<ExpertMoeSlotDesc>() == 32);
const _: () = assert!(INT6_SLAB_BYTES == 2_457_600);
const _: () = assert!(PLE_INT8_ROW_BYTES == 130);

#[must_use]
pub const fn is_qsa_layer(layer: usize) -> bool {
    (layer + 1).is_multiple_of(4)
}

pub fn to_i32(v: usize) -> Result<i32, crate::error::EngineError> {
    i32::try_from(v).map_err(|_| crate::error::EngineError::new(format!("值 {v} 超出 i32 范围")))
}

pub fn to_u32(v: usize, what: &str) -> Result<u32, crate::error::EngineError> {
    u32::try_from(v).map_err(|_| crate::error::EngineError::new(format!("{what} 超出 u32 范围")))
}

#[must_use]
pub const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

pub const MOE_BPLAN_WORDS: usize = 8 + MAX_BATCH_LIMIT * TOP_K * 8;

pub const ARGMAX_BLOCKS: usize = 128;
