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

pub const GU_PACKED_SZ: usize = 1_048_576;
pub const GU_CODES_OFF: usize = GU_PACKED_SZ;
pub const GU_CODES_SZ: usize = 32_768;
pub const DN_PACKED_OFF: usize = 1_081_344;
pub const DN_PACKED_SZ: usize = 524_288;
pub const DN_CODES_OFF: usize = 1_605_632;
pub const DN_CODES_SZ: usize = 16_384;
pub const EXPERT_SLOT_BYTES: usize = 1_622_016;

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
pub struct MoeNestedScaleDesc {
    pub codes: u64,
    pub nested_absmax: u64,
    pub nested_quant_map: u64,
    pub offset: f32,
    pub blocksize: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeNf4NestedSlotDesc {
    pub gate_up_packed: u64,
    pub gate_up_absmax: u64,
    pub down_packed: u64,
    pub down_absmax: u64,
    pub gate_up_nested: MoeNestedScaleDesc,
    pub down_nested: MoeNestedScaleDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NiqNf4UnpackSlot {
    pub packed: u64,
    pub codes: u64,
    pub nabs: u64,
    pub qmap: u64,
    pub offset: f32,
    pub pad: i32,
}

const _: () = assert!(std::mem::size_of::<GraphControl>() == 64);
const _: () = assert!(std::mem::size_of::<MoeNestedScaleDesc>() == 32);
const _: () = assert!(std::mem::size_of::<MoeNf4NestedSlotDesc>() == 96);
const _: () = assert!(std::mem::size_of::<NiqNf4UnpackSlot>() == 40);

#[must_use]
pub const fn is_qsa_layer(layer: usize) -> bool {
    (layer + 1).is_multiple_of(4)
}

pub fn to_i32(v: usize) -> Result<i32, crate::error::EngineError> {
    i32::try_from(v).map_err(|_| crate::error::EngineError::new(format!("值 {v} 超出 i32 范围")))
}

#[must_use]
pub const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}
