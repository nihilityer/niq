//! Prefill 分块工作缓冲。

use crate::error::EngineError;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext};

use super::types::*;

#[derive(Debug, Clone, Copy)]
pub struct MoePlanLayout {
    pub gu_desc_off: usize,
    pub dn_desc_off: usize,
    pub wave_off: usize,
    pub gather_off: usize,
    pub rowmap_off: usize,
    pub rw_off: usize,
    pub total_bytes: usize,
}

pub const fn moe_plan_layout(cap: usize) -> MoePlanLayout {
    let a_rows_bytes = cap * TOP_K * 4;
    let gather_off = 28672;
    let rowmap_off = gather_off + a_rows_bytes;
    let rw_off = rowmap_off + a_rows_bytes;
    MoePlanLayout {
        gu_desc_off: 0,
        dn_desc_off: 12288,
        wave_off: 24576,
        gather_off,
        rowmap_off,
        rw_off,
        total_bytes: rw_off + a_rows_bytes,
    }
}

const fn align256(x: usize) -> usize {
    (x + 255) & !255
}

#[derive(Debug, Clone, Copy)]
struct PhaseLayout {
    ple_emb_off: usize,
    ple_key_off: usize,
    ple_val_off: usize,
    qkvz_off: usize,
    ab_off: usize,
    prepared_off: usize,
    raw_off: usize,
    gdn_out_off: usize,
    full_qkv_off: usize,
    q_off: usize,
    gate_z_off: usize,
    attn_out_off: usize,
    idx_qk_off: usize,
    idx_q_off: usize,
    scores_off: usize,
    ab_blocks_off: usize,
    slab_arena_off: usize,
    a_compact_off: usize,
    h_compact_off: usize,
    down_compact_off: usize,
    w_gu_wave_off: usize,
    w_dn_wave_off: usize,
    arena_bytes: usize,
}

fn compute_phase_layout(cap: usize) -> PhaseLayout {
    let a_rows = cap * TOP_K;
    let (ple_emb_off, ple_key_off, ple_val_off, ple_size) = {
        let mut cur = 0usize;
        cur = align256(cur);
        let ple_emb_off = cur;
        cur += cap * HIDDEN * 2;
        cur = align256(cur);
        let ple_key_off = cur;
        cur += cap * HC_WIDTH * 2;
        cur = align256(cur);
        let ple_val_off = cur;
        cur += cap * HIDDEN * 2;
        cur = align256(cur);
        (ple_emb_off, ple_key_off, ple_val_off, cur)
    };
    let (qkvz_off, ab_off, prepared_off, raw_off, gdn_out_off, gdn_size) = {
        let mut cur = 0usize;
        cur = align256(cur);
        let qkvz_off = cur;
        cur += cap * GDN_QKVZ_DIM * 2;
        cur = align256(cur);
        let ab_off = cur;
        cur += cap * GDN_AB_N_PAD * 2;
        cur = align256(cur);
        let prepared_off = cur;
        cur += cap * GDN_V_HEADS * 386 * 4;
        cur = align256(cur);
        let raw_off = cur;
        cur += cap * GDN_V_HEADS * GDN_D * 4;
        cur = align256(cur);
        let gdn_out_off = cur;
        cur += cap * GDN_V_HEADS * GDN_D * 2;
        cur = align256(cur);
        (qkvz_off, ab_off, prepared_off, raw_off, gdn_out_off, cur)
    };
    let (
        full_qkv_off,
        q_off,
        gate_z_off,
        attn_out_off,
        idx_qk_off,
        idx_q_off,
        scores_off,
        ab_blocks_off,
        qsa_size,
    ) = {
        let mut cur = 0usize;
        cur = align256(cur);
        let full_qkv_off = cur;
        cur += cap * QSA_QKV_ROWS * 2;
        cur = align256(cur);
        let q_off = cur;
        cur += cap * QSA_Q_DIM * 2;
        cur = align256(cur);
        let gate_z_off = cur;
        cur += cap * QSA_Q_DIM * 2;
        cur = align256(cur);
        let attn_out_off = cur;
        cur += cap * QSA_Q_DIM * 2;
        cur = align256(cur);
        let idx_qk_off = cur;
        cur += cap * IDX_N_PAD * 2;
        cur = align256(cur);
        let idx_q_off = cur;
        cur += cap * IDX_Q_DIM * 2;
        cur = align256(cur);
        let scores_off = cur;
        cur += cap * SCORE_STRIDE * 4;
        cur = align256(cur);
        let ab_blocks_off = cur;
        cur += cap * (BLOCK_TOPK + 4) * 4;
        cur = align256(cur);
        (
            full_qkv_off,
            q_off,
            gate_z_off,
            attn_out_off,
            idx_qk_off,
            idx_q_off,
            scores_off,
            ab_blocks_off,
            cur,
        )
    };
    let (
        slab_arena_off,
        a_compact_off,
        h_compact_off,
        down_compact_off,
        w_gu_wave_off,
        w_dn_wave_off,
        moe_size,
    ) = {
        let mut cur = 0usize;
        cur = align256(cur);
        let slab_arena_off = cur;
        cur += MOE_WAVE_B * EXPERT_SLOT_BYTES;
        cur = align256(cur);
        let a_compact_off = cur;
        cur += a_rows * HIDDEN * 2;
        cur = align256(cur);
        let h_compact_off = cur;
        cur += a_rows * MOE_INTER * 2;
        cur = align256(cur);
        let down_compact_off = cur;
        cur += a_rows * HIDDEN * 2;
        cur = align256(cur);
        let w_gu_wave_off = cur;
        cur += MOE_WAVE_B * 2 * MOE_INTER * HIDDEN * 2;
        cur = align256(cur);
        let w_dn_wave_off = cur;
        cur += MOE_WAVE_B * HIDDEN * MOE_INTER * 2;
        cur = align256(cur);
        (
            slab_arena_off,
            a_compact_off,
            h_compact_off,
            down_compact_off,
            w_gu_wave_off,
            w_dn_wave_off,
            cur,
        )
    };
    let arena_bytes = align256(
        [ple_size, gdn_size, qsa_size, moe_size]
            .into_iter()
            .max()
            .unwrap_or(0),
    );
    PhaseLayout {
        ple_emb_off,
        ple_key_off,
        ple_val_off,
        qkvz_off,
        ab_off,
        prepared_off,
        raw_off,
        gdn_out_off,
        full_qkv_off,
        q_off,
        gate_z_off,
        attn_out_off,
        idx_qk_off,
        idx_q_off,
        scores_off,
        ab_blocks_off,
        slab_arena_off,
        a_compact_off,
        h_compact_off,
        down_compact_off,
        w_gu_wave_off,
        w_dn_wave_off,
        arena_bytes,
    }
}

#[derive(Debug)]
pub struct PScratch {
    pub cap: usize,
    pub h: DevBuf,
    pub n: DevBuf,
    pub x: DevBuf,
    pub act: DevBuf,
    pub inj: DevBuf,
    pub down_raw: DevBuf,
    pub mix_up: DevBuf,
    pub block_out: DevBuf,
    pub ple_stage: HostBuf,
    pub sgu: DevBuf,
    pub sh: DevBuf,
    pub sout: DevBuf,
    pub sg_raw: DevBuf,
    pub router_scores: DevBuf,
    pub rids_host: HostBuf,
    pub rw_host: HostBuf,
    pub plan_host: HostBuf,
    pub plan_dev: DevBuf,
    pub moe_out: DevBuf,
    pub arena: DevBuf,
    lay: PhaseLayout,
}

impl PScratch {
    pub fn new(ctx: &ZeContext, cap_in: usize) -> Result<Self, EngineError> {
        let cap = ceil_div(cap_in, 128) * 128;
        let alloc_b = |elems: usize| -> Result<DevBuf, EngineError> {
            ctx.alloc_device(elems * 2).map_err(EngineError::from)
        };
        let lay = compute_phase_layout(cap);
        let plan_bytes = moe_plan_layout(cap).total_bytes.max(4096);
        Ok(Self {
            cap,
            h: alloc_b(cap * HC_WIDTH)?,
            n: alloc_b(cap * HC_WIDTH)?,
            x: alloc_b(cap * HIDDEN)?,
            act: alloc_b(cap * HC_LOW_RANK)?,
            inj: ctx.alloc_device(cap * HC_GROUPS * 4)?,
            down_raw: alloc_b(cap * 512)?,
            mix_up: alloc_b(cap * HC_WIDTH)?,
            block_out: alloc_b(cap * HIDDEN)?,
            ple_stage: ctx.alloc_host(cap * HIDDEN * 2)?,
            sgu: alloc_b(cap * 2 * MOE_INTER)?,
            sh: alloc_b(cap * MOE_INTER)?,
            sout: alloc_b(cap * HIDDEN)?,
            sg_raw: alloc_b(cap * 256)?,
            router_scores: alloc_b(cap * N_EXPERTS)?,
            rids_host: ctx.alloc_host(cap * TOP_K * 4)?,
            rw_host: ctx.alloc_host(cap * TOP_K * 4)?,
            plan_host: ctx.alloc_host(plan_bytes)?,
            plan_dev: ctx.alloc_device(plan_bytes)?,
            moe_out: alloc_b(cap * HIDDEN)?,
            arena: ctx.alloc_device(lay.arena_bytes.max(256))?,
            lay,
        })
    }

    pub fn ple_emb_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.ple_emb_off)
    }

    pub fn ple_key_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.ple_key_off)
    }

    pub fn ple_val_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.ple_val_off)
    }

    pub fn qkvz_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.qkvz_off)
    }

    pub fn qkvz_offset(&self, off: usize) -> usize {
        self.arena.offset_addr(self.lay.qkvz_off + off)
    }

    pub fn ab_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.ab_off)
    }

    pub fn prepared_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.prepared_off)
    }

    pub fn raw_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.raw_off)
    }

    pub fn gdn_out_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.gdn_out_off)
    }

    pub fn full_qkv_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.full_qkv_off)
    }

    pub fn q_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.q_off)
    }

    pub fn gate_z_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.gate_z_off)
    }

    pub fn attn_out_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.attn_out_off)
    }

    pub fn idx_qk_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.idx_qk_off)
    }

    pub fn idx_q_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.idx_q_off)
    }

    pub fn scores_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.scores_off)
    }

    pub fn ab_blocks_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.ab_blocks_off)
    }

    pub fn slab_arena_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.slab_arena_off)
    }

    pub fn slab_arena_offset(&self, off: usize) -> usize {
        self.arena.offset_addr(self.lay.slab_arena_off + off)
    }

    pub fn a_compact_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.a_compact_off)
    }

    pub fn a_compact_offset(&self, off: usize) -> usize {
        self.arena.offset_addr(self.lay.a_compact_off + off)
    }

    pub fn h_compact_offset(&self, off: usize) -> usize {
        self.arena.offset_addr(self.lay.h_compact_off + off)
    }

    pub fn down_compact_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.down_compact_off)
    }

    pub fn down_compact_offset(&self, off: usize) -> usize {
        self.arena.offset_addr(self.lay.down_compact_off + off)
    }

    pub fn w_gu_wave_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.w_gu_wave_off)
    }

    pub fn w_dn_wave_addr(&self) -> usize {
        self.arena.offset_addr(self.lay.w_dn_wave_off)
    }
}

#[derive(Debug)]
pub struct DScratch {
    pub h: DevBuf,
    pub n: DevBuf,
    pub x: DevBuf,
    pub act: DevBuf,
    pub inj: DevBuf,
    pub down_raw: DevBuf,
    pub mix_up: DevBuf,
    pub block_out: DevBuf,
    pub lin_all: DevBuf,
    pub gdn_out: DevBuf,
    pub full_qkv: DevBuf,
    pub q: DevBuf,
    pub z: DevBuf,
    pub attn_out: DevBuf,
    pub iqk: DevBuf,
    pub iq: DevBuf,
    pub scores: DevBuf,
    pub ab: DevBuf,
    pub wg_hist: DevBuf,
    pub partials: DevBuf,
    pub router_scores: DevBuf,
    pub moe_h: DevBuf,
    pub down_acc: DevBuf,
    pub sgu: DevBuf,
    pub sh: DevBuf,
    pub sout: DevBuf,
    pub moe_y: DevBuf,
    pub logits: DevBuf,
    pub sg: DevBuf,
    pub moe_ids: DevBuf,
}

impl DScratch {
    pub fn new(ctx: &ZeContext) -> Result<Self, EngineError> {
        let b = |n: usize| -> Result<DevBuf, EngineError> {
            ctx.alloc_device(n * 2).map_err(EngineError::from)
        };
        let f = |n: usize| -> Result<DevBuf, EngineError> {
            ctx.alloc_device(n * 4).map_err(EngineError::from)
        };
        Ok(Self {
            h: b(HC_WIDTH)?,
            n: b(HC_WIDTH)?,
            x: b(HIDDEN)?,
            act: b(HC_LOW_RANK)?,
            inj: f(HC_GROUPS)?,
            down_raw: b(512)?,
            mix_up: b(HC_WIDTH)?,
            block_out: b(HIDDEN)?,
            lin_all: b(GDN_ALL_DIM)?,
            gdn_out: b(GDN_V_HEADS * GDN_D)?,
            full_qkv: b(QSA_QKV_ROWS)?,
            q: b(QSA_Q_DIM)?,
            z: b(QSA_Q_DIM)?,
            attn_out: b(QSA_Q_DIM)?,
            iqk: b(IDX_ROWS)?,
            iq: b(IDX_Q_DIM)?,
            scores: f(SCORE_STRIDE)?,
            ab: f(BLOCK_TOPK + 4)?,
            wg_hist: ctx.alloc_device(64 * 256 * 2)?,
            partials: f(QSA_Q_HEADS * SDPA_SPLIT * PART_STRIDE)?,
            router_scores: b(N_EXPERTS)?,
            moe_h: b(TOP_K * MOE_INTER)?,
            down_acc: f(TOP_K * HIDDEN)?,
            moe_y: b(HIDDEN)?,
            sgu: b(2 * MOE_INTER)?,
            sh: b(MOE_INTER)?,
            sout: b(HIDDEN)?,
            logits: b(VOCAB)?,
            sg: b(64)?,
            moe_ids: f(64)?,
        })
    }
}
