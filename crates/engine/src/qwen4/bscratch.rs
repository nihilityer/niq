//! 批解码共享工作缓冲（按紧凑行号排列，容量 `max_batch`）。

use nihility_iq_ze::{DevBuf, HostBuf, ZeContext};

use super::types::*;
use crate::error::EngineError;

#[derive(Debug)]
pub struct BScratch {
    pub h: DevBuf,
    pub n: DevBuf,
    pub x: DevBuf,
    pub act: DevBuf,
    pub inj: DevBuf,
    pub block_out: DevBuf,
    pub moe_out: DevBuf,
    pub ple_stage: HostBuf,
    pub ple_emb: DevBuf,
    pub ple_key: DevBuf,
    pub ple_val: DevBuf,
    pub ple_qn: DevBuf,
    pub ple_kn: DevBuf,
    pub lin_all: DevBuf,
    pub gdn_out: DevBuf,
    pub full_qkv: DevBuf,
    pub idx_qk: DevBuf,
    pub q: DevBuf,
    pub z: DevBuf,
    pub iq: DevBuf,
    pub attn_out: DevBuf,
    pub partials: DevBuf,
    pub scores: DevBuf,
    pub wg_hist: DevBuf,
    pub ab_log: DevBuf,
    pub ab_phys: DevBuf,
    pub router_scores: DevBuf,
    pub sg: DevBuf,
    pub sout: DevBuf,
    pub sgu: DevBuf,
    pub sh: DevBuf,
    pub moe_h: DevBuf,
    pub down_acc: DevBuf,
    pub moe_ids: DevBuf,
    pub logits: DevBuf,
    pub moe_bplan: HostBuf,
    pub argmax_partials: DevBuf,
    pub argmax_ids: HostBuf,
    pub argmax_flags: HostBuf,
}

impl BScratch {
    pub fn new(ctx: &ZeContext, batch: usize) -> Result<Self, EngineError> {
        let b = |n: usize| -> Result<DevBuf, EngineError> {
            ctx.alloc_device(n * 2).map_err(EngineError::from)
        };
        let f = |n: usize| -> Result<DevBuf, EngineError> {
            ctx.alloc_device(n * 4).map_err(EngineError::from)
        };
        Ok(Self {
            h: b(batch * HC_WIDTH)?,
            n: b(batch * HC_WIDTH)?,
            x: b(batch * HIDDEN)?,
            act: b(batch * HC_LOW_RANK)?,
            inj: f(batch * HC_GROUPS)?,
            block_out: b(batch * HIDDEN)?,
            moe_out: b(batch * HIDDEN)?,
            ple_stage: ctx.alloc_host(batch * HIDDEN * 2)?,
            ple_emb: b(batch * HIDDEN)?,
            ple_key: b(batch * HC_WIDTH)?,
            ple_val: b(batch * HIDDEN)?,
            ple_qn: b(batch * HC_WIDTH)?,
            ple_kn: b(batch * HC_WIDTH)?,
            lin_all: b(batch * GDN_ALL_DIM)?,
            gdn_out: b(batch * GDN_V_HEADS * GDN_D)?,
            full_qkv: b(batch * QSA_QKV_ROWS)?,
            idx_qk: b(batch * IDX_ROWS)?,
            q: b(batch * QSA_Q_DIM)?,
            z: b(batch * QSA_Q_DIM)?,
            iq: b(batch * IDX_Q_DIM)?,
            attn_out: b(batch * QSA_Q_DIM)?,
            partials: f(batch * QSA_Q_HEADS * SDPA_SPLIT * PART_STRIDE)?,
            scores: f(batch * SCORE_STRIDE)?,
            wg_hist: ctx.alloc_device(batch * 64 * 256 * 2)?,
            ab_log: f(batch * (BLOCK_TOPK + 4))?,
            ab_phys: f(batch * (BLOCK_TOPK + 4))?,
            router_scores: b(batch * N_EXPERTS)?,
            sg: ctx.alloc_device((batch * 2).max(256))?,
            sout: b(batch * HIDDEN)?,
            sgu: b(batch * 2 * MOE_INTER)?,
            sh: b(batch * MOE_INTER)?,
            moe_h: b(batch * TOP_K * MOE_INTER)?,
            down_acc: f(batch * TOP_K * HIDDEN)?,
            moe_ids: f(batch * TOP_K)?,
            logits: b(batch * VOCAB)?,
            moe_bplan: ctx.alloc_host(N_LAYERS * MOE_BPLAN_WORDS * 4)?,
            argmax_partials: ctx.alloc_device(batch * ARGMAX_BLOCKS * 16)?,
            argmax_ids: ctx.alloc_host(batch * 4)?,
            argmax_flags: ctx.alloc_host(batch * 4)?,
        })
    }

    pub fn hc_bufs(&self) -> super::hc::HcBufs {
        super::hc::HcBufs {
            h: self.h.addr(),
            n: self.n.addr(),
            act: self.act.addr(),
            inj: self.inj.addr(),
            x: self.x.addr(),
            down_raw: 0,
            mix_up: 0,
        }
    }
}
