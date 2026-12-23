//! `HyperConnection` 混流与注入。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::types::*;
use super::weights::HcWeights;
use nihility_iq_kernels::qwen4::ops;

#[derive(Debug, Clone, Copy)]
pub struct HcBufs {
    pub h: usize,
    pub n: usize,
    pub act: usize,
    pub inj: usize,
    pub x: usize,
    pub down_raw: usize,
    pub mix_up: usize,
}

impl Qwen4Model {
    pub(crate) fn hc_pre(
        &self,
        list: &ZeList,
        hc: &HcWeights,
        b: HcBufs,
        rows: usize,
        with_inject: bool,
        pending: (usize, usize),
    ) -> Result<(), EngineError> {
        ops::hc_norm(
            list,
            &self.kt,
            b.h,
            pending.0,
            pending.1,
            hc.norm_w.addr(),
            b.n,
            rows,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;

        if rows <= 4 {
            let inj_w = if with_inject { hc.inject_addr() } else { 0 };
            let total_rows = HC_LOW_RANK + if with_inject { HC_GROUPS } else { 0 };
            let key_down = format!("hc_down_r{rows}");
            list.barrier()?;
            self.kt.launch(
                list,
                &key_down,
                u32::try_from(ceil_div(total_rows, 2))
                    .map_err(|_| EngineError::new("HC down grid 溢出"))?,
                &[
                    KArg::Ptr(b.n),
                    KArg::Ptr(hc.down_addr()),
                    KArg::Ptr(inj_w),
                    KArg::Ptr(b.act),
                    KArg::Ptr(b.inj),
                    KArg::I32(to_i32(HC_LOW_RANK)?),
                    KArg::I32(to_i32(HIDDEN)?),
                    KArg::I32(to_i32(HC_GROUPS)?),
                ],
            )?;
            list.barrier()?;
            let key_up = format!("hc_up_r{rows}");
            self.kt.launch(
                list,
                &key_up,
                128,
                &[
                    KArg::Ptr(b.act),
                    KArg::Ptr(hc.w_up.addr()),
                    KArg::Ptr(b.n),
                    KArg::Ptr(b.x),
                    KArg::I32(to_i32(HIDDEN)?),
                ],
            )?;
            list.barrier()?;
            return Ok(());
        }

        let m_pad = ceil_div(rows, 128) * 128;
        ops::gemm_nt(
            list,
            &self.kt,
            b.n,
            hc.w_down_cat.addr(),
            b.down_raw,
            m_pad,
            512,
            HC_WIDTH,
        )?;
        self.kt.launch(
            list,
            "niq_hc_down_epi",
            u32::try_from(ceil_div(rows * HC_LOW_RANK, 64))
                .map_err(|_| EngineError::new("HC epi grid 溢出"))?,
            &[
                KArg::Ptr(b.down_raw),
                KArg::Ptr(b.act),
                KArg::Ptr(if with_inject { b.inj } else { 0 }),
                KArg::I32(to_i32(rows)?),
                KArg::I32(i32::from(with_inject)),
            ],
        )?;
        list.barrier()?;
        ops::gemm_nt(
            list,
            &self.kt,
            b.act,
            hc.w_up.addr(),
            b.mix_up,
            m_pad,
            HC_WIDTH,
            HC_LOW_RANK,
        )?;
        self.kt.launch(
            list,
            "niq_hc_mix_red",
            u32::try_from(ceil_div(rows * HIDDEN, 64))
                .map_err(|_| EngineError::new("HC mix grid 溢出"))?,
            &[
                KArg::Ptr(b.n),
                KArg::Ptr(b.mix_up),
                KArg::Ptr(b.x),
                KArg::I32(to_i32(rows * HIDDEN)?),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::I32(to_i32(HC_GROUPS)?),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }
}
