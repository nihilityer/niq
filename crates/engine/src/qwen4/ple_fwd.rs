//! PLE 层前向（n-gram 反量化投影、门控与膨胀卷积环）。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

#[derive(Debug, Clone, Copy)]
pub struct PleBufs {
    /// 嵌入缓冲
    pub emb: usize,
    /// 键投影缓冲
    pub key: usize,
    /// 值投影缓冲
    pub val: usize,
    /// 键归一缓冲
    pub kn: usize,
    /// 查询归一缓冲
    pub qn: usize,
    /// 卷积环状态
    pub conv: usize,
}

impl Qwen4Model {
    pub(crate) fn ple_block(
        &self,
        list: &ZeList,
        h_addr: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
        b: PleBufs,
    ) -> Result<(), EngineError> {
        let pw = &self.weights.ple;
        let kn_addr = b.kn;
        let qn_addr = b.qn;
        let gv_addr = b.key;

        if count == 1 {
            ops::gemv(
                list,
                &self.kt,
                pw.w_key.addr(),
                b.emb,
                b.key,
                HC_WIDTH,
                HIDDEN,
                1,
            )?;
            ops::gemv(
                list,
                &self.kt,
                pw.w_val.addr(),
                b.emb,
                b.val,
                HIDDEN,
                HIDDEN,
                1,
            )?;
        } else {
            ops::gemm_nt(
                list,
                &self.kt,
                b.emb,
                pw.w_key.addr(),
                b.key,
                m_pad,
                HC_WIDTH,
                HIDDEN,
            )?;
            ops::gemm_nt(
                list,
                &self.kt,
                b.emb,
                pw.w_val.addr(),
                b.val,
                m_pad,
                HIDDEN,
                HIDDEN,
            )?;
        }

        ops::hc_norm(
            list,
            &self.kt,
            b.key,
            0,
            0,
            pw.norm_key.addr(),
            kn_addr,
            count,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;
        ops::hc_norm(
            list,
            &self.kt,
            h_addr,
            0,
            0,
            pw.norm_query.addr(),
            qn_addr,
            count,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;

        list.barrier()?;
        self.kt.launch(
            list,
            "niq_ple_gv",
            u32::try_from(count * HC_GROUPS).map_err(|_| EngineError::new("PLE gate grid 溢出"))?,
            &[
                KArg::Ptr(kn_addr),
                KArg::Ptr(qn_addr),
                KArg::Ptr(b.val),
                KArg::Ptr(gv_addr),
                KArg::I32(to_i32(count * HC_GROUPS)?),
                KArg::I32(to_i32(HC_GROUPS)?),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::F32(0.022_097_087),
            ],
        )?;
        list.barrier()?;

        ops::hc_norm(
            list,
            &self.kt,
            gv_addr,
            0,
            0,
            pw.norm_conv.addr(),
            kn_addr,
            count,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;

        self.ple_conv_tail(list, kn_addr, gv_addr, b.conv, h_addr, start_pos, count)?;
        Ok(())
    }
}

impl Qwen4Model {
    pub(crate) fn ple_conv_only(
        &self,
        list: &ZeList,
        h_addr: usize,
        start_pos: usize,
        b: PleBufs,
    ) -> Result<(), EngineError> {
        self.ple_conv_tail(list, b.kn, b.key, b.conv, h_addr, start_pos, 1)
    }

    #[allow(clippy::too_many_arguments, reason = "卷积环缓冲指针与位置")]
    fn ple_conv_tail(
        &self,
        list: &ZeList,
        kn_addr: usize,
        gv_addr: usize,
        conv_state: usize,
        h_addr: usize,
        start_pos: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let pw = &self.weights.ple;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_ple_conv_pre",
            u32::try_from(ceil_div(count * HC_WIDTH, 64))
                .map_err(|_| EngineError::new("PLE conv grid 溢出"))?,
            &[
                KArg::Ptr(kn_addr),
                KArg::Ptr(gv_addr),
                KArg::Ptr(conv_state),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(HC_WIDTH)?),
                KArg::Ptr(pw.conv_w.addr()),
                KArg::Ptr(0),
                KArg::Ptr(h_addr),
            ],
        )?;
        list.barrier()?;

        let rows_c = count.min(9);
        let src_off = (count - rows_c) * HC_WIDTH * 2;
        self.kt.launch(
            list,
            "niq_ring_write",
            u32::try_from(ceil_div(rows_c * HC_WIDTH, 64))
                .map_err(|_| EngineError::new("GDN ring grid 溢出"))?,
            &[
                KArg::Ptr(kn_addr + src_off),
                KArg::Ptr(conv_state),
                KArg::I32(to_i32(start_pos + count - rows_c)?),
                KArg::I32(to_i32(rows_c)?),
                KArg::I32(to_i32(HC_WIDTH)?),
                KArg::I32(to_i32(HC_WIDTH)?),
                KArg::I32(9),
            ],
        )?;
        list.barrier()?;
        Ok(())
    }
}

impl Qwen4Model {
    pub(crate) fn ple_front_batch(
        &self,
        list: &ZeList,
        h_addr: usize,
        rows: usize,
        b: PleBufs,
    ) -> Result<(), EngineError> {
        let pw = &self.weights.ple;
        ops::gemv(
            list,
            &self.kt,
            pw.w_key.addr(),
            b.emb,
            b.key,
            HC_WIDTH,
            HIDDEN,
            rows,
        )?;
        ops::gemv(
            list,
            &self.kt,
            pw.w_val.addr(),
            b.emb,
            b.val,
            HIDDEN,
            HIDDEN,
            rows,
        )?;
        ops::hc_norm(
            list,
            &self.kt,
            b.key,
            0,
            0,
            pw.norm_key.addr(),
            b.kn,
            rows,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;
        ops::hc_norm(
            list,
            &self.kt,
            h_addr,
            0,
            0,
            pw.norm_query.addr(),
            b.qn,
            rows,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_ple_gv",
            u32::try_from(rows * HC_GROUPS).map_err(|_| EngineError::new("PLE gate grid 溢出"))?,
            &[
                KArg::Ptr(b.kn),
                KArg::Ptr(b.qn),
                KArg::Ptr(b.val),
                KArg::Ptr(b.key),
                KArg::I32(to_i32(rows * HC_GROUPS)?),
                KArg::I32(to_i32(HC_GROUPS)?),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::F32(0.022_097_087),
            ],
        )?;
        list.barrier()?;
        ops::hc_norm(
            list,
            &self.kt,
            b.key,
            0,
            0,
            pw.norm_conv.addr(),
            b.kn,
            rows,
            HIDDEN,
            HC_GROUPS,
            GEMMA_EPS,
            true,
        )
        .map_err(EngineError::from)
    }
}
