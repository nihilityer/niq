//! PLE 层前向（SSD 查表反量化 + 投影/门控/膨胀卷积）。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

impl Qwen4Model {
    pub(crate) fn ple_block(
        &self,
        list: &ZeList,
        h_addr: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
    ) -> Result<(), EngineError> {
        let pw = &self.weights.ple;
        let kn_addr = self.ps.n.addr();
        let qn_addr = self.ps.mix_up.addr();
        let gv_addr = self.ps.ple_key_addr();

        if count == 1 {
            ops::gemv(
                list,
                &self.kt,
                pw.w_key.addr(),
                self.ps.ple_emb_addr(),
                self.ps.ple_key_addr(),
                HC_WIDTH,
                HIDDEN,
                1,
            )?;
            ops::gemv(
                list,
                &self.kt,
                pw.w_val.addr(),
                self.ps.ple_emb_addr(),
                self.ps.ple_val_addr(),
                HIDDEN,
                HIDDEN,
                1,
            )?;
        } else {
            ops::gemm_nt(
                list,
                &self.kt,
                self.ps.ple_emb_addr(),
                pw.w_key.addr(),
                self.ps.ple_key_addr(),
                m_pad,
                HC_WIDTH,
                HIDDEN,
            )?;
            ops::gemm_nt(
                list,
                &self.kt,
                self.ps.ple_emb_addr(),
                pw.w_val.addr(),
                self.ps.ple_val_addr(),
                m_pad,
                HIDDEN,
                HIDDEN,
            )?;
        }

        ops::hc_norm(
            list,
            &self.kt,
            self.ps.ple_key_addr(),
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
                KArg::Ptr(self.ps.ple_val_addr()),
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

        list.barrier()?;
        self.kt.launch(
            list,
            "niq_ple_conv_pre",
            u32::try_from(ceil_div(count * HC_WIDTH, 64))
                .map_err(|_| EngineError::new("PLE conv grid 溢出"))?,
            &[
                KArg::Ptr(kn_addr),
                KArg::Ptr(gv_addr),
                KArg::Ptr(self.ple_conv.addr()),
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
                .map_err(|_| EngineError::new("PLE ring grid 溢出"))?,
            &[
                KArg::Ptr(kn_addr + src_off),
                KArg::Ptr(self.ple_conv.addr()),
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
