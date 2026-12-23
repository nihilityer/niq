//! `Gated DeltaNet`（GDN）前向（decode ESIMD 与 prefill XMX chunk scan）。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::model::gdn_index;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

const SCALE_GDN: f32 = 0.088_388_35;

impl Qwen4Model {
    pub(crate) fn gdn_decode(&self, list: &ZeList, layer: usize) -> Result<(), EngineError> {
        let gw = self.weights.layers[layer]
            .gdn
            .as_ref()
            .ok_or_else(|| EngineError::new("GDN 层权重缺失"))?;
        let gi = gdn_index(layer);
        let s_addr = self.gdn_s.offset_addr(gi * GDN_V_HEADS * GDN_D * GDN_D * 4);
        let cs_addr = self.gdn_cs.offset_addr(gi * 3 * GDN_QKV_DIM * 4);
        let head_ptr = self.gdn_heads.offset_addr(gi * 4);

        ops::gemv(
            list,
            &self.kt,
            gw.w_lin.addr(),
            self.ds.x.addr(),
            self.ds.lin_all.addr(),
            GDN_ALL_DIM,
            HIDDEN,
            1,
        )?;

        list.barrier()?;
        self.kt.launch(
            list,
            "gdn_dec",
            32,
            &[
                KArg::Ptr(self.ds.lin_all.addr()),
                KArg::Ptr(gw.conv_w.addr()),
                KArg::Ptr(gw.norm_w.addr()),
                KArg::Ptr(gw.a_log.addr()),
                KArg::Ptr(gw.dt_bias.addr()),
                KArg::Ptr(s_addr),
                KArg::Ptr(cs_addr),
                KArg::Ptr(self.ds.gdn_out.addr()),
                KArg::I32(0),
                KArg::Ptr(head_ptr),
                KArg::I32(to_i32(GDN_Q_HEADS)?),
                KArg::I32(to_i32(GDN_V_HEADS)?),
                KArg::F32(GEMMA_EPS),
                KArg::F32(SCALE_GDN),
                KArg::Ptr(0),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "gdn_commit",
            16,
            &[
                KArg::Ptr(self.ds.lin_all.addr()),
                KArg::Ptr(cs_addr),
                KArg::I32(0),
                KArg::Ptr(head_ptr),
                KArg::I32(to_i32(GDN_QKV_DIM)?),
            ],
        )?;
        list.barrier()?;

        ops::gemv(
            list,
            &self.kt,
            gw.w_out.addr(),
            self.ds.gdn_out.addr(),
            self.ds.block_out.addr(),
            HIDDEN,
            GDN_V_HEADS * GDN_D,
            1,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn gdn_prefill(
        &self,
        list: &ZeList,
        layer: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
    ) -> Result<(), EngineError> {
        let gw = self.weights.layers[layer]
            .gdn
            .as_ref()
            .ok_or_else(|| EngineError::new("GDN 层权重缺失"))?;
        let gi = gdn_index(layer);
        let s_addr = self.gdn_s.offset_addr(gi * GDN_V_HEADS * GDN_D * GDN_D * 4);
        let cs_addr = self.gdn_cs.offset_addr(gi * 3 * GDN_QKV_DIM * 4);

        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            gw.w_lin.addr(),
            self.ps.qkvz_addr(),
            m_pad,
            GDN_QKVZ_DIM,
            HIDDEN,
        )?;
        let w_ab_addr = gw.w_lin.offset_addr(GDN_QKVZ_DIM * HIDDEN * 2);
        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            w_ab_addr,
            self.ps.ab_addr(),
            m_pad,
            GDN_AB_N_PAD,
            HIDDEN,
        )?;

        list.barrier()?;
        self.kt.launch(
            list,
            "niq_gdn_prep",
            u32::try_from(count * GDN_Q_HEADS)
                .map_err(|_| EngineError::new("GDN prep grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.qkvz_addr()),
                KArg::Ptr(self.ps.ab_addr()),
                KArg::Ptr(gw.conv_w.addr()),
                KArg::Ptr(cs_addr),
                KArg::Ptr(gw.a_log.addr()),
                KArg::Ptr(gw.dt_bias.addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(GDN_Q_HEADS)?),
                KArg::I32(to_i32(GDN_V_HEADS)?),
                KArg::I32(to_i32(GDN_AB_N_PAD)?),
                KArg::F32(GEMMA_EPS),
                KArg::Ptr(self.ps.prepared_addr()),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "gdn_scan_xmx",
            u32::try_from(GDN_V_HEADS).map_err(|_| EngineError::new("GDN scan grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.prepared_addr()),
                KArg::Ptr(s_addr),
                KArg::Ptr(self.ps.raw_addr()),
                KArg::I32(to_i32(GDN_V_HEADS)?),
                KArg::I32(to_i32(count)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_gdn_finish",
            u32::try_from(count * GDN_V_HEADS)
                .map_err(|_| EngineError::new("GDN finish grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.raw_addr()),
                KArg::Ptr(self.ps.qkvz_offset(GDN_QKV_DIM * 2)),
                KArg::Ptr(gw.norm_w.addr()),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(GDN_V_HEADS)?),
                KArg::I32(to_i32(GDN_QKVZ_DIM)?),
                KArg::F32(GEMMA_EPS),
                KArg::F32(SCALE_GDN),
                KArg::Ptr(self.ps.gdn_out_addr()),
            ],
        )?;
        list.barrier()?;

        let rows_c = count.min(3);
        let src_off = (count - rows_c) * GDN_QKVZ_DIM * 2;
        self.kt.launch(
            list,
            "niq_ring_write",
            u32::try_from(ceil_div(rows_c * GDN_QKV_DIM, 64))
                .map_err(|_| EngineError::new("GDN ring grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.qkvz_offset(src_off)),
                KArg::Ptr(cs_addr),
                KArg::I32(to_i32(start_pos + count - rows_c)?),
                KArg::I32(to_i32(rows_c)?),
                KArg::I32(to_i32(GDN_QKV_DIM)?),
                KArg::I32(to_i32(GDN_QKVZ_DIM)?),
                KArg::I32(3),
            ],
        )?;
        list.barrier()?;

        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.gdn_out_addr(),
            gw.w_out.addr(),
            self.ps.block_out.addr(),
            m_pad,
            HIDDEN,
            GDN_V_HEADS * GDN_D,
        )
        .map_err(EngineError::from)
    }
}
