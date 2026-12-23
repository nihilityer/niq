//! QSA 稀疏注意力层前向（decode L0 内核与 prefill XMX SDPA）。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::model::qsa_index;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

impl Qwen4Model {
    pub(crate) fn qsa_decode(
        &self,
        list: &ZeList,
        layer: usize,
        pos: usize,
        ctrl_addr: usize,
    ) -> Result<(), EngineError> {
        let qw = self.weights.layers[layer]
            .qsa
            .as_ref()
            .ok_or_else(|| EngineError::new("QSA 层权重缺失"))?;
        let qk = &self.qsa_kv[qsa_index(layer)];
        let theta = self.cfg.rope_theta;
        let eps = self.cfg.rms_eps;

        ops::gemv(
            list,
            &self.kt,
            qw.w_qkv.addr(),
            self.ds.x.addr(),
            self.ds.full_qkv.addr(),
            QSA_QKV_ROWS,
            HIDDEN,
            1,
        )?;
        ops::gemv(
            list,
            &self.kt,
            qw.w_idx.addr(),
            self.ds.x.addr(),
            self.ds.iqk.addr(),
            IDX_ROWS,
            HIDDEN,
            1,
        )?;

        list.barrier()?;
        self.kt.launch(
            list,
            "qsa_prep_ck",
            1,
            &[
                KArg::Ptr(self.ds.iqk.addr()),
                KArg::Ptr(qw.idx_q_norm.addr()),
                KArg::Ptr(qw.idx_k_norm.addr()),
                KArg::Ptr(qk.ik.addr()),
                KArg::Ptr(qk.ck.addr()),
                KArg::Ptr(self.ds.iq.addr()),
                KArg::Ptr(ctrl_addr),
                KArg::I32(1),
                KArg::F32(theta),
                KArg::I32(0),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "qgkv_ext_bf16",
            18,
            &[
                KArg::Ptr(self.ds.full_qkv.addr()),
                KArg::Ptr(qw.q_norm.addr()),
                KArg::Ptr(qw.k_norm.addr()),
                KArg::Ptr(self.ds.q.addr()),
                KArg::Ptr(self.ds.z.addr()),
                KArg::Ptr(qk.k.addr()),
                KArg::Ptr(qk.v.addr()),
                KArg::Ptr(ctrl_addr),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(QSA_HEAD_DIM)?),
                KArg::I32(to_i32(QSA_ROPE_DIM)?),
                KArg::I32(to_i32(self.kv_stride)?),
                KArg::F32(theta),
                KArg::F32(eps),
            ],
        )?;
        list.barrier()?;

        let n_complete = (pos + 1) / BLOCK_SIZE;
        let sparse = n_complete > self.block_topk;
        let (ab_ptr, ab_stride) = if sparse {
            self.kt.launch(
                list,
                "qsa_score_hist",
                64,
                &[
                    KArg::Ptr(self.ds.iq.addr()),
                    KArg::Ptr(qk.ck.addr()),
                    KArg::Ptr(self.ds.scores.addr()),
                    KArg::Ptr(self.ds.wg_hist.addr()),
                    KArg::Ptr(ctrl_addr),
                    KArg::I32(1),
                    KArg::I32(to_i32(SCORE_STRIDE)?),
                    KArg::I32(to_i32(self.block_topk)?),
                    KArg::I32(64),
                ],
            )?;
            list.barrier()?;
            self.kt.launch(
                list,
                "qsa_sel_topk",
                1,
                &[
                    KArg::Ptr(self.ds.scores.addr()),
                    KArg::Ptr(self.ds.wg_hist.addr()),
                    KArg::Ptr(self.ds.ab.addr()),
                    KArg::Ptr(ctrl_addr),
                    KArg::I32(to_i32(SCORE_STRIDE)?),
                    KArg::I32(to_i32(self.block_topk)?),
                    KArg::I32(64),
                ],
            )?;
            list.barrier()?;
            (self.ds.ab.addr(), BLOCK_TOPK + 4)
        } else {
            (0, 0)
        };

        self.kt.launch(
            list,
            "qsa_sdpa_p1",
            u32::try_from(QSA_KV_HEADS * SDPA_SPLIT)
                .map_err(|_| EngineError::new("SDPA grid 溢出"))?,
            &[
                KArg::Ptr(self.ds.q.addr()),
                KArg::Ptr(qk.k.addr()),
                KArg::Ptr(qk.v.addr()),
                KArg::Ptr(self.ds.partials.addr()),
                KArg::Ptr(ab_ptr),
                KArg::Ptr(0),
                KArg::Ptr(ctrl_addr),
                KArg::I32(1),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(self.kv_stride)?),
                KArg::I32(to_i32(SDPA_SPLIT)?),
                KArg::I32(0),
                KArg::I32(to_i32(self.block_topk)?),
                KArg::I32(to_i32(ab_stride)?),
                KArg::I32(-1),
                KArg::F32(0.0625),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "qsa_sdpa_merge",
            u32::try_from(QSA_Q_HEADS).map_err(|_| EngineError::new("merge grid 溢出"))?,
            &[
                KArg::Ptr(self.ds.partials.addr()),
                KArg::Ptr(self.ds.z.addr()),
                KArg::Ptr(self.ds.attn_out.addr()),
                KArg::I32(1),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(SDPA_SPLIT)?),
            ],
        )?;
        list.barrier()?;

        ops::gemv(
            list,
            &self.kt,
            qw.w_o.addr(),
            self.ds.attn_out.addr(),
            self.ds.block_out.addr(),
            HIDDEN,
            QSA_Q_DIM,
            1,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn qsa_prefill(
        &self,
        list: &ZeList,
        layer: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
        pos3_addr: usize,
    ) -> Result<(), EngineError> {
        let qw = self.weights.layers[layer]
            .qsa
            .as_ref()
            .ok_or_else(|| EngineError::new("QSA 层权重缺失"))?;
        let qk = &self.qsa_kv[qsa_index(layer)];
        let theta = self.cfg.rope_theta;
        let eps = self.cfg.rms_eps;

        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            qw.w_qkv.addr(),
            self.ps.full_qkv_addr(),
            m_pad,
            QSA_QKV_ROWS,
            HIDDEN,
        )?;
        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            qw.w_idx.addr(),
            self.ps.idx_qk_addr(),
            m_pad,
            IDX_N_PAD,
            HIDDEN,
        )?;

        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_pre_prep",
            u32::try_from(count * (QSA_Q_HEADS + QSA_KV_HEADS))
                .map_err(|_| EngineError::new("QSA prep grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.full_qkv_addr()),
                KArg::Ptr(qw.q_norm.addr()),
                KArg::Ptr(qw.k_norm.addr()),
                KArg::Ptr(self.ps.q_addr()),
                KArg::Ptr(self.ps.gate_z_addr()),
                KArg::Ptr(qk.k.addr()),
                KArg::Ptr(qk.v.addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(QSA_HEAD_DIM)?),
                KArg::I32(to_i32(QSA_ROPE_DIM)?),
                KArg::I32(to_i32(self.kv_stride)?),
                KArg::F32(theta),
                KArg::F32(eps),
                KArg::I32(to_i32(QSA_QKV_ROWS)?),
                KArg::Ptr(pos3_addr),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_idx_pre",
            u32::try_from(count).map_err(|_| EngineError::new("indexer prep grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.idx_qk_addr()),
                KArg::Ptr(qw.idx_q_norm.addr()),
                KArg::Ptr(qw.idx_k_norm.addr()),
                KArg::Ptr(qk.ik.addr()),
                KArg::Ptr(qk.ck.addr()),
                KArg::Ptr(self.ps.idx_q_addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(IDX_N_PAD)?),
                KArg::F32(theta),
                KArg::I32(0),
                KArg::Ptr(pos3_addr),
            ],
        )?;
        list.barrier()?;

        let max_blocks = (start_pos + count) / BLOCK_SIZE;
        let gpr = ceil_div(max_blocks, 8).clamp(1, 32);
        self.kt.launch(
            list,
            "niq_qsa_bscore",
            u32::try_from(count * gpr).map_err(|_| EngineError::new("QSA 块打分 grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.idx_q_addr()),
                KArg::Ptr(qk.ck.addr()),
                KArg::Ptr(self.ps.scores_addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(SCORE_STRIDE)?),
                KArg::I32(to_i32(gpr)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_topk",
            u32::try_from(count).map_err(|_| EngineError::new("QSA topk grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.scores_addr()),
                KArg::Ptr(self.ps.ab_blocks_addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(SCORE_STRIDE)?),
                KArg::I32(to_i32(BLOCK_TOPK + 4)?),
                KArg::I32(to_i32(self.block_topk)?),
            ],
        )?;
        list.barrier()?;

        self.kt.launch(
            list,
            "sdpa_pre_qsa_g8",
            u32::try_from(count * (QSA_Q_HEADS / 8))
                .map_err(|_| EngineError::new("QSA prefill SDPA grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.q_addr()),
                KArg::Ptr(qk.k.addr()),
                KArg::Ptr(qk.v.addr()),
                KArg::Ptr(0),
                KArg::Ptr(0),
                KArg::Ptr(self.ps.gate_z_addr()),
                KArg::Ptr(self.ps.attn_out_addr()),
                KArg::Ptr(self.ps.ab_blocks_addr()),
                KArg::Ptr(0),
                KArg::I32(to_i32(BLOCK_TOPK + 4)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(self.kv_stride)?),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(self.block_topk)?),
                KArg::F32(0.0625),
            ],
        )?;
        list.barrier()?;

        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.attn_out_addr(),
            qw.w_o.addr(),
            self.ps.block_out.addr(),
            m_pad,
            HIDDEN,
            QSA_Q_DIM,
        )
        .map_err(EngineError::from)
    }
}
