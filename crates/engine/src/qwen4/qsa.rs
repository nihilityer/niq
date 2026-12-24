//! QSA 稀疏注意力层前向（分页池 KV/indexer 与物理块表 SDPA）。

use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::model::qsa_index;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

impl Qwen4Model {
    pub(crate) fn qsa_decode_row_record(
        &self,
        list: &ZeList,
        layer: usize,
        row: usize,
        sparse: bool,
    ) -> Result<(), EngineError> {
        let qw = self.weights.layers[layer]
            .qsa
            .as_ref()
            .ok_or_else(|| EngineError::new("QSA 层权重缺失"))?;
        let qi = qsa_index(layer);
        let k_pool = self.kv_pool.k_addr(qi);
        let v_pool = self.kv_pool.v_addr(qi);
        let ik_pool = self.kv_pool.ik_addr(qi);
        let ck_pool = self.kv_pool.ck_addr(qi);
        let pool_tokens = self.kv_pool.pool_tokens;
        let theta = self.cfg.rope_theta;
        let eps = self.cfg.rms_eps;

        let full_qkv_row = self.bs.full_qkv.offset_addr(row * QSA_QKV_ROWS * 2);
        let q_row = self.bs.q.offset_addr(row * QSA_Q_DIM * 2);
        let z_row = self.bs.z.offset_addr(row * QSA_Q_DIM * 2);
        let idx_qk_row = self.bs.idx_qk.offset_addr(row * IDX_ROWS * 2);
        let iq_row = self.bs.iq.offset_addr(row * IDX_Q_DIM * 2);
        let attn_out_row = self.bs.attn_out.offset_addr(row * QSA_Q_DIM * 2);
        let partials_row = self
            .bs
            .partials
            .offset_addr(row * QSA_Q_HEADS * SDPA_SPLIT * PART_STRIDE * 4);
        let scores_row = self.bs.scores.offset_addr(row * SCORE_STRIDE * 4);
        let wg_hist_row = self.bs.wg_hist.offset_addr(row * 64 * 256 * 2);
        let ab_log_row = self.bs.ab_log.offset_addr(row * (BLOCK_TOPK + 4) * 4);
        let ab_phys_row = self.bs.ab_phys.offset_addr(row * (BLOCK_TOPK + 4) * 4);
        let ctrl = self.d_ctrl.offset_addr(row * 64);
        let ptable = self.kv_pool.ptable_row_addr(row);

        self.kt.launch(
            list,
            "niq_qsa_pre_prep",
            to_u32(QSA_Q_HEADS + QSA_KV_HEADS, "QSA prep grid 溢出")?,
            &[
                KArg::Ptr(full_qkv_row),
                KArg::Ptr(qw.q_norm.addr()),
                KArg::Ptr(qw.k_norm.addr()),
                KArg::Ptr(q_row),
                KArg::Ptr(z_row),
                KArg::Ptr(k_pool),
                KArg::Ptr(v_pool),
                KArg::Ptr(ctrl),
                KArg::Ptr(0),
                KArg::Ptr(ptable),
                KArg::I32(1),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(QSA_HEAD_DIM)?),
                KArg::I32(to_i32(QSA_ROPE_DIM)?),
                KArg::I32(to_i32(pool_tokens)?),
                KArg::I32(to_i32(QSA_QKV_ROWS)?),
                KArg::F32(theta),
                KArg::F32(eps),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_idx_pre",
            1,
            &[
                KArg::Ptr(idx_qk_row),
                KArg::Ptr(qw.idx_q_norm.addr()),
                KArg::Ptr(qw.idx_k_norm.addr()),
                KArg::Ptr(ik_pool),
                KArg::Ptr(ck_pool),
                KArg::Ptr(iq_row),
                KArg::Ptr(ctrl),
                KArg::Ptr(ptable),
                KArg::Ptr(0),
                KArg::I32(1),
                KArg::I32(to_i32(IDX_ROWS)?),
                KArg::F32(theta),
            ],
        )?;
        list.barrier()?;

        if sparse {
            self.kt.launch(
                list,
                "niq_qsa_score_paged",
                64,
                &[
                    KArg::Ptr(iq_row),
                    KArg::Ptr(ck_pool),
                    KArg::Ptr(scores_row),
                    KArg::Ptr(wg_hist_row),
                    KArg::Ptr(ctrl),
                    KArg::Ptr(ptable),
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
                    KArg::Ptr(scores_row),
                    KArg::Ptr(wg_hist_row),
                    KArg::Ptr(ab_log_row),
                    KArg::Ptr(ctrl),
                    KArg::I32(to_i32(SCORE_STRIDE)?),
                    KArg::I32(to_i32(self.block_topk)?),
                    KArg::I32(64),
                ],
            )?;
            list.barrier()?;
        }

        self.kt.launch(
            list,
            "niq_qsa_decode_map",
            1,
            &[
                KArg::Ptr(if sparse { ab_log_row } else { 0 }),
                KArg::Ptr(ptable),
                KArg::Ptr(ctrl),
                KArg::Ptr(ab_phys_row),
                KArg::I32(to_i32(self.block_topk)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "qsa_sdpa_p1",
            to_u32(QSA_KV_HEADS * SDPA_SPLIT, "SDPA grid 溢出")?,
            &[
                KArg::Ptr(q_row),
                KArg::Ptr(k_pool),
                KArg::Ptr(v_pool),
                KArg::Ptr(partials_row),
                KArg::Ptr(ab_phys_row),
                KArg::Ptr(0),
                KArg::Ptr(ctrl),
                KArg::I32(1),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(pool_tokens)?),
                KArg::I32(to_i32(SDPA_SPLIT)?),
                KArg::I32(0),
                KArg::I32(to_i32(self.block_topk)?),
                KArg::I32(to_i32(BLOCK_TOPK + 4)?),
                KArg::I32(-1),
                KArg::F32(0.0625),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "qsa_sdpa_merge",
            to_u32(QSA_Q_HEADS, "merge grid 溢出")?,
            &[
                KArg::Ptr(partials_row),
                KArg::Ptr(z_row),
                KArg::Ptr(attn_out_row),
                KArg::I32(1),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(SDPA_SPLIT)?),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }

    #[allow(clippy::too_many_arguments, reason = "分页 QSA 缓冲与控制指针")]
    pub(crate) fn qsa_prefill(
        &self,
        list: &ZeList,
        layer: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
        ctrl_addr: usize,
        ptable_addr: usize,
        pos3_addr: usize,
    ) -> Result<(), EngineError> {
        let qw = self.weights.layers[layer]
            .qsa
            .as_ref()
            .ok_or_else(|| EngineError::new("QSA 层权重缺失"))?;
        let qi = qsa_index(layer);
        let k_pool = self.kv_pool.k_addr(qi);
        let v_pool = self.kv_pool.v_addr(qi);
        let ik_pool = self.kv_pool.ik_addr(qi);
        let ck_pool = self.kv_pool.ck_addr(qi);
        let pool_tokens = self.kv_pool.pool_tokens;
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
            to_u32(count * (QSA_Q_HEADS + QSA_KV_HEADS), "QSA prep grid 溢出")?,
            &[
                KArg::Ptr(self.ps.full_qkv_addr()),
                KArg::Ptr(qw.q_norm.addr()),
                KArg::Ptr(qw.k_norm.addr()),
                KArg::Ptr(self.ps.q_addr()),
                KArg::Ptr(self.ps.gate_z_addr()),
                KArg::Ptr(k_pool),
                KArg::Ptr(v_pool),
                KArg::Ptr(ctrl_addr),
                KArg::Ptr(pos3_addr),
                KArg::Ptr(ptable_addr),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(QSA_HEAD_DIM)?),
                KArg::I32(to_i32(QSA_ROPE_DIM)?),
                KArg::I32(to_i32(pool_tokens)?),
                KArg::I32(to_i32(QSA_QKV_ROWS)?),
                KArg::F32(theta),
                KArg::F32(eps),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_idx_pre",
            to_u32(count, "indexer prep grid 溢出")?,
            &[
                KArg::Ptr(self.ps.idx_qk_addr()),
                KArg::Ptr(qw.idx_q_norm.addr()),
                KArg::Ptr(qw.idx_k_norm.addr()),
                KArg::Ptr(ik_pool),
                KArg::Ptr(ck_pool),
                KArg::Ptr(self.ps.idx_q_addr()),
                KArg::Ptr(ctrl_addr),
                KArg::Ptr(ptable_addr),
                KArg::Ptr(pos3_addr),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(IDX_N_PAD)?),
                KArg::F32(theta),
            ],
        )?;
        list.barrier()?;

        let max_blocks = (start_pos + count) / BLOCK_SIZE;
        let gpr = ceil_div(max_blocks, 8).clamp(1, 32);
        self.kt.launch(
            list,
            "niq_qsa_bscore",
            to_u32(count * gpr, "QSA 块打分 grid 溢出")?,
            &[
                KArg::Ptr(self.ps.idx_q_addr()),
                KArg::Ptr(ck_pool),
                KArg::Ptr(self.ps.scores_addr()),
                KArg::Ptr(ptable_addr),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(SCORE_STRIDE)?),
                KArg::I32(to_i32(gpr)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_qsa_topk",
            to_u32(count, "QSA topk grid 溢出")?,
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
            "niq_qsa_pre_map",
            to_u32(count, "QSA 块映射 grid 溢出")?,
            &[
                KArg::Ptr(self.ps.ab_blocks_addr()),
                KArg::Ptr(ptable_addr),
                KArg::Ptr(self.ps.ab_phys.addr()),
                KArg::Ptr(self.ps.valid_counts.addr()),
                KArg::Ptr(self.ps.tail_phys_base.addr()),
                KArg::I32(to_i32(start_pos)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(self.block_topk)?),
                KArg::I32(to_i32(BLOCK_TOPK + 4)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_sdpa_pre_paged",
            to_u32(count * (QSA_Q_HEADS / 8), "QSA prefill SDPA grid 溢出")?,
            &[
                KArg::Ptr(self.ps.q_addr()),
                KArg::Ptr(k_pool),
                KArg::Ptr(v_pool),
                KArg::Ptr(self.ps.gate_z_addr()),
                KArg::Ptr(self.ps.attn_out_addr()),
                KArg::Ptr(self.ps.ab_phys.addr()),
                KArg::Ptr(self.ps.valid_counts.addr()),
                KArg::Ptr(self.ps.tail_phys_base.addr()),
                KArg::I32(to_i32(BLOCK_TOPK + 4)?),
                KArg::I32(to_i32(count)?),
                KArg::I32(to_i32(QSA_Q_HEADS)?),
                KArg::I32(to_i32(QSA_KV_HEADS)?),
                KArg::I32(to_i32(pool_tokens)?),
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
