//! Decode 批 MoE（多行路由/共享专家 GEMV 与按行 INT6 路由专家 GEMV）。

use nihility_iq_kernels::qwen4::ops;
use nihility_iq_ze::{KArg, ZeList};

use crate::error::EngineError;

use super::Qwen4Model;
use super::types::*;

impl Qwen4Model {
    fn shared_decode_batch(
        &self,
        list: &ZeList,
        layer: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        let moe = &self.weights.layers[layer].moe;
        ops::gemv(
            list,
            &self.kt,
            moe.s_gu.addr(),
            self.bs.x.addr(),
            self.bs.sgu.addr(),
            2 * MOE_INTER,
            HIDDEN,
            rows,
        )?;
        self.kt.launch(
            list,
            "niq_swiglu",
            to_u32(ceil_div(rows * MOE_INTER, 64), "swiglu grid 溢出")?,
            &[
                KArg::Ptr(self.bs.sgu.addr()),
                KArg::Ptr(self.bs.sh.addr()),
                KArg::I32(to_i32(rows * MOE_INTER)?),
                KArg::I32(to_i32(MOE_INTER)?),
            ],
        )?;
        list.barrier()?;
        ops::gemv(
            list,
            &self.kt,
            moe.s_down.addr(),
            self.bs.sh.addr(),
            self.bs.sout.addr(),
            HIDDEN,
            MOE_INTER,
            rows,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn moe_front_batch(
        &self,
        list: &ZeList,
        layer: usize,
        rows: usize,
        h_rids_ptr: usize,
        h_rw_ptr: usize,
    ) -> Result<(), EngineError> {
        if !(1..=MAX_BATCH_LIMIT).contains(&rows) {
            return Err(EngineError::new("MoE 批行数超出 1..4"));
        }
        let moe = &self.weights.layers[layer].moe;
        list.barrier()?;
        self.kt.launch(
            list,
            &format!("moe_front_r{rows}"),
            129,
            &[
                KArg::Ptr(moe.w_router.addr()),
                KArg::Ptr(moe.w_sgate.addr()),
                KArg::Ptr(self.bs.x.addr()),
                KArg::Ptr(self.bs.router_scores.addr()),
                KArg::Ptr(self.bs.sg.addr()),
                KArg::Ptr(0),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::I32(to_i32(N_EXPERTS)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "router_topk256",
            to_u32(rows, "router grid 溢出")?,
            &[
                KArg::Ptr(self.bs.router_scores.addr()),
                KArg::Ptr(h_rids_ptr),
                KArg::Ptr(h_rw_ptr),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(1),
                KArg::Ptr(self.bs.moe_ids.addr()),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }

    #[allow(clippy::too_many_arguments, reason = "MoE 批路由缓冲参数")]
    pub(crate) fn moe_routed_batch(
        &self,
        list: &ZeList,
        layer: usize,
        rows: usize,
        h_rw_layer_ptr: usize,
    ) -> Result<(), EngineError> {
        self.shared_decode_batch(list, layer, rows)?;
        let descs_dev = self.ecache.descs_dev.addr();
        let lmap = self.ecache.slot_map_addr() + layer * N_EXPERTS * 4;

        list.barrier()?;
        for r in 0..rows {
            self.kt.launch(
                list,
                "niq_moe_gu_int6",
                to_u32(ceil_div(TOP_K * MOE_INTER, 4), "moe gu grid 溢出")?,
                &[
                    KArg::Ptr(descs_dev),
                    KArg::Ptr(lmap),
                    KArg::Ptr(self.bs.moe_ids.offset_addr(r * TOP_K * 4)),
                    KArg::Ptr(self.bs.x.offset_addr(r * HIDDEN * 2)),
                    KArg::Ptr(self.bs.moe_h.offset_addr(r * TOP_K * MOE_INTER * 2)),
                    KArg::I32(to_i32(TOP_K)?),
                    KArg::I32(to_i32(MOE_INTER)?),
                    KArg::I32(to_i32(HIDDEN)?),
                ],
            )?;
        }
        list.barrier()?;
        for r in 0..rows {
            self.kt.launch(
                list,
                "niq_moe_down_int6",
                to_u32(ceil_div(TOP_K * HIDDEN, 4), "moe dn grid 溢出")?,
                &[
                    KArg::Ptr(descs_dev),
                    KArg::Ptr(lmap),
                    KArg::Ptr(self.bs.moe_ids.offset_addr(r * TOP_K * 4)),
                    KArg::Ptr(self.bs.moe_h.offset_addr(r * TOP_K * MOE_INTER * 2)),
                    KArg::Ptr(self.bs.down_acc.offset_addr(r * TOP_K * HIDDEN * 4)),
                    KArg::I32(to_i32(TOP_K)?),
                    KArg::I32(to_i32(HIDDEN)?),
                    KArg::I32(to_i32(MOE_INTER)?),
                ],
            )?;
        }
        list.barrier()?;
        for r in 0..rows {
            self.kt.launch(
                list,
                "moe_accum",
                8,
                &[
                    KArg::Ptr(self.bs.down_acc.offset_addr(r * TOP_K * HIDDEN * 4)),
                    KArg::Ptr(0),
                    KArg::Ptr(0),
                    KArg::Ptr(h_rw_layer_ptr + r * TOP_K * 4),
                    KArg::Ptr(self.bs.sout.offset_addr(r * HIDDEN * 2)),
                    KArg::Ptr(self.bs.sg.offset_addr(r * 2)),
                    KArg::Ptr(self.bs.moe_out.offset_addr(r * HIDDEN * 2)),
                    KArg::I32(to_i32(TOP_K)?),
                    KArg::I32(to_i32(HIDDEN)?),
                ],
            )?;
        }
        list.barrier().map_err(EngineError::from)
    }
}
