//! Decode 预录路由专家计算（INT6 group-64 融合 GEMV 与共享专家 GEMV）。

use nihility_iq_kernels::qwen4::ops;
use nihility_iq_ze::{KArg, ZeList};

use crate::error::EngineError;

use super::Qwen4Model;
use super::types::*;

impl Qwen4Model {
    fn shared_decode(&self, list: &ZeList, layer: usize) -> Result<(), EngineError> {
        let moe = &self.weights.layers[layer].moe;
        ops::gemv(
            list,
            &self.kt,
            moe.s_gu.addr(),
            self.ds.x.addr(),
            self.ds.sgu.addr(),
            2 * MOE_INTER,
            HIDDEN,
            1,
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_swiglu",
            to_u32(ceil_div(MOE_INTER, 64), "swiglu grid 溢出")?,
            &[
                KArg::Ptr(self.ds.sgu.addr()),
                KArg::Ptr(self.ds.sh.addr()),
                KArg::I32(to_i32(MOE_INTER)?),
                KArg::I32(to_i32(MOE_INTER)?),
            ],
        )?;
        list.barrier()?;
        ops::gemv(
            list,
            &self.kt,
            moe.s_down.addr(),
            self.ds.sh.addr(),
            self.ds.sout.addr(),
            HIDDEN,
            MOE_INTER,
            1,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn moe_front_record(
        &self,
        list: &ZeList,
        layer: usize,
        h_rids_ptr: usize,
        h_rw_ptr: usize,
    ) -> Result<(), EngineError> {
        let moe = &self.weights.layers[layer].moe;
        list.barrier()?;
        self.kt.launch(
            list,
            "moe_front_r1",
            129,
            &[
                KArg::Ptr(moe.w_router.addr()),
                KArg::Ptr(moe.w_sgate.addr()),
                KArg::Ptr(self.ds.x.addr()),
                KArg::Ptr(self.ds.router_scores.addr()),
                KArg::Ptr(self.ds.sg.addr()),
                KArg::Ptr(0),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::I32(to_i32(N_EXPERTS)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "router_topk256",
            1,
            &[
                KArg::Ptr(self.ds.router_scores.addr()),
                KArg::Ptr(h_rids_ptr),
                KArg::Ptr(h_rw_ptr),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(1),
                KArg::Ptr(self.ds.moe_ids.addr()),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }

    pub(crate) fn moe_routed_record(
        &self,
        list: &ZeList,
        layer: usize,
        h_rw_ptr: usize,
    ) -> Result<(), EngineError> {
        self.shared_decode(list, layer)?;
        let descs_dev = self.ecache.descs_dev.addr();
        let lmap = self.ecache.slot_map_addr() + layer * N_EXPERTS * 4;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_moe_gu_int6",
            to_u32(ceil_div(TOP_K * MOE_INTER, 4), "moe gu grid 溢出")?,
            &[
                KArg::Ptr(descs_dev),
                KArg::Ptr(lmap),
                KArg::Ptr(self.ds.moe_ids.addr()),
                KArg::Ptr(self.ds.x.addr()),
                KArg::Ptr(self.ds.moe_h.addr()),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(to_i32(MOE_INTER)?),
                KArg::I32(to_i32(HIDDEN)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_moe_down_int6",
            to_u32(ceil_div(TOP_K * HIDDEN, 4), "moe dn grid 溢出")?,
            &[
                KArg::Ptr(descs_dev),
                KArg::Ptr(lmap),
                KArg::Ptr(self.ds.moe_ids.addr()),
                KArg::Ptr(self.ds.moe_h.addr()),
                KArg::Ptr(self.ds.down_acc.addr()),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::I32(to_i32(MOE_INTER)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "moe_accum",
            8,
            &[
                KArg::Ptr(self.ds.down_acc.addr()),
                KArg::Ptr(0),
                KArg::Ptr(0),
                KArg::Ptr(h_rw_ptr),
                KArg::Ptr(self.ds.sout.addr()),
                KArg::Ptr(self.ds.sg.addr()),
                KArg::Ptr(self.ds.moe_y.addr()),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(to_i32(HIDDEN)?),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }
}
