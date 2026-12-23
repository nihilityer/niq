//! `MoE` 前向（decode 预录路由专家 GEMM 与 prefill 紧凑活跃专家 XMX 分组 GEMM）。

use super::scratch::moe_plan_layout;
use crate::error::EngineError;
use nihility_iq_ze::{KArg, ZeList};

use super::Qwen4Model;
use super::types::*;
use nihility_iq_kernels::qwen4::ops;

fn i32_at(bytes: &mut [u8], byte_off: usize, val: i32) -> Result<(), EngineError> {
    let dst = bytes
        .get_mut(byte_off..byte_off + 4)
        .ok_or_else(|| EngineError::new("计划缓冲写入越界"))?;
    dst.copy_from_slice(&val.to_le_bytes());
    Ok(())
}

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
            u32::try_from(ceil_div(MOE_INTER, 64))
                .map_err(|_| EngineError::new("swiglu grid 溢出"))?,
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
        let gu_qmap = self.estore.meta[layer].gu_qmap.addr();
        let dn_qmap = self.estore.meta[layer].dn_qmap.addr();
        list.barrier()?;
        self.kt.launch(
            list,
            "moe_gu_routed",
            u32::try_from(ceil_div(TOP_K * MOE_INTER, 32))
                .map_err(|_| EngineError::new("moe gu grid 溢出"))?,
            &[
                KArg::Ptr(descs_dev),
                KArg::Ptr(lmap),
                KArg::Ptr(self.ds.moe_ids.addr()),
                KArg::Ptr(gu_qmap),
                KArg::Ptr(self.ds.x.addr()),
                KArg::Ptr(self.ds.moe_h.addr()),
                KArg::I32(1),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(to_i32(HIDDEN)?),
                KArg::I32(to_i32(MOE_INTER)?),
            ],
        )?;
        list.barrier()?;
        self.kt.launch(
            list,
            "moe_down_routed",
            u32::try_from(ceil_div(TOP_K * (HIDDEN / 4), 32))
                .map_err(|_| EngineError::new("moe dn grid 溢出"))?,
            &[
                KArg::Ptr(descs_dev),
                KArg::Ptr(lmap),
                KArg::Ptr(self.ds.moe_ids.addr()),
                KArg::Ptr(dn_qmap),
                KArg::Ptr(self.ds.moe_h.addr()),
                KArg::Ptr(self.ds.down_acc.addr()),
                KArg::I32(1),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(to_i32(MOE_INTER)?),
                KArg::I32(to_i32(HIDDEN)?),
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

    fn shared_prefill(
        &self,
        list: &ZeList,
        layer: usize,
        count: usize,
        m_pad: usize,
    ) -> Result<(), EngineError> {
        let moe = &self.weights.layers[layer].moe;
        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            moe.s_gu.addr(),
            self.ps.sgu.addr(),
            m_pad,
            2 * MOE_INTER,
            HIDDEN,
        )?;
        self.kt.launch(
            list,
            "niq_swiglu",
            u32::try_from(ceil_div(count * MOE_INTER, 64))
                .map_err(|_| EngineError::new("swiglu grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.sgu.addr()),
                KArg::Ptr(self.ps.sh.addr()),
                KArg::I32(to_i32(count * MOE_INTER)?),
                KArg::I32(to_i32(MOE_INTER)?),
            ],
        )?;
        list.barrier()?;
        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.sh.addr(),
            moe.s_down.addr(),
            self.ps.sout.addr(),
            m_pad,
            HIDDEN,
            MOE_INTER,
        )?;
        ops::gemm_nt(
            list,
            &self.kt,
            self.ps.x.addr(),
            moe.w_sgate.addr(),
            self.ps.sg_raw.addr(),
            m_pad,
            256,
            HIDDEN,
        )
        .map_err(EngineError::from)
    }

    fn dequant_wave(
        &self,
        list: &ZeList,
        b0: usize,
        b_cnt: usize,
        down: bool,
        out: usize,
    ) -> Result<(), EngineError> {
        let (n, k) = if down {
            (HIDDEN, MOE_INTER)
        } else {
            (2 * MOE_INTER, HIDDEN)
        };
        let layout = moe_plan_layout(self.ps.cap);
        let desc_off = if down {
            layout.dn_desc_off
        } else {
            layout.gu_desc_off
        };
        let desc_addr = self
            .ps
            .plan_dev
            .offset_addr(desc_off + b0 * std::mem::size_of::<NiqNf4UnpackSlot>());
        let items = b_cnt * n * (k / 8);
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_dequant_nf4",
            u32::try_from(ceil_div(items, 64))
                .map_err(|_| EngineError::new("dequant grid 溢出"))?,
            &[
                KArg::Ptr(desc_addr),
                KArg::I32(to_i32(b_cnt)?),
                KArg::I32(to_i32(n)?),
                KArg::I32(to_i32(k)?),
                KArg::Ptr(out),
            ],
        )?;
        list.barrier().map_err(EngineError::from)
    }

    pub(crate) fn moe_prefill(
        &mut self,
        layer: usize,
        count: usize,
        m_pad: usize,
    ) -> Result<(), EngineError> {
        let router_w = self.weights.layers[layer].moe.w_router.addr();
        ops::gemm_nt(
            &self.imm,
            &self.kt,
            self.ps.x.addr(),
            router_w,
            self.ps.router_scores.addr(),
            ceil_div(count, 128) * 128,
            N_EXPERTS,
            HIDDEN,
        )?;
        self.imm.barrier()?;
        self.kt.launch(
            &self.imm,
            "router_topk256",
            u32::try_from(count).map_err(|_| EngineError::new("router topk grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.router_scores.addr()),
                KArg::Ptr(self.ps.rids_host.addr()),
                KArg::Ptr(self.ps.rw_host.addr()),
                KArg::I32(to_i32(TOP_K)?),
                KArg::I32(1),
                KArg::Ptr(self.ps.plan_dev.addr()),
            ],
        )?;
        self.imm.barrier()?;
        self.imm.exec_sync()?;

        let ids = self.ps.rids_host.slice::<i32>()?;
        let rw = self.ps.rw_host.slice::<f32>()?;
        let total_rows = count * TOP_K;
        let mut counts = [0usize; N_EXPERTS];
        for &e in ids.iter().take(total_rows) {
            let eu = usize::try_from(e).map_err(|_| EngineError::new("路由专家 ID 为负"))?;
            if eu >= N_EXPERTS {
                return Err(EngineError::new("路由专家 ID 越界"));
            }
            counts[eu] += 1;
        }
        let mut active = Vec::with_capacity(N_EXPERTS);
        let mut expert_b = [usize::MAX; N_EXPERTS];
        for (e, &c) in counts.iter().enumerate() {
            if c > 0 {
                expert_b[e] = active.len();
                active.push(e);
            }
        }
        let b_total = active.len();
        let mut starts = Vec::with_capacity(b_total + 1);
        starts.push(0usize);
        for &e in &active {
            let last = *starts.last().unwrap_or(&0);
            starts.push(last + counts[e]);
        }
        let mut cursor = starts.clone();

        let layout = moe_plan_layout(self.ps.cap);
        let num_waves = b_total.div_ceil(MOE_WAVE_B);

        let slab_arena_base = self.ps.slab_arena_addr();
        {
            let plan = self.ps.plan_host.slice_mut::<u8>()?;
            for (b, &e) in active.iter().enumerate() {
                let local_slot = b % MOE_WAVE_B;
                let slab_base = match self.ecache.resident_slab_addr(layer, e) {
                    Some(addr) => addr,
                    None => slab_arena_base + local_slot * EXPERT_SLOT_BYTES,
                };
                let m = &self.estore.meta[layer];
                let gu_desc = NiqNf4UnpackSlot {
                    packed: u64::try_from(slab_base)
                        .map_err(|_| EngineError::new("slab 地址转换失败"))?,
                    codes: u64::try_from(slab_base + GU_CODES_OFF)
                        .map_err(|_| EngineError::new("slab 地址转换失败"))?,
                    nabs: u64::try_from(m.gu_nabs.offset_addr(e * 128 * 4))
                        .map_err(|_| EngineError::new("nabs 地址转换失败"))?,
                    qmap: u64::try_from(m.gu_qmap.addr())
                        .map_err(|_| EngineError::new("qmap 地址转换失败"))?,
                    offset: m.gu_off,
                    pad: 0,
                };
                let dn_desc = NiqNf4UnpackSlot {
                    packed: u64::try_from(slab_base + DN_PACKED_OFF)
                        .map_err(|_| EngineError::new("slab 地址转换失败"))?,
                    codes: u64::try_from(slab_base + DN_CODES_OFF)
                        .map_err(|_| EngineError::new("slab 地址转换失败"))?,
                    nabs: u64::try_from(m.dn_nabs.offset_addr(e * 64 * 4))
                        .map_err(|_| EngineError::new("nabs 地址转换失败"))?,
                    qmap: u64::try_from(m.dn_qmap.addr())
                        .map_err(|_| EngineError::new("qmap 地址转换失败"))?,
                    offset: m.dn_off,
                    pad: 0,
                };
                let gu_off = layout.gu_desc_off + b * 40;
                let dn_off = layout.dn_desc_off + b * 40;
                plan.get_mut(gu_off..gu_off + 40)
                    .ok_or_else(|| EngineError::new("GU desc 越界"))?
                    .copy_from_slice(bytemuck::bytes_of(&gu_desc));
                plan.get_mut(dn_off..dn_off + 40)
                    .ok_or_else(|| EngineError::new("DN desc 越界"))?
                    .copy_from_slice(bytemuck::bytes_of(&dn_desc));
            }
            for w in 0..num_waves {
                let b0 = w * MOE_WAVE_B;
                let b_cnt = (b_total - b0).min(MOE_WAVE_B);
                let wave_row_base = starts[b0];
                for j in 0..=b_cnt {
                    let rel = i32::try_from(starts[b0 + j] - wave_row_base)
                        .map_err(|_| EngineError::new("偏移超范围"))?;
                    i32_at(plan, layout.wave_off + w * 1024 + j * 4, rel)?;
                }
            }

            let (_, tail) = plan.split_at_mut(layout.gather_off);
            let (gather_b, tail2) = tail.split_at_mut(layout.rowmap_off - layout.gather_off);
            let (rowmap_b, rw_b) = tail2.split_at_mut(layout.rw_off - layout.rowmap_off);
            let gather: &mut [i32] = bytemuck::cast_slice_mut(&mut gather_b[..total_rows * 4]);
            let rowmap: &mut [i32] = bytemuck::cast_slice_mut(&mut rowmap_b[..total_rows * 4]);
            let rw_plan: &mut [f32] = bytemuck::cast_slice_mut(&mut rw_b[..total_rows * 4]);
            for t in 0..count {
                let t32 = to_i32(t)?;
                for k in 0..TOP_K {
                    let idx = t * TOP_K + k;
                    let e =
                        usize::try_from(ids[idx]).map_err(|_| EngineError::new("专家 ID 为负"))?;
                    let b = expert_b[e];
                    let pos = cursor[b];
                    cursor[b] += 1;
                    rowmap[idx] = to_i32(pos)?;
                    gather[pos] = t32;
                    rw_plan[idx] = rw.get(idx).copied().unwrap_or(0.0);
                }
            }
        }

        self.shared_prefill(&self.imm, layer, count, m_pad)?;
        self.imm.copy(
            self.ps.plan_dev.addr(),
            self.ps.plan_host.addr(),
            layout.total_bytes,
        )?;
        self.imm.barrier()?;
        self.kt.launch(
            &self.imm,
            "niq_gather_bf16",
            u32::try_from(ceil_div(total_rows * HIDDEN, 64))
                .map_err(|_| EngineError::new("gather grid 溢出"))?,
            &[
                KArg::Ptr(self.ps.x.addr()),
                KArg::Ptr(self.ps.plan_dev.offset_addr(layout.gather_off)),
                KArg::Ptr(self.ps.a_compact_addr()),
                KArg::I32(to_i32(total_rows * HIDDEN)?),
                KArg::I32(to_i32(HIDDEN)?),
            ],
        )?;
        self.imm.barrier()?;

        for w in 0..num_waves {
            let b0 = w * MOE_WAVE_B;
            let b_cnt = (b_total - b0).min(MOE_WAVE_B);
            let wave_row_base = starts[b0];
            let wave_rows = starts[b0 + b_cnt] - wave_row_base;
            self.imm.barrier()?;
            for j in 0..b_cnt {
                let e = active[b0 + j];
                if self.ecache.resident_slab_addr(layer, e).is_none() {
                    self.imm.copy(
                        self.ps.slab_arena_offset(j * EXPERT_SLOT_BYTES),
                        self.estore.host_slabs[layer].offset_addr(e * EXPERT_SLOT_BYTES),
                        EXPERT_SLOT_BYTES,
                    )?;
                }
            }
            self.dequant_wave(&self.imm, b0, b_cnt, false, self.ps.w_gu_wave_addr())?;
            self.dequant_wave(&self.imm, b0, b_cnt, true, self.ps.w_dn_wave_addr())?;

            let offsets_ptr = self.ps.plan_dev.offset_addr(layout.wave_off + w * 1024);
            let a_wave = self.ps.a_compact_offset(wave_row_base * HIDDEN * 2);
            let h_wave = self.ps.h_compact_offset(wave_row_base * MOE_INTER * 2);
            let down_wave = self.ps.down_compact_offset(wave_row_base * HIDDEN * 2);
            ops::grouped_swiglu_gemm(
                &self.imm,
                &self.kt,
                a_wave,
                self.ps.w_gu_wave_addr(),
                offsets_ptr,
                h_wave,
                b_cnt,
                wave_rows,
                MOE_INTER,
                HIDDEN,
            )?;
            ops::grouped_gemm(
                &self.imm,
                &self.kt,
                h_wave,
                self.ps.w_dn_wave_addr(),
                offsets_ptr,
                down_wave,
                b_cnt,
                wave_rows,
                HIDDEN,
                MOE_INTER,
            )?;
        }

        ops::moe_reduce_gather(
            &self.imm,
            &self.kt,
            self.ps.down_compact_addr(),
            self.ps.plan_dev.offset_addr(layout.rowmap_off),
            self.ps.plan_dev.offset_addr(layout.rw_off),
            self.ps.moe_out.addr(),
            count,
            256,
            self.ps.sout.addr(),
            self.ps.sg_raw.addr(),
            HIDDEN,
            TOP_K,
        )?;
        self.imm.barrier().map_err(EngineError::from)
    }
}
