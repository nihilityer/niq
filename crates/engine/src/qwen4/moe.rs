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
            to_u32(ceil_div(count * MOE_INTER, 64), "swiglu grid 溢出")?,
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
            .offset_addr(desc_off + b0 * std::mem::size_of::<ExpertSlotDesc>());
        let items = b_cnt * n * (k / 8);
        list.barrier()?;
        self.kt.launch(
            list,
            "niq_dequant_int6",
            to_u32(ceil_div(items, 64), "dequant grid 溢出")?,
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
            to_u32(count, "router topk grid 溢出")?,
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

        self.shared_prefill(&self.imm, layer, count, m_pad)?;
        self.imm.close()?;
        self.queue.execute_handles(&[self.imm.raw_handle()])?;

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
        let desc_sz = std::mem::size_of::<ExpertSlotDesc>();
        let gu_s_off = u64::try_from(I6_GU_S_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        let dn_w_off = u64::try_from(I6_DN_W_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        let dn_s_off = u64::try_from(I6_DN_S_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        {
            let plan = self.ps.plan_host.slice_mut::<u8>()?;
            for (b, &e) in active.iter().enumerate() {
                let local_slot = b % MOE_WAVE_B;
                let slab_base = match self.ecache.resident_slab_addr(layer, e) {
                    Some(addr) => addr,
                    None => slab_arena_base + local_slot * INT6_SLAB_BYTES,
                };
                let base_u64 =
                    u64::try_from(slab_base).map_err(|_| EngineError::new("slab 地址转换失败"))?;
                let gu_desc = ExpertSlotDesc {
                    packed: base_u64,
                    scales: base_u64 + gu_s_off,
                };
                let dn_desc = ExpertSlotDesc {
                    packed: base_u64 + dn_w_off,
                    scales: base_u64 + dn_s_off,
                };
                let gu_off = layout.gu_desc_off + b * desc_sz;
                let dn_off = layout.dn_desc_off + b * desc_sz;
                plan.get_mut(gu_off..gu_off + desc_sz)
                    .ok_or_else(|| EngineError::new("GU desc 越界"))?
                    .copy_from_slice(bytemuck::bytes_of(&gu_desc));
                plan.get_mut(dn_off..dn_off + desc_sz)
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

        self.imm.reset()?;
        self.imm.copy(
            self.ps.plan_dev.addr(),
            self.ps.plan_host.addr(),
            layout.total_bytes,
        )?;
        self.imm.barrier()?;
        self.kt.launch(
            &self.imm,
            "niq_gather_bf16",
            to_u32(ceil_div(total_rows * HIDDEN, 64), "gather grid 溢出")?,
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
                        self.ps.slab_arena_offset(j * INT6_SLAB_BYTES),
                        self.estore.slab_host_addr(layer, e)?,
                        INT6_SLAB_BYTES,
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
