//! INT6 group-64 专家全量 USM 常驻存储与显存常驻槽位缓存。

use crate::error::EngineError;
use crate::st::StStore;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeEvent, ZeList, ZeQueue, read_at_exact};
use std::rc::Rc;

use super::hot_experts::HOT_EXPERTS_PER_LAYER;
use super::types::*;

const LOAD_SEG_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug)]
pub struct ExpertStore {
    pub host_slabs: Vec<HostBuf>,
}

impl ExpertStore {
    pub fn open(st: &StStore, ctx: &ZeContext) -> Result<Self, EngineError> {
        let layer_bytes = N_EXPERTS * INT6_SLAB_BYTES;
        let mut host_slabs = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            host_slabs.push(ctx.alloc_host(layer_bytes).map_err(EngineError::from)?);
        }
        for (l, hs) in host_slabs.iter_mut().enumerate() {
            let name = format!("model.language_model.layers.{l}.mlp.experts.int6_slab");
            let t = st.tensor(&name)?;
            if t.dtype != "U8" || t.shape.as_slice() != [N_EXPERTS, INT6_SLAB_BYTES] {
                return Err(EngineError::new(format!(
                    "INT6 专家 slab 张量 {name} 形状或类型异常"
                )));
            }
            {
                let dst = hs.slice_mut::<u8>().map_err(EngineError::from)?;
                let mut groups: Vec<Vec<(usize, &mut [u8])>> =
                    (0..8usize).map(|_| Vec::new()).collect();
                for (i, ch) in dst.chunks_mut(LOAD_SEG_BYTES).enumerate() {
                    let off = i
                        .checked_mul(LOAD_SEG_BYTES)
                        .ok_or_else(|| EngineError::new("预读段偏移溢出"))?;
                    groups[i % 8].push((off, ch));
                }
                let tfile = &t.file;
                let toff = t.offset;
                std::thread::scope(|sc| -> Result<(), EngineError> {
                    let mut handles = Vec::with_capacity(8);
                    for group in groups {
                        handles.push(sc.spawn(move || -> Result<(), EngineError> {
                            for (seg_off, ch) in group {
                                let abs = toff
                                    .checked_add(
                                        u64::try_from(seg_off)
                                            .map_err(|_| EngineError::new("预读偏移转换溢出"))?,
                                    )
                                    .ok_or_else(|| EngineError::new("预读绝对偏移溢出"))?;
                                read_at_exact(tfile, ch, abs)?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join()
                            .map_err(|_| EngineError::new("专家预读线程异常"))??;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(Self { host_slabs })
    }

    pub fn slab_host_addr(&self, layer: usize, expert: usize) -> Result<usize, EngineError> {
        if layer >= self.host_slabs.len() || expert >= N_EXPERTS {
            return Err(EngineError::new("专家 slab 层号或编号越界"));
        }
        Ok(self.host_slabs[layer].offset_addr(expert * INT6_SLAB_BYTES))
    }

    pub fn make_slot_desc(&self, slot_addr: usize) -> Result<ExpertMoeSlotDesc, EngineError> {
        let base = u64::try_from(slot_addr).map_err(|_| EngineError::new("槽地址转换失败"))?;
        let gu_s = u64::try_from(I6_GU_S_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        let dn_w = u64::try_from(I6_DN_W_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        let dn_s = u64::try_from(I6_DN_S_OFF).map_err(|_| EngineError::new("偏移转换失败"))?;
        Ok(ExpertMoeSlotDesc {
            gu_packed: base,
            gu_scales: base + gu_s,
            dn_packed: base + dn_w,
            dn_scales: base + dn_s,
        })
    }

    pub fn create_decode_cache(
        &self,
        ctx: &ZeContext,
        slots_per_layer: usize,
    ) -> Result<DecodeExpertCache, EngineError> {
        let mut c = DecodeExpertCache::new(ctx, slots_per_layer)?;
        c.preload_hot(self)?;
        Ok(c)
    }
}

#[derive(Debug)]
pub struct DecodeExpertCache {
    pub slots_per_layer: usize,
    pub layer_pools: Vec<DevBuf>,
    pub descs_dev: DevBuf,
    descs_host: HostBuf,
    slot_map_dev: DevBuf,
    slot_map_host: HostBuf,
    pub copy_queue: Rc<ZeQueue>,
    imm: ZeList,
    slot_expert: Vec<Vec<i32>>,
    expert_slot: Vec<Vec<i32>>,
    lru: Vec<Vec<u64>>,
    /// 频率分
    score: Vec<Vec<f32>>,
    tick: u64,
    /// 衰减计数
    decay_ctr: u32,
}

impl DecodeExpertCache {
    fn new(ctx: &ZeContext, slots_per_layer: usize) -> Result<Self, EngineError> {
        let spl = slots_per_layer.max(16);
        let mut layer_pools = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            layer_pools.push(ctx.alloc_device(spl * INT6_SLAB_BYTES)?);
        }
        let desc_sz = std::mem::size_of::<ExpertMoeSlotDesc>();
        let total_desc_bytes = N_LAYERS * spl * desc_sz;
        let descs_dev = ctx.alloc_device(total_desc_bytes)?;
        let descs_host = ctx.alloc_host(total_desc_bytes)?;
        let slot_map_dev = ctx.alloc_device(N_LAYERS * N_EXPERTS * 4)?;
        let mut slot_map_host = ctx.alloc_host(N_LAYERS * N_EXPERTS * 4)?;
        slot_map_host.slice_mut::<i32>()?.fill(-1);

        let copy_queue = ctx.create_queue(ctx.copy_ordinal())?;
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let imm = ctx.create_list(&queue)?;

        Ok(Self {
            slots_per_layer: spl,
            layer_pools,
            descs_dev,
            descs_host,
            slot_map_dev,
            slot_map_host,
            copy_queue,
            imm,
            slot_expert: vec![vec![-1; spl]; N_LAYERS],
            expert_slot: vec![vec![-1; N_EXPERTS]; N_LAYERS],
            lru: vec![vec![0; spl]; N_LAYERS],
            score: vec![vec![0.0; N_EXPERTS]; N_LAYERS],
            tick: 1,
            decay_ctr: 0,
        })
    }

    fn pick_slot(&self, layer: usize, ids: &[i32]) -> Result<usize, EngineError> {
        let se = self
            .slot_expert
            .get(layer)
            .ok_or_else(|| EngineError::new("专家层索引越界"))?;
        if let Some(pos) = se.iter().position(|&e| e < 0) {
            return Ok(pos);
        }
        let mut best: Option<(usize, f32, u64)> = None;
        for (s, &eid) in se.iter().enumerate() {
            if ids.contains(&eid) {
                continue;
            }
            let age = self.lru[layer][s];
            let sc = self.score[layer][usize::try_from(eid).unwrap_or(0).min(N_EXPERTS - 1)];
            if best.is_none_or(|(_, bs, bt)| (sc, age) < (bs, bt)) {
                best = Some((s, sc, age));
            }
        }
        best.map(|(s, _, _)| s)
            .ok_or_else(|| EngineError::new("专家池过小无法容纳当前 top-k"))
    }

    pub fn prepare_slots_stage(
        &mut self,
        layer: usize,
        ids: &[i32],
        store: &ExpertStore,
        stage_list: &ZeList,
        ready_ev: &ZeEvent,
    ) -> Result<usize, EngineError> {
        let mut unique_ids: Vec<usize> = Vec::with_capacity(ids.len());
        for &id in ids {
            let e = usize::try_from(id).map_err(|_| EngineError::new("专家 ID 为负"))?;
            if e >= N_EXPERTS {
                return Err(EngineError::new("专家 ID 越界"));
            }
            if !unique_ids.contains(&e) {
                unique_ids.push(e);
            }
        }
        if layer == 0 {
            self.decay_ctr += 1;
            if self.decay_ctr.is_multiple_of(64) {
                for row in &mut self.score {
                    for v in row {
                        *v *= 0.5;
                    }
                }
            }
        }
        for &e in &unique_ids {
            self.score[layer][e] += 1.0;
        }
        let hits = unique_ids
            .iter()
            .filter(|&&e| self.expert_slot[layer][e] >= 0)
            .count();
        let mut misses: Vec<usize> = unique_ids
            .iter()
            .copied()
            .filter(|&e| self.expert_slot[layer][e] < 0)
            .collect();
        misses.sort_unstable_by_key(|&a| {
            let ai = i32::try_from(a).unwrap_or(i32::MAX);
            ids.iter().position(|&x| x == ai).unwrap_or(usize::MAX)
        });
        if misses.is_empty() {
            for &e in &unique_ids {
                if let Ok(slot) = usize::try_from(self.expert_slot[layer][e]) {
                    self.tick = self.tick.wrapping_add(1);
                    self.lru[layer][slot] = self.tick;
                }
            }
            ready_ev.signal_host()?;
            return Ok(hits);
        }

        let desc_sz = std::mem::size_of::<ExpertMoeSlotDesc>();
        for &e in &misses {
            let slot = self.pick_slot(layer, ids)?;
            let slot_addr = self.layer_pools[layer].offset_addr(slot * INT6_SLAB_BYTES);
            stage_list.copy(slot_addr, store.slab_host_addr(layer, e)?, INT6_SLAB_BYTES)?;
            let prev_expert = self.slot_expert[layer][slot];
            if prev_expert >= 0 {
                let pe = usize::try_from(prev_expert)
                    .map_err(|_| EngineError::new("旧专家号转换失败"))?;
                self.expert_slot[layer][pe] = -1;
                self.slot_map_host.slice_mut::<i32>()?[layer * N_EXPERTS + pe] = -1;
            }
            let desc = store.make_slot_desc(slot_addr)?;
            let gslot = layer * self.slots_per_layer + slot;
            self.descs_host
                .write_at_bytes(gslot * desc_sz, bytemuck::bytes_of(&desc))?;
            self.slot_expert[layer][slot] =
                i32::try_from(e).map_err(|_| EngineError::new("专家号转换溢出"))?;
            self.expert_slot[layer][e] =
                i32::try_from(slot).map_err(|_| EngineError::new("槽号转换溢出"))?;
            self.slot_map_host.slice_mut::<i32>()?[layer * N_EXPERTS + e] =
                i32::try_from(gslot).map_err(|_| EngineError::new("全局槽号溢出"))?;
            self.lru[layer][slot] = self.tick;
            self.tick = self.tick.wrapping_add(1);
        }

        let pool_off = layer * self.slots_per_layer * desc_sz;
        let pool_bytes = self.slots_per_layer * desc_sz;
        stage_list.copy(
            self.descs_dev.offset_addr(pool_off),
            self.descs_host.offset_addr(pool_off),
            pool_bytes,
        )?;
        let map_off = layer * N_EXPERTS * 4;
        stage_list.copy(
            self.slot_map_dev.offset_addr(map_off),
            self.slot_map_host.offset_addr(map_off),
            N_EXPERTS * 4,
        )?;
        stage_list.barrier()?;
        ready_ev.signal(stage_list)?;
        stage_list.close()?;
        self.copy_queue
            .execute_handles(&[stage_list.raw_handle()])?;
        Ok(hits)
    }

    pub fn resident_slab_addr(&self, layer: usize, expert: usize) -> Option<usize> {
        let row = self.expert_slot.get(layer)?;
        let slot = *row.get(expert)?;
        if slot < 0 {
            return None;
        }
        let s = usize::try_from(slot).ok()?;
        Some(self.layer_pools[layer].offset_addr(s * INT6_SLAB_BYTES))
    }

    fn preload_hot(&mut self, store: &ExpertStore) -> Result<(), EngineError> {
        let spl = self.slots_per_layer;
        let desc_sz = std::mem::size_of::<ExpertMoeSlotDesc>();
        for l in 0..N_LAYERS {
            for slot in 0..spl {
                let e = usize::from(HOT_EXPERTS_PER_LAYER[l][slot]);
                let slot_addr = self.layer_pools[l].offset_addr(slot * INT6_SLAB_BYTES);
                self.imm
                    .copy(slot_addr, store.slab_host_addr(l, e)?, INT6_SLAB_BYTES)?;
                let desc = store.make_slot_desc(slot_addr)?;
                let gslot = l * spl + slot;
                self.descs_host
                    .write_at_bytes(gslot * desc_sz, bytemuck::bytes_of(&desc))?;
                self.slot_expert[l][slot] =
                    i32::try_from(e).map_err(|_| EngineError::new("专家号转换溢出"))?;
                self.expert_slot[l][e] =
                    i32::try_from(slot).map_err(|_| EngineError::new("槽号转换溢出"))?;
                self.slot_map_host.slice_mut::<i32>()?[l * N_EXPERTS + e] =
                    i32::try_from(gslot).map_err(|_| EngineError::new("全局槽号溢出"))?;
                self.lru[l][slot] = u64::try_from(slot).unwrap_or(0) + 1;
            }
        }
        self.tick = 10_000;
        self.imm.copy(
            self.descs_dev.addr(),
            self.descs_host.addr(),
            self.descs_host.size(),
        )?;
        self.imm.copy(
            self.slot_map_dev.addr(),
            self.slot_map_host.addr(),
            self.slot_map_host.size(),
        )?;
        self.imm.exec_sync()?;
        Ok(())
    }

    pub fn slot_map_addr(&self) -> usize {
        self.slot_map_dev.addr()
    }
}

impl Drop for DecodeExpertCache {
    fn drop(&mut self) {
        drop(self.copy_queue.sync());
    }
}
