#![allow(unsafe_code, reason = "只读权重 mmap")]
//! Nested NF4 专家 SSD 存储与 GPU 常驻槽位缓存。

use crate::error::EngineError;
use memmap2::Mmap;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList, ZeQueue};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use super::hot_experts::HOT_EXPERTS_PER_LAYER;
use super::types::*;
use super::weights::{Uploader, to_dev_f32};

#[derive(Debug, Deserialize)]
struct TensorEntry {
    offset: usize,
    size: usize,
}

#[derive(Debug, Deserialize)]
struct IndexFile {
    nf4: HashMap<String, TensorEntry>,
}

#[derive(Debug)]
pub struct ExpertLayerMeta {
    pub gu_nabs: DevBuf,
    pub dn_nabs: DevBuf,
    pub gu_qmap: DevBuf,
    pub dn_qmap: DevBuf,
    pub gu_off: f32,
    pub dn_off: f32,
}

#[derive(Debug, Deserialize)]
struct QuantStateMeta {
    nested_offset: f32,
}

#[derive(Debug)]
pub struct ExpertStore {
    pub meta: Vec<ExpertLayerMeta>,
    pub host_slabs: Vec<nihility_iq_ze::HostBuf>,
}

impl ExpertStore {
    pub fn open_or_build(
        dir: &Path,
        ctx: &ZeContext,
        up: &mut Uploader,
    ) -> Result<Self, EngineError> {
        let compact_path = dir.join("experts_compact.bin");
        let expected = u64::try_from(N_LAYERS * N_EXPERTS)
            .map_err(|_| EngineError::new("专家数溢出"))?
            .checked_mul(
                u64::try_from(EXPERT_SLOT_BYTES).map_err(|_| EngineError::new("槽宽溢出"))?,
            )
            .ok_or_else(|| EngineError::new("专家文件大小溢出"))?;
        let need_build = std::fs::metadata(&compact_path)
            .map(|m| m.len() != expected)
            .unwrap_or(true);
        if need_build {
            Self::build_compact(dir, &compact_path, expected)?;
        }
        let f = File::open(&compact_path)?;
        let mmap = unsafe { Mmap::map(&f) }?;

        let idx_text = std::fs::read_to_string(dir.join("weights_index.json"))?;
        let idx: IndexFile = serde_json::from_str(&idx_text)?;
        let nf_bin = File::open(dir.join("experts_nf4.bin"))?;
        let nf_mmap = unsafe { Mmap::map(&nf_bin) }?;
        let mut meta = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("model.language_model.layers.{l}.mlp.experts.");
            let gu_nabs = read_f32_tensor(
                &nf_mmap,
                &idx.nf4,
                &(p.clone() + "gate_up_proj.nested_absmax"),
            )?;
            let dn_nabs =
                read_f32_tensor(&nf_mmap, &idx.nf4, &(p.clone() + "down_proj.nested_absmax"))?;
            let gu_qmap = read_f32_tensor(
                &nf_mmap,
                &idx.nf4,
                &(p.clone() + "gate_up_proj.nested_quant_map"),
            )?;
            let dn_qmap = read_f32_tensor(
                &nf_mmap,
                &idx.nf4,
                &(p.clone() + "down_proj.nested_quant_map"),
            )?;
            let gu_off = read_nested_offset(
                &nf_mmap,
                &idx.nf4,
                &(p.clone() + "gate_up_proj.quant_state.bitsandbytes__nf4"),
            )?;
            let dn_off = read_nested_offset(
                &nf_mmap,
                &idx.nf4,
                &(p + "down_proj.quant_state.bitsandbytes__nf4"),
            )?;
            meta.push(ExpertLayerMeta {
                gu_nabs: to_dev_f32(ctx, up, &gu_nabs)?,
                dn_nabs: to_dev_f32(ctx, up, &dn_nabs)?,
                gu_qmap: to_dev_f32(ctx, up, &gu_qmap)?,
                dn_qmap: to_dev_f32(ctx, up, &dn_qmap)?,
                gu_off,
                dn_off,
            });
        }
        let layer_bytes = N_EXPERTS * EXPERT_SLOT_BYTES;
        let mut host_slabs = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            host_slabs.push(ctx.alloc_host(layer_bytes)?);
        }
        let dst_bases: Vec<usize> = host_slabs.iter().map(|h| h.addr()).collect();
        let src_base = mmap.as_ptr().addr();
        std::thread::scope(|s| {
            for t in 0..8usize {
                let dsts = &dst_bases;
                s.spawn(move || {
                    for l in (t..N_LAYERS).step_by(8) {
                        let src =
                            std::ptr::with_exposed_provenance::<u8>(src_base + l * layer_bytes);
                        let dst = std::ptr::with_exposed_provenance_mut::<u8>(dsts[l]);
                        unsafe {
                            std::ptr::copy_nonoverlapping(src, dst, layer_bytes);
                        }
                    }
                });
            }
        });
        Ok(Self { meta, host_slabs })
    }

    fn build_compact(dir: &Path, compact_path: &Path, expected: u64) -> Result<(), EngineError> {
        let idx_text = std::fs::read_to_string(dir.join("weights_index.json"))?;
        let idx: IndexFile = serde_json::from_str(&idx_text)?;
        let nf_bin = File::open(dir.join("experts_nf4.bin"))?;
        let mmap = unsafe { Mmap::map(&nf_bin) }?;
        let tmp_path = compact_path.with_extension("bin.part");
        let out_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)?;
        let mut writer = std::io::BufWriter::with_capacity(8 * 1024 * 1024, out_file);
        let mut slab = vec![0u8; EXPERT_SLOT_BYTES];
        for l in 0..N_LAYERS {
            let p = format!("model.language_model.layers.{l}.mlp.experts.");
            let gu = slice_entry(&mmap, &idx.nf4, &(p.clone() + "gate_up_proj"))?;
            let gc = slice_entry(&mmap, &idx.nf4, &(p.clone() + "gate_up_proj.absmax"))?;
            let dn = slice_entry(&mmap, &idx.nf4, &(p.clone() + "down_proj"))?;
            let dc = slice_entry(&mmap, &idx.nf4, &(p + "down_proj.absmax"))?;
            for e in 0..N_EXPERTS {
                slab[0..GU_PACKED_SZ]
                    .copy_from_slice(&gu[e * GU_PACKED_SZ..(e + 1) * GU_PACKED_SZ]);
                slab[GU_CODES_OFF..GU_CODES_OFF + GU_CODES_SZ]
                    .copy_from_slice(&gc[e * GU_CODES_SZ..(e + 1) * GU_CODES_SZ]);
                slab[DN_PACKED_OFF..DN_PACKED_OFF + DN_PACKED_SZ]
                    .copy_from_slice(&dn[e * DN_PACKED_SZ..(e + 1) * DN_PACKED_SZ]);
                slab[DN_CODES_OFF..DN_CODES_OFF + DN_CODES_SZ]
                    .copy_from_slice(&dc[e * DN_CODES_SZ..(e + 1) * DN_CODES_SZ]);
                writer.write_all(&slab)?;
            }
        }
        drop(writer);
        std::fs::rename(&tmp_path, compact_path)?;
        let len = std::fs::metadata(compact_path)?.len();
        if len != expected {
            return Err(EngineError::new(format!(
                "紧凑专家文件大小不符: {len} != {expected}"
            )));
        }
        Ok(())
    }

    pub fn make_slot_desc(
        &self,
        layer: usize,
        expert: usize,
        slot_data_addr: usize,
    ) -> MoeNf4NestedSlotDesc {
        let m = &self.meta[layer];
        let gu_ns = MoeNestedScaleDesc {
            codes: u64::try_from(slot_data_addr + GU_CODES_OFF).unwrap_or(0),
            nested_absmax: u64::try_from(m.gu_nabs.offset_addr(expert * 128 * 4)).unwrap_or(0),
            nested_quant_map: u64::try_from(m.gu_qmap.addr()).unwrap_or(0),
            offset: m.gu_off,
            blocksize: 256,
        };
        let dn_ns = MoeNestedScaleDesc {
            codes: u64::try_from(slot_data_addr + DN_CODES_OFF).unwrap_or(0),
            nested_absmax: u64::try_from(m.dn_nabs.offset_addr(expert * 64 * 4)).unwrap_or(0),
            nested_quant_map: u64::try_from(m.dn_qmap.addr()).unwrap_or(0),
            offset: m.dn_off,
            blocksize: 256,
        };
        MoeNf4NestedSlotDesc {
            gate_up_packed: u64::try_from(slot_data_addr).unwrap_or(0),
            gate_up_absmax: 0,
            down_packed: u64::try_from(slot_data_addr + DN_PACKED_OFF).unwrap_or(0),
            down_absmax: 0,
            gate_up_nested: gu_ns,
            down_nested: dn_ns,
        }
    }

    /// 解码常驻专家槽池（每单层池独立缓冲，避免 4GB 单分配限制）。
    pub fn create_decode_cache(
        &self,
        ctx: &ZeContext,
        slots_per_layer: usize,
    ) -> Result<DecodeExpertCache, EngineError> {
        let mut c = DecodeExpertCache::new(ctx, self, slots_per_layer)?;
        c.preload_hot(self)?;
        Ok(c)
    }
}

fn slice_entry<'a>(
    mmap: &'a Mmap,
    map: &'a HashMap<String, TensorEntry>,
    name: &str,
) -> Result<&'a [u8], EngineError> {
    let e = map
        .get(name)
        .ok_or_else(|| EngineError::new(format!("专家张量缺失 {name}")))?;
    let end = e
        .offset
        .checked_add(e.size)
        .ok_or_else(|| EngineError::new("张量偏移溢出"))?;
    mmap.get(e.offset..end)
        .ok_or_else(|| EngineError::new("张量越界"))
}

fn read_f32_tensor(
    mmap: &Mmap,
    map: &HashMap<String, TensorEntry>,
    name: &str,
) -> Result<Vec<f32>, EngineError> {
    let raw = slice_entry(mmap, map, name)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn read_nested_offset(
    mmap: &Mmap,
    map: &HashMap<String, TensorEntry>,
    name: &str,
) -> Result<f32, EngineError> {
    let raw = slice_entry(mmap, map, name)?;
    let q: QuantStateMeta = serde_json::from_slice(raw)?;
    Ok(q.nested_offset)
}

#[derive(Debug)]
pub struct DecodeExpertCache {
    pub slots_per_layer: usize,
    pub layer_pools: Vec<DevBuf>,
    pub descs_dev: DevBuf,
    pub descs_host: HostBuf,
    pub slot_map_dev: DevBuf,
    pub slot_map_host: HostBuf,
    imm: ZeList,
    slot_expert: Vec<Vec<i32>>,
    expert_slot: Vec<Vec<i32>>,
    lru: Vec<Vec<u64>>,
    tick: u64,
}

impl DecodeExpertCache {
    fn new(
        ctx: &ZeContext,
        store: &ExpertStore,
        slots_per_layer: usize,
    ) -> Result<Self, EngineError> {
        let spl = slots_per_layer.max(16);
        let mut layer_pools = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            layer_pools.push(ctx.alloc_device(spl * EXPERT_SLOT_BYTES)?);
        }
        let total_desc_bytes = N_LAYERS * spl * std::mem::size_of::<MoeNf4NestedSlotDesc>();
        let descs_dev = ctx.alloc_device(total_desc_bytes)?;
        let descs_host = ctx.alloc_host(total_desc_bytes)?;
        let slot_map_dev = ctx.alloc_device(N_LAYERS * N_EXPERTS * 4)?;
        let mut slot_map_host = ctx.alloc_host(N_LAYERS * N_EXPERTS * 4)?;
        slot_map_host.slice_mut::<i32>()?.fill(-1);
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let imm = ctx.create_list(&queue)?;
        let _ = store;
        Ok(Self {
            slots_per_layer: spl,
            layer_pools,
            descs_dev,
            descs_host,
            slot_map_dev,
            slot_map_host,
            imm,
            slot_expert: vec![vec![-1; spl]; N_LAYERS],
            expert_slot: vec![vec![-1; N_EXPERTS]; N_LAYERS],
            lru: vec![vec![0; spl]; N_LAYERS],
            tick: 1,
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
        let mut best: Option<(usize, u64)> = None;
        for (s, &eid) in se.iter().enumerate() {
            let is_selected = ids.contains(&eid);
            if is_selected {
                continue;
            }
            let age = self.lru[layer][s];
            if best.map(|(_, t)| age < t).unwrap_or(true) {
                best = Some((s, age));
            }
        }
        best.map(|(s, _)| s)
            .ok_or_else(|| EngineError::new("专家池过小无法容纳当前 top-k"))
    }

    /// 为解码事件流水线准备层槽位：全命中时 host-signal，有 miss 时在 stage 列表上排 DMA 并 device-signal。
    #[allow(clippy::too_many_arguments, reason = "层槽位事件流水线参数")]
    pub fn prepare_slots_stage(
        &mut self,
        layer: usize,
        ids: &[i32],
        store: &ExpertStore,
        stage_list: &ZeList,
        ready_ev: &nihility_iq_ze::ZeEvent,
        copy_queue: &ZeQueue,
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

        let desc_sz = std::mem::size_of::<MoeNf4NestedSlotDesc>();
        for &e in &misses {
            let slot = self.pick_slot(layer, ids)?;
            let slot_addr = self.layer_pools[layer].offset_addr(slot * EXPERT_SLOT_BYTES);
            stage_list.copy(
                slot_addr,
                store.host_slabs[layer].offset_addr(e * EXPERT_SLOT_BYTES),
                EXPERT_SLOT_BYTES,
            )?;
            let prev_expert = self.slot_expert[layer][slot];
            if prev_expert >= 0 {
                let pe = usize::try_from(prev_expert)
                    .map_err(|_| EngineError::new("旧专家号转换失败"))?;
                self.expert_slot[layer][pe] = -1;
                self.slot_map_host.slice_mut::<i32>()?[layer * N_EXPERTS + pe] = -1;
            }
            let desc = store.make_slot_desc(layer, e, slot_addr);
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
        stage_list.copy(
            self.descs_dev.offset_addr(pool_off),
            self.descs_host.offset_addr(pool_off),
            self.slots_per_layer * desc_sz,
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
        copy_queue.execute_handles(&[stage_list.raw_handle()])?;
        Ok(hits)
    }

    pub fn resident_slab_addr(&self, layer: usize, expert: usize) -> Option<usize> {
        let row = self.expert_slot.get(layer)?;
        let slot = *row.get(expert)?;
        if slot < 0 {
            return None;
        }
        let s = usize::try_from(slot).ok()?;
        Some(self.layer_pools[layer].offset_addr(s * EXPERT_SLOT_BYTES))
    }

    fn preload_hot(&mut self, store: &ExpertStore) -> Result<(), EngineError> {
        let spl = self.slots_per_layer.min(120);
        let desc_sz = std::mem::size_of::<MoeNf4NestedSlotDesc>();
        for l in 0..N_LAYERS {
            for slot in 0..spl {
                let e = usize::from(HOT_EXPERTS_PER_LAYER[l][slot]);
                let slot_addr = self.layer_pools[l].offset_addr(slot * EXPERT_SLOT_BYTES);
                self.imm.copy(
                    slot_addr,
                    store.host_slabs[l].offset_addr(e * EXPERT_SLOT_BYTES),
                    EXPERT_SLOT_BYTES,
                )?;
                let desc = store.make_slot_desc(l, e, slot_addr);
                let gslot = l * self.slots_per_layer + slot;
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
