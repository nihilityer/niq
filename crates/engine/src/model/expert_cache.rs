//! 显存热点专家槽位缓存（按层固定分区的 LRU）。

use crate::error::EngineError;
use crate::gpu::context::GpuContext;
use crate::model::weights::ExpertHost;
use nihility_iq_gguf::format::ModelGguf;
use std::collections::HashMap;

const SHARD_MAX_BYTES: u64 = 2_000_000_000;
const MAX_PROMOTE_PER_LAYER: usize = 4;

/// 命中槽位的专家项。
#[derive(Debug, Clone, Copy)]
pub struct HotHit {
    /// 全局槽号
    pub slot: usize,
    /// 路由权重
    pub weight: f32,
}

/// 专家槽位分配结果。
#[derive(Debug)]
pub struct CachePlan {
    /// 在显存上执行的专家（含原有命中与本次新提升的槽位）
    pub hits: Vec<HotHit>,
    /// 交给 CPU 并行计算的低优先级冷专家（专家编号与权重）
    pub cold: Vec<(usize, f32)>,
}

/// 专家显存槽池。
#[derive(Debug)]
pub struct ExpertCache {
    pool_bufs: Vec<wgpu::Buffer>,
    slots_per_shard: usize,
    total_slots: usize,
    slot_bytes: u64,
    gate_off: u64,
    up_off: u64,
    down_off: u64,
    slots_per_layer: usize,
    n_layers: usize,
    tags: Vec<Option<(usize, usize)>>,
    lru: Vec<u64>,
    map: HashMap<(usize, usize), usize>,
    clock: u64,
    total_requests: u64,
    total_hits: u64,
}

fn align256(v: usize) -> u64 {
    let n = u64::try_from(v).unwrap_or(0);
    n.div_ceil(256) * 256
}

fn exp_off(e: usize, mat: &crate::model::weights::HostMat) -> Result<u64, EngineError> {
    let en = u64::try_from(e).map_err(|_| EngineError::new("专家编号溢出"))?;
    let eb = u64::try_from(mat.expert_bytes).map_err(|_| EngineError::new("专家字节溢出"))?;
    Ok(en * eb)
}

impl ExpertCache {
    /// 分配槽池缓冲（总字节预算按槽大小折算，并在各层之间均分槽位）。
    ///
    /// # Errors
    /// 预算太小放不下每层基础槽数或缓冲分配失败时返回错误。
    pub fn new(
        ctx: &GpuContext,
        gguf: &ModelGguf,
        cfg_n_layer: usize,
        budget_gb: f64,
    ) -> Result<Self, EngineError> {
        if budget_gb <= 0.0 || budget_gb > 12.0 {
            return Err(EngineError::new("显存专家预算需在 0 到 12 GB 之间"));
        }
        let mut max_g = 0usize;
        let mut max_u = 0usize;
        let mut max_d = 0usize;
        for il in 0..cfg_n_layer {
            let p = format!("blk.{il}");
            let g = gguf
                .tensor(&format!("{p}.ffn_gate_exps.weight"))
                .ok_or_else(|| EngineError::new("缺专家门张量"))?;
            let u = gguf
                .tensor(&format!("{p}.ffn_up_exps.weight"))
                .ok_or_else(|| EngineError::new("缺专家上张量"))?;
            let d = gguf
                .tensor(&format!("{p}.ffn_down_exps.weight"))
                .ok_or_else(|| EngineError::new("缺专家下张量"))?;
            let gb =
                usize::try_from(g.dtype.row_bytes(g.ne0())? * g.dims.get(1).copied().unwrap_or(1))
                    .map_err(|_| EngineError::new("字节溢出"))?;
            let ub =
                usize::try_from(u.dtype.row_bytes(u.ne0())? * u.dims.get(1).copied().unwrap_or(1))
                    .map_err(|_| EngineError::new("字节溢出"))?;
            let db =
                usize::try_from(d.dtype.row_bytes(d.ne0())? * d.dims.get(1).copied().unwrap_or(1))
                    .map_err(|_| EngineError::new("字节溢出"))?;
            max_g = max_g.max(gb);
            max_u = max_u.max(ub);
            max_d = max_d.max(db);
        }
        let gate_off = 0u64;
        let up_off = align256(max_g);
        let down_off = up_off + align256(max_u);
        let slot_bytes = down_off + align256(max_d);
        let slots_per_shard = usize::try_from(SHARD_MAX_BYTES / slot_bytes)
            .map_err(|_| EngineError::new("槽数转换失败"))?
            .max(1);
        let raw_slots_f = ((budget_gb * 1_000_000_000.0) / (slot_bytes as f64)).max(1.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "预算折算槽数"
        )]
        let raw_slots = raw_slots_f.floor() as u64;
        let total_slots = usize::try_from(raw_slots)
            .map_err(|_| EngineError::new("槽数转换失败"))?
            .max(1);
        let slots_per_layer = total_slots / cfg_n_layer.max(1);
        if slots_per_layer < 16 {
            return Err(EngineError::new("专家缓存预算过小，每层不足 16 个槽位"));
        }
        let used_slots = slots_per_layer * cfg_n_layer;
        let n_shards = used_slots.div_ceil(slots_per_shard).max(1);
        let mut pool_bufs = Vec::with_capacity(n_shards);
        for i in 0..n_shards {
            let slots_here = if i + 1 < n_shards {
                slots_per_shard
            } else {
                used_slots - i * slots_per_shard
            };
            let size =
                slot_bytes * u64::try_from(slots_here).map_err(|_| EngineError::new("槽数溢出"))?;
            pool_bufs.push(ctx.buffer(
                "expert-pool",
                size,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ));
        }
        Ok(Self {
            pool_bufs,
            slots_per_shard,
            total_slots: used_slots,
            slot_bytes,
            gate_off,
            up_off,
            down_off,
            slots_per_layer,
            n_layers: cfg_n_layer,
            tags: vec![None; used_slots],
            lru: vec![0; used_slots],
            map: HashMap::new(),
            clock: 1,
            total_requests: 0,
            total_hits: 0,
        })
    }

    /// 总可用槽位数。
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.total_slots
    }

    /// 当前累计专家命中率。
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        self.total_hits as f64 / self.total_requests.max(1) as f64
    }

    fn locate(&self, slot: usize) -> (&wgpu::Buffer, u64) {
        let shard = slot / self.slots_per_shard;
        let local = slot % self.slots_per_shard;
        let base = u64::try_from(local).unwrap_or(0) * self.slot_bytes;
        (&self.pool_bufs[shard], base)
    }

    /// 为当前层选中专家做层内命中查询、层内 LRU 淘汰与限量直写上传。
    ///
    /// # Errors
    /// 切片读取或偏移越界时返回错误。
    pub fn plan(
        &mut self,
        layer: usize,
        selected: &[(usize, f32)],
        gguf: &ModelGguf,
        ctx: &GpuContext,
        ex: &ExpertHost,
    ) -> Result<CachePlan, EngineError> {
        if layer >= self.n_layers {
            return Err(EngineError::new("专家缓存层号越界"));
        }
        self.clock = self.clock.wrapping_add(1);
        let range_start = layer * self.slots_per_layer;
        let range_end = range_start + self.slots_per_layer;
        let mut hits = Vec::with_capacity(selected.len());
        let mut misses = Vec::new();
        let mut reserved = Vec::with_capacity(selected.len());

        for &(e, w) in selected {
            if let Some(&slot) = self.map.get(&(layer, e))
                && slot >= range_start
                && slot < range_end
                && self.tags.get(slot).copied().flatten() == Some((layer, e))
            {
                if let Some(slot_lru) = self.lru.get_mut(slot) {
                    *slot_lru = self.clock;
                }
                reserved.push(slot);
                hits.push(HotHit { slot, weight: w });
            } else {
                misses.push((e, w));
            }
        }

        self.total_requests += u64::try_from(selected.len()).unwrap_or(0);
        self.total_hits += u64::try_from(hits.len()).unwrap_or(0);

        let mut cold = Vec::new();
        for (idx, (e, w)) in misses.into_iter().enumerate() {
            if idx >= MAX_PROMOTE_PER_LAYER {
                cold.push((e, w));
                continue;
            }
            if let Some(slot) = self.pick_victim(range_start, range_end, &reserved) {
                reserved.push(slot);
                self.upload_expert(slot, layer, e, gguf, ctx, ex)?;
                hits.push(HotHit { slot, weight: w });
            } else {
                cold.push((e, w));
            }
        }
        Ok(CachePlan { hits, cold })
    }

    fn pick_victim(&self, start: usize, end: usize, reserved: &[usize]) -> Option<usize> {
        let mut victim: Option<usize> = None;
        for s in start..end {
            if reserved.contains(&s) {
                continue;
            }
            let better = match victim {
                None => true,
                Some(v) => self.lru[s] < self.lru[v],
            };
            if better {
                victim = Some(s);
            }
        }
        victim
    }

    fn upload_expert(
        &mut self,
        slot: usize,
        layer: usize,
        exp: usize,
        gguf: &ModelGguf,
        ctx: &GpuContext,
        ex: &ExpertHost,
    ) -> Result<(), EngineError> {
        if let Some(old_tag) = self.tags.get(slot).copied().flatten() {
            self.map.remove(&old_tag);
        }
        if let Some(t) = self.tags.get_mut(slot) {
            *t = Some((layer, exp));
        }
        self.map.insert((layer, exp), slot);
        if let Some(l) = self.lru.get_mut(slot) {
            *l = self.clock;
        }
        let (buf, base) = self.locate(slot);
        let go = base + self.gate_off;
        let uo = base + self.up_off;
        let doff = base + self.down_off;
        let g_bytes = gguf.tensor_data_at(
            ex.gate.info.file_idx,
            ex.gate.info.abs_offset + exp_off(exp, &ex.gate)?,
            ex.gate.expert_bytes,
        )?;
        let u_bytes = gguf.tensor_data_at(
            ex.up.info.file_idx,
            ex.up.info.abs_offset + exp_off(exp, &ex.up)?,
            ex.up.expert_bytes,
        )?;
        let d_bytes = gguf.tensor_data_at(
            ex.down.info.file_idx,
            ex.down.info.abs_offset + exp_off(exp, &ex.down)?,
            ex.down.expert_bytes,
        )?;
        ctx.write_bytes(buf, go, g_bytes);
        ctx.write_bytes(buf, uo, u_bytes);
        ctx.write_bytes(buf, doff, d_bytes);
        Ok(())
    }

    /// 取槽位对应的缓冲与 gate/up/down 字节偏移。
    #[must_use]
    pub fn slot_parts(&self, slot: usize) -> (&wgpu::Buffer, u64, u64, u64) {
        let (buf, base) = self.locate(slot);
        (
            buf,
            base + self.gate_off,
            base + self.up_off,
            base + self.down_off,
        )
    }

    /// 全部池分片缓冲。
    #[must_use]
    pub fn pool_buffers(&self) -> &[wgpu::Buffer] {
        &self.pool_bufs
    }

    /// 槽位打包位置（分片号与片内字节偏移）。
    #[must_use]
    pub fn packed_loc(&self, slot: usize) -> (u32, u64) {
        let shard = u32::try_from(slot / self.slots_per_shard).unwrap_or(0);
        let local = slot % self.slots_per_shard;
        let base = u64::try_from(local).unwrap_or(0) * self.slot_bytes;
        (shard, base)
    }

    /// 供批量专家算子读取的打包槽号（高分片号，低 28 位为 16 字节对齐偏移）。
    #[must_use]
    pub fn packed_slot_token(&self, slot: usize) -> u32 {
        let (shard, base) = self.packed_loc(slot);
        let off = u32::try_from(base >> 4).unwrap_or(0);
        (shard << 28) | off
    }
}
