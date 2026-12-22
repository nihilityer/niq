//! 显存热点专家槽位缓存（LRU）。

use crate::error::EngineError;
use crate::gpu::context::GpuContext;
use crate::model::weights::ExpertHost;
use nihility_iq_gguf::format::ModelGguf;
use std::collections::HashMap;

const SHARD_MAX_BYTES: u64 = 1_500_000_000;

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
    /// 显存命中列表
    pub hits: Vec<HotHit>,
    /// CPU 冷专家（专家编号与权重）
    pub cold: Vec<(usize, f32)>,
    /// 待拷贝的中转槽任务
    pub uploads: Vec<UploadSpan>,
}

/// 中转缓冲到槽位的拷贝任务。
#[derive(Debug, Clone, Copy)]
pub struct UploadSpan {
    /// 目标槽号
    pub slot: usize,
    /// 中转字节偏移
    pub stage_off: u64,
    /// 门字节长
    pub gate_len: u64,
    /// 上字节长
    pub up_len: u64,
    /// 下字节长
    pub down_len: u64,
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
    tags: Vec<Option<(usize, usize)>>,
    lru: Vec<u64>,
    map: HashMap<(usize, usize), usize>,
    clock: u64,
    stage_buf: wgpu::Buffer,
    stage_data: Vec<u8>,
    total_requests: u64,
    total_hits: u64,
}

fn align256(v: usize) -> u64 {
    let n = u64::try_from(v).unwrap_or(0);
    n.div_ceil(256) * 256
}

impl ExpertCache {
    /// 分配槽池缓冲（总字节预算按槽大小折算）。
    ///
    /// # Errors
    /// 预算太小放不下一个槽或缓冲分配失败时返回错误。
    pub fn new(
        ctx: &GpuContext,
        gguf: &ModelGguf,
        cfg_n_layer: usize,
        budget_gb: f64,
    ) -> Result<Self, EngineError> {
        if budget_gb <= 0.0 {
            return Err(EngineError::new("显存专家预算必须大于 0"));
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
            let g_ne0 = g.ne0();
            let d_ne0 = d.ne0();
            let g_rows = g.dims.get(1).copied().unwrap_or(1);
            let d_rows = d.dims.get(1).copied().unwrap_or(1);
            let gb = usize::try_from(g.dtype.row_bytes(g_ne0)? * g_rows)
                .map_err(|_| EngineError::new("字节溢出"))?;
            let ub =
                usize::try_from(u.dtype.row_bytes(u.ne0())? * u.dims.get(1).copied().unwrap_or(1))
                    .map_err(|_| EngineError::new("字节溢出"))?;
            let db = usize::try_from(d.dtype.row_bytes(d_ne0)? * d_rows)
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
        let n_shards = total_slots.div_ceil(slots_per_shard).max(1);
        let mut pool_bufs = Vec::with_capacity(n_shards);
        for i in 0..n_shards {
            let slots_here = if i + 1 < n_shards {
                slots_per_shard
            } else {
                total_slots - i * slots_per_shard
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
            total_slots,
            slot_bytes,
            gate_off,
            up_off,
            down_off,
            tags: vec![None; total_slots],
            lru: vec![0; total_slots],
            map: HashMap::new(),
            clock: 1,
            stage_buf: ctx.buffer(
                "expert-stage",
                32 * 1024 * 1024,
                wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::STORAGE,
            ),
            stage_data: Vec::with_capacity(16 * 1024 * 1024),
            total_requests: 0,
            total_hits: 0,
        })
    }

    /// 命中次数占比（累计）。
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total_requests == 0 {
            return 0.0;
        }
        self.total_hits as f64 / self.total_requests.max(1) as f64
    }

    /// 中转缓冲引用。
    #[must_use]
    pub const fn stage_buffer(&self) -> &wgpu::Buffer {
        &self.stage_buf
    }

    /// 总槽位数。
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.total_slots
    }

    fn locate(&self, slot: usize) -> (&wgpu::Buffer, u64) {
        let shard = slot / self.slots_per_shard;
        let local = slot % self.slots_per_shard;
        let base = u64::try_from(local).unwrap_or(0) * self.slot_bytes;
        (&self.pool_bufs[shard], base)
    }

    /// 为当前层选中专家做命中查询、冷槽淘汰与权重上传。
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
        self.clock = self.clock.wrapping_add(1);
        let mut hits = Vec::new();
        let mut cold = Vec::new();
        let mut reserved: Vec<usize> = Vec::new();

        for &(e, w) in selected {
            if let Some(&slot) = self.map.get(&(layer, e))
                && self.tags.get(slot).copied().flatten() == Some((layer, e))
            {
                if let Some(slot_lru) = self.lru.get_mut(slot) {
                    *slot_lru = self.clock;
                }
                reserved.push(slot);
                hits.push(HotHit { slot, weight: w });
                continue;
            }
            cold.push((e, w));
        }

        let hits_before = hits.len();
        let mut new_assignments: Vec<(usize, usize, f32)> = Vec::new();
        for (e, w) in cold.drain(..) {
            let mut victim: Option<usize> = None;
            for s in 0..self.tags.len() {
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
            let Some(slot) = victim else {
                return Err(EngineError::new("显存专家槽全部在本层保留中，无可用淘汰槽"));
            };
            reserved.push(slot);
            new_assignments.push((slot, e, w));
        }

        self.stage_data.clear();
        let mut uploads = Vec::with_capacity(new_assignments.len());
        for (slot, e, _) in &new_assignments {
            let slot_usize = *slot;
            let exp = *e;
            if let Some(old_tag) = self.tags[slot_usize] {
                self.map.remove(&old_tag);
            }
            self.tags[slot_usize] = Some((layer, exp));
            self.map.insert((layer, exp), slot_usize);
            if let Some(l) = self.lru.get_mut(slot_usize) {
                *l = self.clock;
            }

            let g_off = exp_off(exp, &ex.gate)?;
            let u_off = exp_off(exp, &ex.up)?;
            let d_off = exp_off(exp, &ex.down)?;
            let g_bytes = gguf.tensor_data_at(
                ex.gate.info.file_idx,
                ex.gate.info.abs_offset + g_off,
                ex.gate.expert_bytes,
            )?;
            let u_bytes = gguf.tensor_data_at(
                ex.up.info.file_idx,
                ex.up.info.abs_offset + u_off,
                ex.up.expert_bytes,
            )?;
            let d_bytes = gguf.tensor_data_at(
                ex.down.info.file_idx,
                ex.down.info.abs_offset + d_off,
                ex.down.expert_bytes,
            )?;
            let stage_off = u64::try_from(self.stage_data.len())
                .map_err(|_| EngineError::new("中转偏移溢出"))?;
            self.stage_data.extend_from_slice(g_bytes);
            self.stage_data.extend_from_slice(u_bytes);
            self.stage_data.extend_from_slice(d_bytes);
            uploads.push(UploadSpan {
                slot: slot_usize,
                stage_off,
                gate_len: u64::try_from(g_bytes.len()).map_err(|_| EngineError::new("长度溢出"))?,
                up_len: u64::try_from(u_bytes.len()).map_err(|_| EngineError::new("长度溢出"))?,
                down_len: u64::try_from(d_bytes.len()).map_err(|_| EngineError::new("长度溢出"))?,
            });
        }
        if self.stage_data.len() > 32 * 1024 * 1024 {
            return Err(EngineError::new("单层专家上传超出中转缓冲容量"));
        }
        if !self.stage_data.is_empty() {
            ctx.write_bytes(&self.stage_buf, 0, &self.stage_data);
        }

        for (slot, _, w) in new_assignments {
            hits.push(HotHit { slot, weight: w });
        }

        // 重新按原始 selected 顺序排列命中项对应的权重在 sum_w 中与专家槽对应
        self.total_requests += u64::try_from(selected.len()).unwrap_or(0);
        self.total_hits += u64::try_from(hits_before).unwrap_or(0);
        Ok(CachePlan {
            hits,
            cold,
            uploads,
        })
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
}

fn exp_off(e: usize, mat: &crate::model::weights::HostMat) -> Result<u64, EngineError> {
    let en = u64::try_from(e).map_err(|_| EngineError::new("专家编号溢出"))?;
    let eb = u64::try_from(mat.expert_bytes).map_err(|_| EngineError::new("专家字节溢出"))?;
    Ok(en * eb)
}
