//! PLE NF4 嵌入表随机行读取与哈希（pread 精确读，避免 readahead 放大）。

use crate::error::EngineError;
use half::bf16;
use nihility_iq_ze::read_at_exact;
use std::fs::File;
use std::path::Path;

const NUM_SHARDS: usize = 128;
const NUM_HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const ROW_PACKED: usize = HEAD_DIM / 2;

pub struct PleShard {
    w: File,
    abs: File,
    qmap: [f32; 16],
    rows: u64,
}

impl std::fmt::Debug for PleShard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleShard")
            .field("rows", &self.rows)
            .finish()
    }
}

#[derive(Debug)]
pub struct PleStore {
    shards: Vec<PleShard>,
    multipliers: [i64; 3],
    offsets: [i64; 16],
    vocab_sizes: [i64; 16],
    eos_i64: i64,
    rows_per_shard: u64,
}

impl PleStore {
    pub fn open(
        dir: &Path,
        multipliers: &[i64],
        offsets: &[i64],
        vocab_sizes: &[i64],
        eos: i64,
    ) -> Result<Self, EngineError> {
        let pdir = dir.join("ple_nf4");
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for s in 0..NUM_SHARDS {
            let wp = pdir.join(format!("shard_{s}.weight"));
            let ap = pdir.join(format!("shard_{s}.absmax"));
            let wf = File::open(&wp)?;
            let af = File::open(&ap)?;
            let w = wf;
            let abs = af;
            let qraw = std::fs::read(pdir.join(format!("shard_{s}.quant_map")))?;
            if qraw.len() != 64 {
                return Err(EngineError::new("PLE quant_map 大小异常"));
            }
            let mut qmap = [0f32; 16];
            for (i, c) in qraw.as_chunks::<4>().0.iter().enumerate() {
                if let Some(dst) = qmap.get_mut(i) {
                    *dst = f32::from_le_bytes(*c);
                }
            }
            let wsize = w.metadata()?.len();
            let row_packed_u64 =
                u64::try_from(ROW_PACKED).map_err(|_| EngineError::new("行宽转换溢出"))?;
            if !wsize.is_multiple_of(row_packed_u64) {
                return Err(EngineError::new("PLE 分片行宽不整除"));
            }
            let rows = wsize / row_packed_u64;
            shards.push(PleShard { w, abs, qmap, rows });
        }
        if multipliers.len() != 3 || offsets.len() != 16 || vocab_sizes.len() != 16 {
            return Err(EngineError::new("PLE 哈希元数据维度异常"));
        }
        let rows_per_shard = shards[0].rows;
        let mut m = [0i64; 3];
        m.copy_from_slice(&multipliers[..3]);
        let mut o = [0i64; 16];
        o.copy_from_slice(&offsets[..16]);
        let mut v = [0i64; 16];
        v.copy_from_slice(&vocab_sizes[..16]);
        Ok(Self {
            shards,
            multipliers: m,
            offsets: o,
            vocab_sizes: v,
            eos_i64: eos,
            rows_per_shard,
        })
    }

    fn one_id(
        &self,
        tokens: &[u32],
        seg_start: usize,
        pos: usize,
    ) -> Result<[u64; 16], EngineError> {
        let e64 = u64::try_from(self.eos_i64).map_err(|_| EngineError::new("EOS 值非法"))?;
        let s0 = tokens.get(pos).copied().map(u64::from).unwrap_or(e64);
        let s1 = match pos.checked_sub(1) {
            Some(prev) if prev >= seg_start => u64::from(tokens[prev]),
            _ => e64,
        };
        let s2 = match pos.checked_sub(2) {
            Some(prev) if prev >= seg_start => u64::from(tokens[prev]),
            _ => e64,
        };
        let m0 = i64::try_from(s0)
            .unwrap_or(i64::MAX)
            .wrapping_mul(self.multipliers[0]);
        let m1 = i64::try_from(s1)
            .unwrap_or(i64::MAX)
            .wrapping_mul(self.multipliers[1]);
        let m2 = i64::try_from(s2)
            .unwrap_or(i64::MAX)
            .wrapping_mul(self.multipliers[2]);
        let mixed2 = m0 ^ m1;
        let mixed3 = m0 ^ m1 ^ m2;
        let mut out = [0u64; 16];
        for h in 0..16 {
            let mix = if h < 8 { mixed2 } else { mixed3 };
            let row = mix.rem_euclid(self.vocab_sizes[h]) + self.offsets[h];
            out[h] = u64::try_from(row).map_err(|_| EngineError::new("PLE 行号溢出"))?;
        }
        Ok(out)
    }

    fn dequant_head(&self, row_id: u64, out_le: &mut [u8]) -> Result<(), EngineError> {
        let shard_idx_u64 = row_id / self.rows_per_shard;
        let mut s =
            usize::try_from(shard_idx_u64).map_err(|_| EngineError::new("PLE 分片号溢出"))?;
        if s >= NUM_SHARDS {
            s = NUM_SHARDS - 1;
        }
        let shard = &self.shards[s];
        let row_in_shard = row_id % self.rows_per_shard;
        if row_in_shard >= shard.rows {
            return Err(EngineError::new("PLE 行号超出分片行数"));
        }
        let w_off = usize::try_from(row_in_shard)
            .map_err(|_| EngineError::new("PLE 行号转换溢出"))?
            .checked_mul(ROW_PACKED)
            .ok_or_else(|| EngineError::new("PLE 行偏移溢出"))?;
        let a_off = w_off / ROW_PACKED * 16;
        let mut packed = [0u8; ROW_PACKED];
        let mut scales = [0f32; 4];
        read_at_exact(
            &shard.w,
            &mut packed,
            u64::try_from(w_off).map_err(|_| EngineError::new("偏移转换溢出"))?,
        )?;
        read_at_exact(
            &shard.abs,
            bytemuck::cast_slice_mut(&mut scales),
            u64::try_from(a_off).map_err(|_| EngineError::new("偏移转换溢出"))?,
        )?;
        for (b, byte) in packed.iter().enumerate() {
            let hi = usize::from((byte >> 4) & 0x0F);
            let lo = usize::from(byte & 0x0F);
            let e0 = 2 * b;
            let scale = scales[e0 / 32];
            out_le[e0 * 2..e0 * 2 + 2]
                .copy_from_slice(&bf16::from_f32(shard.qmap[hi] * scale).to_le_bytes());
            out_le[e0 * 2 + 2..e0 * 2 + 4]
                .copy_from_slice(&bf16::from_f32(shard.qmap[lo] * scale).to_le_bytes());
        }
        Ok(())
    }

    pub fn dequant_range(
        &self,
        full_tokens: &[u32],
        start_pos: usize,
        count: usize,
        out_bf16_le: &mut [u8],
    ) -> Result<(), EngineError> {
        if count == 0 {
            return Ok(());
        }
        if full_tokens.len() < start_pos + count {
            return Err(EngineError::new("PLE token 历史长度不足"));
        }
        let row_bytes = NUM_HEADS * HEAD_DIM * 2;
        let need_bytes = count
            .checked_mul(row_bytes)
            .ok_or_else(|| EngineError::new("PLE 输出大小溢出"))?;
        if out_bf16_le.len() < need_bytes {
            return Err(EngineError::new("PLE 输出缓冲不足"));
        }
        let eos_u32 = u32::try_from(self.eos_i64).map_err(|_| EngineError::new("EOS 值非法"))?;
        let base_seg = full_tokens[..start_pos]
            .iter()
            .rposition(|&t| t == eos_u32)
            .map_or(0, |i| i + 1);
        let mut seg_starts = vec![0usize; count];
        let mut cur_seg = base_seg;
        for (i, &t) in full_tokens[start_pos..start_pos + count].iter().enumerate() {
            seg_starts[i] = cur_seg;
            if t == eos_u32 {
                cur_seg = i + start_pos + 1;
            }
        }

        let n_threads = 8usize.min(count).max(1);
        let per_thread = count.div_ceil(n_threads);
        std::thread::scope(|s| -> Result<(), EngineError> {
            let mut handles = Vec::with_capacity(n_threads);
            for (ti, chunk) in out_bf16_le[..need_bytes]
                .chunks_mut(per_thread * row_bytes)
                .enumerate()
            {
                let t_base = start_pos + ti * per_thread;
                let local_segs = &seg_starts
                    [ti * per_thread..(ti * per_thread + chunk.len() / row_bytes).min(count)];
                handles.push(s.spawn(move || -> Result<(), EngineError> {
                    for (off_t, (out_tok, &seg_start)) in chunk
                        .chunks_exact_mut(row_bytes)
                        .zip(local_segs.iter())
                        .enumerate()
                    {
                        let pos = t_base + off_t;
                        let ids = self.one_id(full_tokens, seg_start, pos)?;
                        for (h, rid) in ids.iter().enumerate() {
                            let doff = h * HEAD_DIM * 2;
                            self.dequant_head(*rid, &mut out_tok[doff..doff + HEAD_DIM * 2])?;
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| EngineError::new("PLE 读取线程异常退出"))??;
            }
            Ok(())
        })?;
        Ok(())
    }
}
