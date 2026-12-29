//! PLE 行级 INT8 嵌入表随机行读取与哈希（每行单次 130B `pread`）。

use crate::error::EngineError;
use crate::st::StStore;
use half::bf16;
use nihility_iq_ze::read_at_exact;
use std::fs::File;
use std::sync::Arc;

use super::types::PLE_INT8_ROW_BYTES;

const NUM_SHARDS: usize = 128;
const NUM_HEADS: usize = 16;
const HEAD_DIM: usize = 128;

pub struct PleShard {
    file: Arc<File>,
    offset: u64,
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
        st: &StStore,
        ple_prefix: &str,
        multipliers: &[i64],
        offsets: &[i64],
        vocab_sizes: &[i64],
        eos: i64,
    ) -> Result<Self, EngineError> {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for s in 0..NUM_SHARDS {
            let name = format!("{ple_prefix}ngram_embedding.shard_{s}.int8");
            let t = st.tensor(&name)?;
            if t.dtype != "U8" || t.shape.len() != 2 || t.shape[1] != PLE_INT8_ROW_BYTES {
                return Err(EngineError::new(format!(
                    "PLE INT8 张量 {name} 形状或类型异常"
                )));
            }
            let rows = u64::try_from(t.shape[0]).map_err(|_| EngineError::new("PLE 行数溢出"))?;
            shards.push(PleShard {
                file: t.file.clone(),
                offset: t.offset,
                rows,
            });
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
        let row_w_u64 =
            u64::try_from(PLE_INT8_ROW_BYTES).map_err(|_| EngineError::new("行宽溢出"))?;
        let row_off = row_in_shard
            .checked_mul(row_w_u64)
            .ok_or_else(|| EngineError::new("PLE 行偏移溢出"))?;
        let abs_off = shard
            .offset
            .checked_add(row_off)
            .ok_or_else(|| EngineError::new("PLE 绝对偏移溢出"))?;
        let mut raw = [0u8; PLE_INT8_ROW_BYTES];
        read_at_exact(&shard.file, &mut raw, abs_off)?;
        let scale = bf16::from_le_bytes([raw[HEAD_DIM], raw[HEAD_DIM + 1]]).to_f32();
        for (b, byte) in raw[..HEAD_DIM].iter().enumerate() {
            let q = f32::from(i8::from_le_bytes([*byte]));
            let dst = bf16::from_f32(q * scale).to_le_bytes();
            let o = b * 2;
            out_le[o..o + 2].copy_from_slice(&dst);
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
        if count < 8 {
            let mut cur_seg = base_seg;
            for (off_t, out_tok) in out_bf16_le[..need_bytes]
                .chunks_exact_mut(row_bytes)
                .enumerate()
            {
                let pos = start_pos + off_t;
                let seg_start = cur_seg;
                if full_tokens.get(pos).copied() == Some(eos_u32) {
                    cur_seg = pos + 1;
                }
                let ids = self.one_id(full_tokens, seg_start, pos)?;
                for (h, rid) in ids.iter().enumerate() {
                    let doff = h * HEAD_DIM * 2;
                    self.dequant_head(*rid, &mut out_tok[doff..doff + HEAD_DIM * 2])?;
                }
            }
            return Ok(());
        }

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
                let cnt = chunk.len() / row_bytes;
                let local_segs = &seg_starts[ti * per_thread..ti * per_thread + cnt];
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
