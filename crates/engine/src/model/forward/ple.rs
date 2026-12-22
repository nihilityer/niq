//! PLE 哈希嵌入与门控卷积前向。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

impl ForwardModel {
    pub(super) fn ple_ops(&self, b: &mut GpuBatch, token: u32) -> Result<(), EngineError> {
        let Some(ple_w) = &self.ple_w else {
            return Ok(());
        };
        let Some(ple_info) = &self.ple_info else {
            return Ok(());
        };
        let Some(state_buf) = &self.ple_state else {
            return Ok(());
        };

        let row_ids = self.ple_rows(token)?;
        let n_heads = row_ids.len();
        let mut packed = vec![0u8; n_heads * self.ple_row_bytes];
        for (i, r) in row_ids.iter().enumerate() {
            let off = r
                .checked_mul(
                    u64::try_from(self.ple_row_bytes).map_err(|_| EngineError::new("行宽溢出"))?,
                )
                .ok_or_else(|| EngineError::new("PLE 偏移溢出"))?;
            let slice = self.gguf.tensor_data_at(
                ple_info.file_idx,
                ple_info.abs_offset + off,
                self.ple_row_bytes,
            )?;
            packed[i * self.ple_row_bytes..(i + 1) * self.ple_row_bytes].copy_from_slice(slice);
        }
        self.ctx.write_bytes(&self.sc.ple_packed, 0, &packed);

        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let hc_dim = hidden * hc;
        let hist_slots = (self.cfg.ple_conv_kernel - 1) * self.cfg.ple_ngram_size;
        let dilation = self.cfg.ple_ngram_size;
        let emb_elems = n_heads * self.cfg.ple_head_dim;

        self.ops.ple_unpack(
            b,
            &self.sc.ple_packed,
            &self.sc.ple_emb,
            0,
            emb_elems,
            self.ple_row_bytes,
            self.cfg.ple_head_dim,
        )?;
        ple_w.key.gemv(
            &self.ops,
            b,
            &self.sc.ple_emb,
            0,
            &self.sc.ple_k,
            0,
            0,
            ple_w.key.rows,
        )?;
        ple_w.value.gemv(
            &self.ops,
            b,
            &self.sc.ple_emb,
            0,
            &self.sc.ple_v,
            0,
            0,
            ple_w.value.rows,
        )?;
        self.ops.rmsnorm(
            b,
            &self.sc.ple_k,
            0,
            &ple_w.norm_key,
            0,
            hidden,
            &self.sc.ple_kn,
            0,
            hidden,
            hc,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.rmsnorm(
            b,
            &self.sc.res_hc,
            0,
            &ple_w.norm_query,
            0,
            hidden,
            &self.sc.ple_qn,
            0,
            hidden,
            hc,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.ple_gate(
            b,
            &self.sc.ple_kn,
            &self.sc.ple_qn,
            &self.sc.ple_v,
            &self.sc.ple_gated,
            hidden,
            hc,
        )?;
        self.ops.rmsnorm(
            b,
            &self.sc.ple_gated,
            0,
            &ple_w.norm_conv,
            0,
            hidden,
            &self.sc.ple_gn,
            0,
            hidden,
            hc,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.ple_conv(
            b,
            &self.sc.ple_gn,
            &ple_w.conv_w,
            state_buf,
            &self.sc.ple_co,
            hc_dim,
            hist_slots,
            dilation,
        )?;
        self.ops.ple_add_back(
            b,
            &self.sc.res_hc,
            &self.sc.ple_gated,
            &self.sc.ple_co,
            hc_dim,
        )?;
        Ok(())
    }

    fn ple_rows(&self, token: u32) -> Result<Vec<u64>, EngineError> {
        let n_gram = self.cfg.ple_ngram_size;
        let per_gram = self.cfg.ple_heads_per_ngram;
        let eos = u64::from(self.cfg.ple_eos_id);
        let len = self.history.len();
        let mut ctxw = vec![eos; n_gram];
        ctxw[0] = u64::from(token);
        let mut cut = false;
        for (s, slot) in ctxw.iter_mut().enumerate().take(n_gram).skip(1) {
            let prev = if cut || s > len {
                None
            } else {
                self.history.get(len - s).copied().map(u64::from)
            };
            match prev {
                Some(t) if t != eos => *slot = t,
                _ => {
                    cut = true;
                    *slot = eos;
                }
            }
        }
        let mut out = Vec::with_capacity((n_gram - 1) * per_gram);
        for n in 2..=n_gram {
            let mut mixed = ctxw[0].wrapping_mul(self.cfg.ple_multipliers[0]);
            for (j, item) in ctxw.iter().enumerate().take(n).skip(1) {
                mixed ^= item.wrapping_mul(self.cfg.ple_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base + g;
                let row = (mixed % self.cfg.ple_vocab_sizes[hi]) + self.cfg.ple_offsets[hi];
                out.push(row);
            }
        }
        Ok(out)
    }
}
