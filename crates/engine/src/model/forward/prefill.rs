//! 长上下文分块批量预填充（GPU GEMM + CPU 专家聚合计算）。

mod layers;
mod moe_cpu;

use super::ple::ple_rows_from_hist;
use super::{ForwardModel, mk_buf};
use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::gpu::context::GpuContext;
use nihility_iq_gguf::quant;

pub(super) const UBATCH: usize = 1024;
pub(super) const SEL_STRIDE: usize = 2080;

#[derive(Debug)]
pub(super) struct PrefillWorkspace {
    ubatch: usize,
    max_pools: usize,
    ple_bytes_tok: usize,
    ple_emb_tok: usize,
    res_hc: wgpu::Buffer,
    xn: wgpu::Buffer,
    gate: wgpu::Buffer,
    lo_inj: wgpu::Buffer,
    inject: wgpu::Buffer,
    cur: wgpu::Buffer,
    block_out: wgpu::Buffer,
    qkvz: wgpu::Buffer,
    ba: wgpu::Buffer,
    conv_out: wgpu::Buffer,
    q_l2: wgpu::Buffer,
    k_l2: wgpu::Buffer,
    bg: wgpu::Buffer,
    core: wgpu::Buffer,
    ncore: wgpu::Buffer,
    q_full: wgpu::Buffer,
    q: wgpu::Buffer,
    q_n: wgpu::Buffer,
    gate_q: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    k_n: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    ik: wgpu::Buffer,
    pool_tmp: wgpu::Buffer,
    iq: wgpu::Buffer,
    iq_n: wgpu::Buffer,
    scores: wgpu::Buffer,
    flags: wgpu::Buffer,
    sel_buf: wgpu::Buffer,
    router_logits: wgpu::Buffer,
    topk_pack: wgpu::Buffer,
    s_gate: wgpu::Buffer,
    s_up: wgpu::Buffer,
    s_down_raw: wgpu::Buffer,
    s_logit: wgpu::Buffer,
    shared_out: wgpu::Buffer,
    routed_out: wgpu::Buffer,
    ple_packed: wgpu::Buffer,
    ple_emb: wgpu::Buffer,
    ple_k: wgpu::Buffer,
    ple_v: wgpu::Buffer,
    ple_kn: wgpu::Buffer,
    ple_qn: wgpu::Buffer,
    ple_gated: wgpu::Buffer,
    ple_gn: wgpu::Buffer,
    ple_co: wgpu::Buffer,
    pf_staging: wgpu::Buffer,
    moe_starts: Vec<usize>,
    moe_tok_of: Vec<usize>,
    moe_w_of: Vec<f32>,
    moe_blocks: Vec<(usize, usize, usize)>,
    moe_block_outs: Vec<Vec<f32>>,
    moe_enc: Vec<u32>,
    moe_tok_pos: Vec<u32>,
    moe_routed_cpu: Vec<f32>,
}

impl PrefillWorkspace {
    fn new(
        ctx: &GpuContext,
        cfg: &ModelConfig,
        max_ctx: usize,
        ubatch: usize,
        ple_row_bytes: usize,
    ) -> Result<Self, EngineError> {
        let hidden = cfg.hidden;
        let hc_dim = hidden * cfg.hc_count;
        let hc_inter = cfg.moe_inter;
        let ssize = cfg.ssm_state_size;
        let val_dim = cfg.ssm_v_heads * ssize;
        let q_elems = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let ik_dim = cfg.indexer_head_dim;
        let qkv_rows = 2 * cfg.ssm_k_heads * ssize + 2 * val_dim;
        let conv_ch = 2 * cfg.ssm_k_heads * ssize + val_dim;
        let max_pools = max_ctx / 4 + 8;
        let ple_nheads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        let ple_bytes_tok = ple_nheads * ple_row_bytes;
        let ple_emb_tok = ple_nheads * cfg.ple_head_dim;
        let stg_bytes = ubatch * (hidden * 4 + 64);
        let stor = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let u64b = |n: usize| u64::try_from(n).map_err(|_| EngineError::new("预填充缓冲大小溢出"));
        Ok(Self {
            ubatch,
            max_pools,
            ple_bytes_tok,
            ple_emb_tok,
            res_hc: mk_buf(ctx, "pf-res-hc", ubatch * hc_dim),
            xn: mk_buf(ctx, "pf-xn", ubatch * hc_dim),
            gate: mk_buf(ctx, "pf-gate", ubatch * hc_dim),
            lo_inj: mk_buf(ctx, "pf-lo-inj", ubatch * 512),
            inject: mk_buf(ctx, "pf-inject", ubatch * cfg.hc_count),
            cur: mk_buf(ctx, "pf-cur", ubatch * hidden),
            block_out: mk_buf(ctx, "pf-block-out", ubatch * hidden),
            qkvz: mk_buf(ctx, "pf-qkvz", ubatch * qkv_rows),
            ba: mk_buf(ctx, "pf-ba", ubatch * cfg.ssm_v_heads * 2),
            conv_out: mk_buf(ctx, "pf-conv-out", ubatch * conv_ch),
            q_l2: mk_buf(ctx, "pf-q-l2", ubatch * cfg.ssm_k_heads * ssize),
            k_l2: mk_buf(ctx, "pf-k-l2", ubatch * cfg.ssm_k_heads * ssize),
            bg: mk_buf(ctx, "pf-bg", ubatch * cfg.ssm_v_heads * 2),
            core: mk_buf(ctx, "pf-core", ubatch * val_dim),
            ncore: mk_buf(ctx, "pf-ncore", ubatch * val_dim),
            q_full: mk_buf(ctx, "pf-q-full", ubatch * q_elems * 2),
            q: mk_buf(ctx, "pf-q", ubatch * q_elems),
            q_n: mk_buf(ctx, "pf-q-n", ubatch * q_elems),
            gate_q: mk_buf(ctx, "pf-gate-q", ubatch * q_elems),
            k_buf: mk_buf(ctx, "pf-k-buf", ubatch * kv_dim),
            k_n: mk_buf(ctx, "pf-k-n", ubatch * kv_dim),
            v_buf: mk_buf(ctx, "pf-v-buf", ubatch * kv_dim),
            attn_out: mk_buf(ctx, "pf-attn-out", ubatch * q_elems),
            ik: mk_buf(ctx, "pf-ik", ubatch * ik_dim),
            pool_tmp: mk_buf(ctx, "pf-pool-tmp", (ubatch / 4 + 4) * ik_dim),
            iq: mk_buf(ctx, "pf-iq", ubatch * cfg.indexer_n_head * ik_dim),
            iq_n: mk_buf(ctx, "pf-iq-n", ubatch * cfg.indexer_n_head * ik_dim),
            scores: mk_buf(ctx, "pf-scores", ubatch * max_pools),
            flags: mk_buf(ctx, "pf-flags", ubatch * max_pools),
            sel_buf: ctx.buffer("pf-sel", u64b((ubatch * (SEL_STRIDE + 1)) * 4 + 64)?, stor),
            router_logits: mk_buf(ctx, "pf-router-logits", ubatch * cfg.n_expert),
            topk_pack: ctx.buffer("pf-topk-pack", u64b(ubatch * 64)?, stor),
            s_gate: mk_buf(ctx, "pf-s-gate", ubatch * hc_inter),
            s_up: mk_buf(ctx, "pf-s-up", ubatch * hc_inter),
            s_down_raw: mk_buf(ctx, "pf-s-down", ubatch * hidden),
            s_logit: mk_buf(ctx, "pf-s-logit", ubatch),
            shared_out: mk_buf(ctx, "pf-shared-out", ubatch * hidden),
            routed_out: mk_buf(ctx, "pf-routed-out", ubatch * hidden),
            ple_packed: ctx.buffer("pf-ple-packed", u64b(ubatch * ple_bytes_tok)?, stor),
            ple_emb: mk_buf(ctx, "pf-ple-emb", ubatch * ple_emb_tok),
            ple_k: mk_buf(ctx, "pf-ple-k", ubatch * hc_dim),
            ple_v: mk_buf(ctx, "pf-ple-v", ubatch * hidden),
            ple_kn: mk_buf(ctx, "pf-ple-kn", ubatch * hc_dim),
            ple_qn: mk_buf(ctx, "pf-ple-qn", ubatch * hc_dim),
            ple_gated: mk_buf(ctx, "pf-ple-gated", ubatch * hc_dim),
            ple_gn: mk_buf(ctx, "pf-ple-gn", ubatch * hc_dim),
            ple_co: mk_buf(ctx, "pf-ple-co", ubatch * hc_dim),
            pf_staging: ctx.buffer(
                "pf-staging",
                u64b(stg_bytes)?,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            moe_starts: vec![0usize; cfg.n_expert + 1],
            moe_tok_of: Vec::new(),
            moe_w_of: Vec::new(),
            moe_blocks: Vec::new(),
            moe_block_outs: Vec::with_capacity(2048),
            moe_enc: Vec::new(),
            moe_tok_pos: Vec::new(),
            moe_routed_cpu: Vec::new(),
        })
    }
}

impl ForwardModel {
    pub(super) fn prefill_batched(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::new("预填充 token 序列为空"));
        }
        if self.history.len() + tokens.len() > self.max_ctx {
            return Err(EngineError::new(format!("上下文超出上限 {}", self.max_ctx)));
        }
        let ws_owned = match self.pf_ws.take() {
            Some(w) if w.max_pools >= self.max_ctx / 4 + 8 => w,
            _ => PrefillWorkspace::new(
                &self.ctx,
                &self.cfg,
                self.max_ctx,
                UBATCH,
                self.ple_row_bytes,
            )?,
        };
        let gguf = self.gguf.clone();
        let emb_tensor = gguf.tensor_data("token_embd.weight")?;
        let ne0 =
            usize::try_from(self.token_info.ne0()).map_err(|_| EngineError::new("嵌入宽度溢出"))?;
        let row_b = usize::try_from(self.token_info.dtype.row_bytes(self.token_info.ne0())?)
            .map_err(|_| EngineError::new("嵌入行宽溢出"))?;
        self.pf_gpu_ms = 0.0;
        self.pf_cpu_moe_ms = 0.0;
        let pos0 = self.history.len();
        let res = self.run_prefill_chunks(tokens, pos0, ws_owned, emb_tensor, ne0, row_b);
        match res {
            Ok((ws, logits)) => {
                self.pf_ws = Some(ws);
                Ok(logits)
            }
            Err(e) => Err(e),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "分块预填充内部上下文")]
    fn run_prefill_chunks(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        mut ws: PrefillWorkspace,
        emb_tensor: &[u8],
        ne0: usize,
        row_b: usize,
    ) -> Result<(PrefillWorkspace, Vec<f32>), EngineError> {
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let hc_dim = hidden * hc;
        let mut hist_all = self.history.clone();
        let mut emb_hc = vec![0.0f32; ws.ubatch * hc_dim];
        let mut ple_packed = vec![0u8; ws.ubatch * ws.ple_bytes_tok];
        let mut off = 0usize;

        while off < tokens.len() {
            let t_len = (tokens.len() - off).min(ws.ubatch);
            let base_pos = pos0 + off;
            let chunk = &tokens[off..off + t_len];
            emb_hc[..t_len * hc_dim].fill(0.0);
            for (ti, &tok) in chunk.iter().enumerate() {
                let t_u = usize::try_from(tok).map_err(|_| EngineError::new("token 编号溢出"))?;
                let start = t_u * row_b;
                let mut dst = vec![0.0f32; hidden];
                quant::dequantize(
                    self.token_info.dtype,
                    &emb_tensor[start..start + row_b],
                    ne0,
                    &mut dst,
                )?;
                for c in 0..hc {
                    let o0 = (ti * hc + c) * hidden;
                    emb_hc[o0..o0 + hidden].copy_from_slice(&dst);
                }
            }
            self.ctx.write_f32(&ws.res_hc, 0, &emb_hc[..t_len * hc_dim]);
            let chunk_hist_start = hist_all.len();
            hist_all.extend_from_slice(chunk);

            for il in 0..self.cfg.n_layer {
                if self.cfg.ple_layer == Some(il) {
                    self.pack_ple_chunk(
                        &hist_all[chunk_hist_start..],
                        &hist_all[..chunk_hist_start],
                        &mut ple_packed,
                    )?;
                    self.ctx.write_bytes(
                        &ws.ple_packed,
                        0,
                        &ple_packed[..t_len * ws.ple_bytes_tok],
                    );
                }
                let mut batch = GpuBatch::new(&self.ctx);
                if il > 0 {
                    self.ops.moe_combine_b(
                        &mut batch,
                        &ws.res_hc,
                        &ws.shared_out,
                        &ws.routed_out,
                        &ws.inject,
                        hidden,
                        hc,
                        t_len,
                    )?;
                }
                if self.cfg.ple_layer == Some(il) {
                    self.append_ple_b(t_len, &ws, &mut batch)?;
                }
                self.append_hc_pre_b(
                    &ws,
                    &self.layers[il].hc_attn_norm,
                    &self.layers[il].hc_attn_down,
                    &self.layers[il].hc_attn_up,
                    t_len,
                    &mut batch,
                )?;
                self.append_attn_b(il, base_pos, t_len, &ws, &mut batch)?;
                self.ops.hc_combine_b(
                    &mut batch,
                    &ws.res_hc,
                    &ws.block_out,
                    &ws.inject,
                    hidden,
                    hc,
                    t_len,
                )?;
                self.append_hc_pre_b(
                    &ws,
                    &self.layers[il].hc_ffn_norm,
                    &self.layers[il].hc_ffn_down,
                    &self.layers[il].hc_ffn_up,
                    t_len,
                    &mut batch,
                )?;
                self.append_moe_prep_b(il, t_len, &ws, &mut batch)?;
                let cur_bytes = t_len * hidden * 4;
                let cur_u64 =
                    u64::try_from(cur_bytes).map_err(|_| EngineError::new("读回长度溢出"))?;
                let top_u64 =
                    u64::try_from(t_len * 64).map_err(|_| EngineError::new("读回长度溢出"))?;
                let t_sub = std::time::Instant::now();
                let raw = batch.submit_read2(
                    &ws.cur,
                    0,
                    cur_u64,
                    &ws.topk_pack,
                    0,
                    top_u64,
                    &ws.pf_staging,
                )?;
                self.pf_gpu_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
                let t_m = std::time::Instant::now();
                self.compute_moe_cpu_b(il, &raw[..cur_bytes], &raw[cur_bytes..], t_len, &mut ws)?;
                self.pf_cpu_moe_ms += t_m.elapsed().as_secs_f64() * 1000.0;
                self.ctx.write_f32(&ws.routed_out, 0, &ws.moe_routed_cpu);
            }

            let mut tail = GpuBatch::new(&self.ctx);
            self.ops.moe_combine_b(
                &mut tail,
                &ws.res_hc,
                &ws.shared_out,
                &ws.routed_out,
                &ws.inject,
                hidden,
                hc,
                t_len,
            )?;
            tail.copy(
                &ws.res_hc,
                u64_of((t_len - 1) * hc_dim * 4)?,
                &self.sc.res_hc,
                0,
                u64_of(hc_dim * 4)?,
            );
            self.hc_pre(
                &mut tail,
                &self.sc.res_hc,
                &self.out_norm,
                &self.out_down,
                &self.out_up,
                &self.sc.cur,
            )?;
            self.lm_head.gemv(
                &self.ops,
                &mut tail,
                &self.sc.cur,
                0,
                &self.sc.logits,
                0,
                0,
                self.lm_head.rows,
            )?;
            let vocab_bytes = u64_of(self.cfg.vocab_size * 4)?;
            let lraw =
                tail.submit_read_into(&self.sc.logits, 0, vocab_bytes, &self.read_staging)?;
            let logits: Vec<f32> = lraw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            self.history.extend_from_slice(chunk);
            off += t_len;
            if off == tokens.len() {
                return Ok((ws, logits));
            }
        }
        Err(EngineError::new("预填充未产生输出"))
    }

    fn pack_ple_chunk(
        &self,
        chunk_tokens: &[u32],
        prior_hist: &[u32],
        out: &mut [u8],
    ) -> Result<(), EngineError> {
        let Some(ple_info) = &self.ple_info else {
            return Ok(());
        };
        let rb = self.ple_row_bytes;
        let rb_u = u64_of(rb)?;
        let mut hist = prior_hist.to_vec();
        for (ti, &tok) in chunk_tokens.iter().enumerate() {
            let rows = ple_rows_from_hist(&self.cfg, &hist, tok);
            let off0 = ti * rows.len() * rb;
            for (ri, &r) in rows.iter().enumerate() {
                let r_off = r
                    .checked_mul(rb_u)
                    .ok_or_else(|| EngineError::new("PLE 偏移溢出"))?;
                let slice =
                    self.gguf
                        .tensor_data_at(ple_info.file_idx, ple_info.abs_offset + r_off, rb)?;
                let dst = off0 + ri * rb;
                out[dst..dst + rb].copy_from_slice(slice);
            }
            hist.push(tok);
        }
        Ok(())
    }
}

fn u64_of(v: usize) -> Result<u64, EngineError> {
    u64::try_from(v).map_err(|_| EngineError::new("数值转换溢出"))
}
