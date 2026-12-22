//! 预填充的路由专家 CPU 聚合计算。

use super::{ForwardModel, PrefillWorkspace, u64_of};
use crate::error::EngineError;
use nihility_iq_gguf::quant;
use rayon::prelude::*;

impl ForwardModel {
    pub(super) fn compute_moe_cpu_b(
        &self,
        il: usize,
        cur_bytes: &[u8],
        topk_bytes: &[u8],
        t_len: usize,
        ws: &mut PrefillWorkspace,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden;
        let k = self.cfg.n_expert_used;
        let n_exp = self.cfg.n_expert;
        let ex = &self.layers[il].experts;
        let cur_f: &[f32] = bytemuck::try_cast_slice(cur_bytes)
            .map_err(|_| EngineError::new("专家输入对齐失败"))?;
        let top_u: &[u32] = bytemuck::try_cast_slice(topk_bytes)
            .map_err(|_| EngineError::new("路由输出对齐失败"))?;
        if cur_f.len() < t_len * hidden || top_u.len() < t_len * 16 {
            return Err(EngineError::new("路由读回长度不足"));
        }
        let total_assign = t_len * k;
        let mut counts = vec![0usize; n_exp];
        for t in 0..t_len {
            for j in 0..k {
                let e = usize::try_from(top_u[t * 16 + 8 + j])
                    .map_err(|_| EngineError::new("专家编号溢出"))?;
                if e >= n_exp {
                    return Err(EngineError::new(format!("路由专家编号越界 {e}")));
                }
                counts[e] += 1;
            }
        }
        ws.moe_starts.resize(n_exp + 1, 0);
        ws.moe_starts[0] = 0;
        for e in 0..n_exp {
            ws.moe_starts[e + 1] = ws.moe_starts[e] + counts[e];
        }
        let mut cursor = ws.moe_starts.clone();
        ws.moe_tok_of.resize(total_assign, 0);
        ws.moe_w_of.resize(total_assign, 0.0);
        ws.moe_tok_pos.resize(total_assign, 0);
        for t in 0..t_len {
            for j in 0..k {
                let e = usize::try_from(top_u[t * 16 + 8 + j])
                    .map_err(|_| EngineError::new("专家编号溢出"))?;
                let pos = cursor[e];
                cursor[e] += 1;
                ws.moe_tok_of[pos] = t;
                ws.moe_w_of[pos] = f32::from_bits(top_u[t * 16 + j]);
                ws.moe_tok_pos[t * k + j] =
                    u32::try_from(pos).map_err(|_| EngineError::new("位置溢出"))?;
            }
        }
        const BT: usize = 16;
        ws.moe_blocks.clear();
        for e in 0..n_exp {
            let a0 = ws.moe_starts[e];
            let a1 = ws.moe_starts[e + 1];
            let mut p = a0;
            while p < a1 {
                let q = (p + BT).min(a1);
                ws.moe_blocks.push((e, p, q));
                p = q;
            }
        }
        ws.moe_enc.resize(total_assign, 0);
        for (bi, &(_, b0, b1)) in ws.moe_blocks.iter().enumerate() {
            for (li, a) in (b0..b1).enumerate() {
                let bi_u = u32::try_from(bi).map_err(|_| EngineError::new("块号溢出"))?;
                let li_u = u32::try_from(li).map_err(|_| EngineError::new("行号溢出"))?;
                ws.moe_enc[a] = (bi_u << 16) | li_u;
            }
        }
        let n_blocks = ws.moe_blocks.len();
        while ws.moe_block_outs.len() < n_blocks {
            ws.moe_block_outs.push(Vec::new());
        }

        let nff = ex.gate.rows;
        let gguf = &self.gguf;
        let blocks_ref = &ws.moe_blocks[..n_blocks];
        let tok_ref = &ws.moe_tok_of[..total_assign];
        let w_ref = &ws.moe_w_of[..total_assign];
        ws.moe_block_outs[..n_blocks]
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(bi, buf)| -> Result<(), EngineError> {
                let &(e, b0, b1) = &blocks_ref[bi];
                let n_e = b1 - b0;
                buf.clear();
                buf.resize(n_e * hidden, 0.0);
                with_moe_scratch(n_e, nff, |xin, gv, uv, av| {
                    xin.clear();
                    for &t in &tok_ref[b0..b1] {
                        xin.extend_from_slice(&cur_f[t * hidden..(t + 1) * hidden]);
                    }
                    let e_u = u64::try_from(e).map_err(|_| EngineError::new("专家编号溢出"))?;
                    let g_eb = ex.gate.expert_bytes;
                    let u_eb = ex.up.expert_bytes;
                    let d_eb = ex.down.expert_bytes;
                    let g_u64 = u64_of(g_eb)?;
                    let u_u64 = u64_of(u_eb)?;
                    let d_u64 = u64_of(d_eb)?;
                    let g_bytes = gguf.tensor_data_at(
                        ex.gate.info.file_idx,
                        ex.gate.info.abs_offset + e_u * g_u64,
                        g_eb,
                    )?;
                    let u_bytes = gguf.tensor_data_at(
                        ex.up.info.file_idx,
                        ex.up.info.abs_offset + e_u * u_u64,
                        u_eb,
                    )?;
                    let d_bytes = gguf.tensor_data_at(
                        ex.down.info.file_idx,
                        ex.down.info.abs_offset + e_u * d_u64,
                        d_eb,
                    )?;
                    quant::matmul_multi(
                        ex.gate.info.dtype,
                        g_bytes,
                        ex.gate.ne0,
                        ex.gate.rows,
                        xin,
                        n_e,
                        gv,
                    )?;
                    quant::matmul_multi(
                        ex.up.info.dtype,
                        u_bytes,
                        ex.up.ne0,
                        ex.up.rows,
                        xin,
                        n_e,
                        uv,
                    )?;
                    for (li, a) in (b0..b1).enumerate() {
                        let w = w_ref[a];
                        for j in 0..nff {
                            let gi = gv[li * nff + j];
                            av[li * nff + j] = (gi / (1.0 + (-gi).exp())) * uv[li * nff + j] * w;
                        }
                    }
                    quant::matmul_multi(
                        ex.down.info.dtype,
                        d_bytes,
                        ex.down.ne0,
                        ex.down.rows,
                        av,
                        n_e,
                        buf,
                    )?;
                    Ok(())
                })
            })?;

        ws.moe_routed_cpu.resize(t_len * hidden, 0.0);
        let blocks_out = &ws.moe_block_outs[..n_blocks];
        let enc = &ws.moe_enc;
        let tok_pos = &ws.moe_tok_pos;
        ws.moe_routed_cpu
            .par_chunks_mut(hidden)
            .enumerate()
            .for_each(|(t, row)| {
                row.fill(0.0);
                for j in 0..k {
                    let pos = usize::try_from(tok_pos[t * k + j]).unwrap_or(0);
                    let code = enc[pos];
                    let bi = usize::try_from(code >> 16).unwrap_or(0);
                    let li = usize::try_from(code & 0xFFFF).unwrap_or(0);
                    let vals = &blocks_out[bi];
                    let vb = &vals[li * hidden..(li + 1) * hidden];
                    for d in 0..hidden {
                        row[d] += vb[d];
                    }
                }
            });
        Ok(())
    }
}

struct MoeTls {
    xin: Vec<f32>,
    gv: Vec<f32>,
    uv: Vec<f32>,
    av: Vec<f32>,
}

thread_local! {
    static MOE_TLS: std::cell::RefCell<MoeTls> = const {
        std::cell::RefCell::new(MoeTls { xin: Vec::new(), gv: Vec::new(), uv: Vec::new(), av: Vec::new() })
    };
}

fn with_moe_scratch<T>(
    n_e: usize,
    nff: usize,
    f: impl FnOnce(&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>) -> T,
) -> T {
    MOE_TLS.with(|cell| {
        let mut b = cell.borrow_mut();
        b.xin.clear();
        b.gv.resize(n_e * nff, 0.0);
        b.uv.resize(n_e * nff, 0.0);
        b.av.resize(n_e * nff, 0.0);
        let MoeTls { xin, gv, uv, av } = &mut *b;
        f(xin, gv, uv, av)
    })
}
