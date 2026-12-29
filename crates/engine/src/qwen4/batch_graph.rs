//! Batch decode 预录组件命令列表与动态句柄组装。

use nihility_iq_ze::{KArg, ZeEvent, ZeEventPool, ZeList};

use super::Qwen4Model;
use super::model::gdn_index;
use super::ple_fwd::PleBufs;
use super::types::*;
use crate::error::EngineError;
use nihility_iq_kernels::qwen4::ops;

const PLE_PHASE_STARTS: [usize; 18] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24, 25, 26,
];

const fn ple_phase_idx(pos: usize) -> usize {
    if pos < 9 { pos } else { 9 + pos % 9 }
}

pub struct BatchDecodeGraph {
    embed_cl: ZeList,
    ple_front_cls: Vec<ZeList>,
    ple_conv_cls: Vec<Vec<ZeList>>,
    front_cls: Vec<Vec<ZeList>>,
    gdn_row_cls: Vec<Vec<ZeList>>,
    qsa_dense_cls: Vec<Vec<ZeList>>,
    qsa_sparse_cls: Vec<Vec<ZeList>>,
    post_cls: Vec<Vec<ZeList>>,
    moe_cls: Vec<Vec<ZeList>>,
    head_cls: Vec<ZeList>,
    head_greedy_cls: Vec<ZeList>,
    pub stage_cls: Vec<ZeList>,
    pub route_ev: Vec<ZeEvent>,
    pub slots_ev: Vec<ZeEvent>,
    pub head_ev: ZeEvent,
    _ev_pool: ZeEventPool,
    ple_layer: usize,
    max_batch: usize,
}

impl std::fmt::Debug for BatchDecodeGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchDecodeGraph")
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl BatchDecodeGraph {
    pub fn build(model: &Qwen4Model) -> Result<Self, EngineError> {
        let n_layers = model.cfg.n_layer;
        let max_batch = model.max_batch;
        let ctx = &model.ctx;

        let n_ev = u32::try_from(2 * n_layers + 1).map_err(|_| EngineError::new("事件数溢出"))?;
        let ev_pool = ZeEventPool::new_host_visible(ctx, n_ev)?;
        let mut route_ev = Vec::with_capacity(n_layers);
        let mut slots_ev = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            route_ev.push(
                ev_pool
                    .create_event(u32::try_from(l).map_err(|_| EngineError::new("事件号溢出"))?)?,
            );
            slots_ev.push(ev_pool.create_event(
                u32::try_from(n_layers + l).map_err(|_| EngineError::new("事件号溢出"))?,
            )?);
        }
        let head_ev = ev_pool.create_event(
            u32::try_from(2 * n_layers).map_err(|_| EngineError::new("事件号溢出"))?,
        )?;

        let ple_layer = model.cfg.ple_layer.unwrap_or(1);
        let embed_cl = build_embed(model)?;
        let (ple_front_cls, ple_conv_cls) = build_ple_lists(model)?;

        let mut front_cls = Vec::with_capacity(max_batch);
        let mut post_cls = Vec::with_capacity(max_batch);
        let mut moe_cls = Vec::with_capacity(max_batch);
        for rows in 1..=max_batch {
            let mut fl = Vec::with_capacity(n_layers);
            let mut pl = Vec::with_capacity(n_layers);
            let mut ml = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                fl.push(record_front(model, rows, l)?);
                pl.push(record_post(model, rows, l, &route_ev[l])?);
                let moel = ctx.create_list(&model.queue)?;
                slots_ev[l].wait(&moel)?;
                moel.barrier()?;
                model.moe_routed_batch(
                    &moel,
                    l,
                    rows,
                    model.h_rw.offset_addr(l * max_batch * TOP_K * 4),
                )?;
                moel.close()?;
                ml.push(moel);
            }
            front_cls.push(fl);
            post_cls.push(pl);
            moe_cls.push(ml);
        }

        let mut gdn_row_cls = Vec::with_capacity(n_layers);
        let mut qsa_dense_cls = Vec::with_capacity(n_layers);
        let mut qsa_sparse_cls = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mut gl = Vec::new();
            let mut qd = Vec::new();
            let mut qs = Vec::new();
            for r in 0..max_batch {
                if is_qsa_layer(l) {
                    let dl = ctx.create_list(&model.queue)?;
                    model.qsa_decode_row_record(&dl, l, r, false)?;
                    dl.close()?;
                    qd.push(dl);
                    let sl = ctx.create_list(&model.queue)?;
                    model.qsa_decode_row_record(&sl, l, r, true)?;
                    sl.close()?;
                    qs.push(sl);
                } else {
                    let list = ctx.create_list(&model.queue)?;
                    let gi = gdn_index(l);
                    let head_ptr = model.d_gdn_heads.offset_addr((r * GDN_LAYERS + gi) * 4);
                    model.gdn_decode_row(
                        &list,
                        l,
                        model.slots_buf.gdn_s_slot_addr(r),
                        model.slots_buf.gdn_cs_slot_addr(r),
                        head_ptr,
                        model.bs.lin_all.offset_addr(r * GDN_ALL_DIM * 2),
                        model.bs.gdn_out.offset_addr(r * GDN_V_HEADS * GDN_D * 2),
                    )?;
                    list.close()?;
                    gl.push(list);
                }
            }
            gdn_row_cls.push(gl);
            qsa_dense_cls.push(qd);
            qsa_sparse_cls.push(qs);
        }

        let mut head_cls = Vec::with_capacity(max_batch);
        for rows in 1..=max_batch {
            let hlist = ctx.create_list(&model.queue)?;
            model.hc_pre(
                &hlist,
                &model.weights.mixer,
                model.bs.hc_bufs(),
                rows,
                false,
                (model.bs.moe_out.addr(), model.bs.inj.addr()),
            )?;
            ops::gemv(
                &hlist,
                &model.kt,
                model.weights.lm_head.addr(),
                model.bs.x.addr(),
                model.bs.logits.addr(),
                VOCAB,
                HIDDEN,
                rows,
            )?;
            hlist.copy(
                model.h_logits.addr(),
                model.bs.logits.addr(),
                rows * VOCAB * 2,
            )?;
            hlist.barrier()?;
            head_ev.signal(&hlist)?;
            hlist.close()?;
            head_cls.push(hlist);
        }

        let mut head_greedy_cls = Vec::with_capacity(max_batch);
        for rows in 1..=max_batch {
            let hlist = ctx.create_list(&model.queue)?;
            model.hc_pre(
                &hlist,
                &model.weights.mixer,
                model.bs.hc_bufs(),
                rows,
                false,
                (model.bs.moe_out.addr(), model.bs.inj.addr()),
            )?;
            ops::gemv(
                &hlist,
                &model.kt,
                model.weights.lm_head.addr(),
                model.bs.x.addr(),
                model.bs.logits.addr(),
                VOCAB,
                HIDDEN,
                rows,
            )?;
            hlist.barrier()?;
            model.kt.launch(
                &hlist,
                "niq_argmax_bf16_blk",
                to_u32(rows * ARGMAX_BLOCKS, "argmax blk grid 溢出")?,
                &[
                    KArg::Ptr(model.bs.logits.addr()),
                    KArg::Ptr(model.bs.argmax_partials.addr()),
                    KArg::I32(to_i32(VOCAB)?),
                    KArg::I32(to_i32(ARGMAX_BLOCKS)?),
                ],
            )?;
            hlist.barrier()?;
            model.kt.launch(
                &hlist,
                "niq_argmax_bf16_red",
                to_u32(rows, "argmax red grid 溢出")?,
                &[
                    KArg::Ptr(model.bs.argmax_partials.addr()),
                    KArg::Ptr(model.bs.argmax_ids.addr()),
                    KArg::Ptr(model.bs.argmax_flags.addr()),
                    KArg::I32(to_i32(ARGMAX_BLOCKS)?),
                ],
            )?;
            hlist.copy(
                model.h_logits.addr(),
                model.bs.logits.addr(),
                rows * VOCAB * 2,
            )?;
            hlist.barrier()?;
            head_ev.signal(&hlist)?;
            hlist.close()?;
            head_greedy_cls.push(hlist);
        }

        let mut stage_cls = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let cl = ctx.create_list(&model.ecache.copy_queue)?;
            cl.close()?;
            stage_cls.push(cl);
        }

        Ok(Self {
            embed_cl,
            ple_front_cls,
            ple_conv_cls,
            front_cls,
            gdn_row_cls,
            qsa_dense_cls,
            qsa_sparse_cls,
            post_cls,
            moe_cls,
            head_cls,
            head_greedy_cls,
            stage_cls,
            route_ev,
            slots_ev,
            head_ev,
            _ev_pool: ev_pool,
            ple_layer,
            max_batch,
        })
    }

    pub fn begin_token_reset(&self) -> Result<(), EngineError> {
        let mut evs: Vec<&ZeEvent> = Vec::with_capacity(self.route_ev.len() * 2 + 1);
        for l in 0..self.route_ev.len() {
            evs.push(&self.route_ev[l]);
            evs.push(&self.slots_ev[l]);
        }
        evs.push(&self.head_ev);
        ZeEvent::reset_batch_host(&evs)?;
        for cl in &self.stage_cls {
            cl.reset_idle()?;
        }
        Ok(())
    }

    pub fn token_handles(
        &self,
        positions: &[usize],
        block_topk: usize,
        all_greedy: bool,
    ) -> Vec<usize> {
        let b = positions.len();
        let mut handles = Vec::with_capacity(b * 6 * 40);
        handles.push(self.embed_cl.raw_handle());
        for l in 0..self.front_cls[0].len() {
            if l == self.ple_layer {
                handles.push(self.ple_front_cls[b - 1].raw_handle());
                for (r, &pos) in positions.iter().enumerate() {
                    handles.push(self.ple_conv_cls[r][ple_phase_idx(pos)].raw_handle());
                }
            }
            handles.push(self.front_cls[b - 1][l].raw_handle());
            for (r, &pos) in positions.iter().enumerate() {
                if is_qsa_layer(l) {
                    let sparse = (pos + 1) / BLOCK_SIZE > block_topk;
                    let h = if sparse {
                        self.qsa_sparse_cls[l][r].raw_handle()
                    } else {
                        self.qsa_dense_cls[l][r].raw_handle()
                    };
                    handles.push(h);
                } else {
                    handles.push(self.gdn_row_cls[l][r].raw_handle());
                }
            }
            handles.push(self.post_cls[b - 1][l].raw_handle());
            handles.push(self.moe_cls[b - 1][l].raw_handle());
        }
        let head = if all_greedy {
            &self.head_greedy_cls[b - 1]
        } else {
            &self.head_cls[b - 1]
        };
        handles.push(head.raw_handle());
        handles
    }
}

fn build_embed(model: &Qwen4Model) -> Result<ZeList, EngineError> {
    let list = model.ctx.create_list(&model.queue)?;
    list.copy(
        model.d_ctrl.addr(),
        model.h_ctrl.addr(),
        model.h_ctrl.size(),
    )?;
    list.copy(
        model.bs.h.addr(),
        model.h_embed.addr(),
        model.h_embed.size(),
    )?;
    list.copy(
        model.d_gdn_heads.addr(),
        model.h_gdn_heads.addr(),
        model.h_gdn_heads.size(),
    )?;
    list.copy(
        model.kv_pool.d_ptable_addr(),
        model.kv_pool.h_ptable_addr(),
        model.kv_pool.ptable_bytes(),
    )?;
    list.barrier()?;
    list.close()?;
    Ok(list)
}

fn build_ple_lists(model: &Qwen4Model) -> Result<(Vec<ZeList>, Vec<Vec<ZeList>>), EngineError> {
    let max_batch = model.max_batch;
    let mut ple_front_cls = Vec::with_capacity(max_batch);
    for rows in 1..=max_batch {
        let list = model.ctx.create_list(&model.queue)?;
        list.copy(
            model.bs.ple_emb.addr(),
            model.bs.ple_stage.addr(),
            model.bs.ple_stage.size(),
        )?;
        list.barrier()?;
        model.ple_front_batch(
            &list,
            model.bs.h.addr(),
            rows,
            PleBufs {
                emb: model.bs.ple_emb.addr(),
                key: model.bs.ple_key.addr(),
                val: model.bs.ple_val.addr(),
                kn: model.bs.ple_kn.addr(),
                qn: model.bs.ple_qn.addr(),
                conv: 0,
            },
        )?;
        list.close()?;
        ple_front_cls.push(list);
    }
    let mut ple_conv_cls = Vec::with_capacity(max_batch);
    for r in 0..max_batch {
        let mut row_lists = Vec::with_capacity(18);
        for &sp in &PLE_PHASE_STARTS {
            let list = model.ctx.create_list(&model.queue)?;
            model.ple_conv_only(
                &list,
                model.bs.h.offset_addr(r * HC_WIDTH * 2),
                sp,
                PleBufs {
                    emb: 0,
                    key: model.bs.ple_key.offset_addr(r * HC_WIDTH * 2),
                    val: 0,
                    kn: model.bs.ple_kn.offset_addr(r * HC_WIDTH * 2),
                    qn: 0,
                    conv: model.slots_buf.ple_conv_addr(r),
                },
            )?;
            list.close()?;
            row_lists.push(list);
        }
        ple_conv_cls.push(row_lists);
    }
    Ok((ple_front_cls, ple_conv_cls))
}

fn record_front(model: &Qwen4Model, rows: usize, l: usize) -> Result<ZeList, EngineError> {
    let list = model.ctx.create_list(&model.queue)?;
    let pending_y = if l == 0 { 0 } else { model.bs.moe_out.addr() };
    let pending_inj = if l == 0 { 0 } else { model.bs.inj.addr() };
    model.hc_pre(
        &list,
        &model.weights.layers[l].hc_attn,
        model.bs.hc_bufs(),
        rows,
        true,
        (pending_y, pending_inj),
    )?;
    if let Some(qw) = &model.weights.layers[l].qsa {
        ops::gemv(
            &list,
            &model.kt,
            qw.w_qkv.addr(),
            model.bs.x.addr(),
            model.bs.full_qkv.addr(),
            QSA_QKV_ROWS,
            HIDDEN,
            rows,
        )?;
        ops::gemv(
            &list,
            &model.kt,
            qw.w_idx.addr(),
            model.bs.x.addr(),
            model.bs.idx_qk.addr(),
            IDX_ROWS,
            HIDDEN,
            rows,
        )?;
    } else if let Some(gw) = &model.weights.layers[l].gdn {
        ops::gemv(
            &list,
            &model.kt,
            gw.w_lin.addr(),
            model.bs.x.addr(),
            model.bs.lin_all.addr(),
            GDN_ALL_DIM,
            HIDDEN,
            rows,
        )?;
    }
    list.close()?;
    Ok(list)
}

fn record_post(
    model: &Qwen4Model,
    rows: usize,
    l: usize,
    route_ev: &ZeEvent,
) -> Result<ZeList, EngineError> {
    let list = model.ctx.create_list(&model.queue)?;
    if let Some(qw) = &model.weights.layers[l].qsa {
        ops::gemv(
            &list,
            &model.kt,
            qw.w_o.addr(),
            model.bs.attn_out.addr(),
            model.bs.block_out.addr(),
            HIDDEN,
            QSA_Q_DIM,
            rows,
        )?;
    } else if let Some(gw) = &model.weights.layers[l].gdn {
        ops::gemv(
            &list,
            &model.kt,
            gw.w_out.addr(),
            model.bs.gdn_out.addr(),
            model.bs.block_out.addr(),
            HIDDEN,
            GDN_V_HEADS * GDN_D,
            rows,
        )?;
    }
    model.hc_pre(
        &list,
        &model.weights.layers[l].hc_mlp,
        model.bs.hc_bufs(),
        rows,
        true,
        (model.bs.block_out.addr(), model.bs.inj.addr()),
    )?;
    model.moe_front_batch(
        &list,
        l,
        rows,
        model.h_rids.offset_addr(l * model.max_batch * TOP_K * 4),
        model.h_rw.offset_addr(l * model.max_batch * TOP_K * 4),
    )?;
    list.barrier()?;
    route_ev.signal(&list)?;
    list.close()?;
    Ok(list)
}
