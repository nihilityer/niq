//! 批解码预录命令列表辅助构建。

use super::{PLE_PHASE_STARTS, PLE_PHASES};
use crate::error::EngineError;
use nihility_iq_kernels::qwen4::ops;
use nihility_iq_ze::{KArg, ZeEvent, ZeList};

use crate::qwen4::Qwen4Model;
use crate::qwen4::model::gdn_index;
use crate::qwen4::ple_fwd::PleBufs;
use crate::qwen4::types::*;

pub(super) fn build_embed(model: &Qwen4Model) -> Result<ZeList, EngineError> {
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

pub(super) fn build_ple_lists(
    model: &Qwen4Model,
) -> Result<(Vec<ZeList>, Vec<Vec<ZeList>>), EngineError> {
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
    let mut ple_conv_cls = Vec::with_capacity(max_batch * max_batch);
    for r in 0..max_batch {
        for phys in 0..max_batch {
            let mut row_lists = Vec::with_capacity(PLE_PHASES);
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
                        conv: model.slots_buf.ple_conv_addr(phys),
                    },
                )?;
                list.close()?;
                row_lists.push(list);
            }
            ple_conv_cls.push(row_lists);
        }
    }
    Ok((ple_front_cls, ple_conv_cls))
}

pub(super) struct LayerRowLists {
    pub(super) gdn: Vec<Vec<Vec<ZeList>>>,
    pub(super) qsa_dense: Vec<Vec<ZeList>>,
    pub(super) qsa_sparse: Vec<Vec<ZeList>>,
}

pub(super) fn build_layer_row_lists(model: &Qwen4Model) -> Result<LayerRowLists, EngineError> {
    let n_layers = model.cfg.n_layer;
    let max_batch = model.max_batch;
    let ctx = &model.ctx;
    let mut gdn_row_cls = Vec::with_capacity(GDN_LAYERS);
    let mut qsa_dense_cls: Vec<Vec<ZeList>> = (0..n_layers).map(|_| Vec::new()).collect();
    let mut qsa_sparse_cls: Vec<Vec<ZeList>> = (0..n_layers).map(|_| Vec::new()).collect();
    for l in 0..n_layers {
        if is_qsa_layer(l) {
            let mut qd = Vec::with_capacity(max_batch);
            let mut qs = Vec::with_capacity(max_batch);
            for r in 0..max_batch {
                let dl = ctx.create_list(&model.queue)?;
                model.qsa_decode_row_record(&dl, l, r, false)?;
                dl.close()?;
                qd.push(dl);
                let sl = ctx.create_list(&model.queue)?;
                model.qsa_decode_row_record(&sl, l, r, true)?;
                sl.close()?;
                qs.push(sl);
            }
            qsa_dense_cls[l] = qd;
            qsa_sparse_cls[l] = qs;
        } else {
            let gi = gdn_index(l);
            let mut by_row = Vec::with_capacity(max_batch);
            for r in 0..max_batch {
                let mut by_phys = Vec::with_capacity(max_batch);
                for phys in 0..max_batch {
                    let list = ctx.create_list(&model.queue)?;
                    let head_ptr = model.d_gdn_heads.offset_addr((r * GDN_LAYERS + gi) * 4);
                    model.gdn_decode_row(
                        &list,
                        l,
                        model.slots_buf.gdn_s_slot_addr(phys),
                        model.slots_buf.gdn_cs_slot_addr(phys),
                        head_ptr,
                        model.bs.lin_all.offset_addr(r * GDN_ALL_DIM * 2),
                        model.bs.gdn_out.offset_addr(r * GDN_V_HEADS * GDN_D * 2),
                    )?;
                    list.close()?;
                    by_phys.push(list);
                }
                by_row.push(by_phys);
            }
            gdn_row_cls.push(by_row);
        }
    }
    Ok(LayerRowLists {
        gdn: gdn_row_cls,
        qsa_dense: qsa_dense_cls,
        qsa_sparse: qsa_sparse_cls,
    })
}

pub(super) fn build_head_lists(
    model: &Qwen4Model,
    head_ev: &ZeEvent,
) -> Result<(Vec<ZeList>, Vec<ZeList>), EngineError> {
    let max_batch = model.max_batch;
    let ctx = &model.ctx;
    let mut head_cls = Vec::with_capacity(max_batch);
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
        hlist.copy(
            model.h_logits.addr(),
            model.bs.logits.addr(),
            rows * VOCAB * 2,
        )?;
        hlist.barrier()?;
        head_ev.signal(&hlist)?;
        hlist.close()?;
        head_cls.push(hlist);

        let glist = ctx.create_list(&model.queue)?;
        model.hc_pre(
            &glist,
            &model.weights.mixer,
            model.bs.hc_bufs(),
            rows,
            false,
            (model.bs.moe_out.addr(), model.bs.inj.addr()),
        )?;
        ops::gemv(
            &glist,
            &model.kt,
            model.weights.lm_head.addr(),
            model.bs.x.addr(),
            model.bs.logits.addr(),
            VOCAB,
            HIDDEN,
            rows,
        )?;
        glist.barrier()?;
        model.kt.launch(
            &glist,
            "niq_argmax_bf16_blk",
            to_u32(rows * ARGMAX_BLOCKS, "argmax blk grid 溢出")?,
            &[
                KArg::Ptr(model.bs.logits.addr()),
                KArg::Ptr(model.bs.argmax_partials.addr()),
                KArg::I32(to_i32(VOCAB)?),
                KArg::I32(to_i32(ARGMAX_BLOCKS)?),
            ],
        )?;
        glist.barrier()?;
        model.kt.launch(
            &glist,
            "niq_argmax_bf16_red",
            to_u32(rows, "argmax red grid 溢出")?,
            &[
                KArg::Ptr(model.bs.argmax_partials.addr()),
                KArg::Ptr(model.bs.argmax_ids.addr()),
                KArg::Ptr(model.bs.argmax_flags.addr()),
                KArg::I32(to_i32(ARGMAX_BLOCKS)?),
            ],
        )?;
        glist.copy(
            model.h_logits.addr(),
            model.bs.logits.addr(),
            rows * VOCAB * 2,
        )?;
        glist.barrier()?;
        head_ev.signal(&glist)?;
        glist.close()?;
        head_greedy_cls.push(glist);
    }
    Ok((head_cls, head_greedy_cls))
}

pub(super) fn record_front(
    model: &Qwen4Model,
    rows: usize,
    l: usize,
) -> Result<ZeList, EngineError> {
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

pub(super) fn record_post(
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
