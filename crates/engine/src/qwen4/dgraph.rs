//! Decode 预录闭合命令列表与事件驱动专家槽位流水线。

use crate::error::EngineError;
use nihility_iq_ze::{DevBuf, HostBuf, KArg, ZeEvent, ZeEventPool, ZeList, ZeQueue};

use super::Qwen4Model;
use super::hc::HcBufs;
use super::types::*;

pub struct DecodeGraph {
    embed_cl: ZeList,
    dense_bodies: Vec<ZeList>,
    sparse_qsa_bodies: Vec<ZeList>,
    ple_bodies: Vec<ZeList>,
    moe_cls: Vec<ZeList>,
    head_cl: ZeList,
    h_token: HostBuf,
    _argmax_scratch: DevBuf,
    _argmax_out: DevBuf,
    pub stage_cls: Vec<ZeList>,
    pub route_ev: Vec<ZeEvent>,
    pub slots_ev: Vec<ZeEvent>,
    pub head_ev: ZeEvent,
    _ev_pool: ZeEventPool,
    pub copy_queue: std::rc::Rc<ZeQueue>,
    ple_layer: usize,
}

fn make_body_bufs(model: &Qwen4Model) -> HcBufs {
    model.hc_bufs_d()
}

impl DecodeGraph {
    pub fn build(model: &Qwen4Model) -> Result<Self, EngineError> {
        let n_layers = model.cfg.n_layer;
        let ctx = &model.ctx;
        let copy_queue = ctx.create_queue(ctx.copy_ordinal())?;

        let n_ev = u32::try_from(2 * n_layers + 1).map_err(|_| EngineError::new("事件数溢出"))?;
        let ev_pool = ZeEventPool::new_host_visible(ctx, n_ev)?;
        let mut route_ev = Vec::with_capacity(n_layers);
        let mut slots_ev = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            route_ev.push(
                ev_pool.create_event(
                    u32::try_from(l).map_err(|_| EngineError::new("事件索引溢出"))?,
                )?,
            );
            slots_ev.push(ev_pool.create_event(
                u32::try_from(n_layers + l).map_err(|_| EngineError::new("事件索引溢出"))?,
            )?);
        }
        let head_ev = ev_pool.create_event(
            u32::try_from(2 * n_layers).map_err(|_| EngineError::new("事件索引溢出"))?,
        )?;

        let embed_cl = ctx.create_list(&model.queue)?;
        embed_cl.copy(model.d_ctrl.addr(), model.h_ctrl.addr(), 64)?;
        embed_cl.copy(model.ds.h.addr(), model.h_embed.addr(), HC_WIDTH * 2)?;
        embed_cl.barrier()?;
        embed_cl.close()?;

        let ctrl_addr = model.d_ctrl.addr();
        let ple_layer = model.cfg.ple_layer.unwrap_or(1);
        let dense_pos = 0usize;
        let sparse_pos = (model.block_topk + 1) * BLOCK_SIZE;

        let record_body = |l: usize, pos_arg: usize, is_ple: bool| -> Result<ZeList, EngineError> {
            let list = ctx.create_list(&model.queue)?;
            if is_ple {
                list.copy(
                    model.ps.ple_emb_addr(),
                    model.ps.ple_stage.addr(),
                    HIDDEN * 2,
                )?;
                model.ple_block(&list, model.ds.h.addr(), pos_arg, 1, 128)?;
            }
            let y_prev = if l == 0 { 0 } else { model.ds.moe_y.addr() };
            let inj_prev = if l == 0 { 0 } else { model.ds.inj.addr() };
            model.hc_pre(
                &list,
                &model.weights.layers[l].hc_attn,
                make_body_bufs(model),
                1,
                true,
                (y_prev, inj_prev),
            )?;
            if model.weights.layers[l].qsa.is_some() {
                model.qsa_decode(&list, l, pos_arg, ctrl_addr)?;
            } else {
                model.gdn_decode(&list, l)?;
            }
            model.hc_pre(
                &list,
                &model.weights.layers[l].hc_mlp,
                make_body_bufs(model),
                1,
                true,
                (model.ds.block_out.addr(), model.ds.inj.addr()),
            )?;
            model.moe_front_record(
                &list,
                l,
                model.h_rids.offset_addr(l * TOP_K * 4),
                model.h_rw.offset_addr(l * TOP_K * 4),
            )?;
            route_ev[l].signal(&list)?;
            list.close()?;
            Ok(list)
        };

        let mut dense_bodies = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            dense_bodies.push(record_body(l, dense_pos, false)?);
        }
        let mut sparse_qsa_bodies = Vec::with_capacity(n_layers / 4);
        for l in 0..n_layers {
            if is_qsa_layer(l) {
                sparse_qsa_bodies.push(record_body(l, sparse_pos, false)?);
            }
        }
        let mut ple_bodies = Vec::with_capacity(36);
        for idx in 0..36usize {
            ple_bodies.push(record_body(ple_layer, idx, true)?);
        }

        let mut moe_cls = Vec::with_capacity(n_layers);
        for (l, sev) in slots_ev.iter().enumerate() {
            let list = ctx.create_list(&model.queue)?;
            sev.wait(&list)?;
            list.barrier()?;
            model.moe_routed_record(&list, l, model.h_rw.offset_addr(l * TOP_K * 4))?;
            list.close()?;
            moe_cls.push(list);
        }

        let h_token = ctx.alloc_host(4)?;
        let argmax_scratch = ctx.alloc_device(64 * 4 * 2)?;
        let argmax_out = ctx.alloc_device(4)?;
        let head_cl = ctx.create_list(&model.queue)?;
        model.hc_pre(
            &head_cl,
            &model.weights.mixer,
            make_body_bufs(model),
            1,
            false,
            (model.ds.moe_y.addr(), model.ds.inj.addr()),
        )?;
        head_cl.barrier()?;
        model.kt.launch(
            &head_cl,
            "niq_inc_mod",
            1,
            &[
                nihility_iq_ze::KArg::Ptr(model.gdn_heads.addr()),
                nihility_iq_ze::KArg::I32(to_i32(model.gdn_heads.size() / 4)?),
                nihility_iq_ze::KArg::I32(3),
            ],
        )?;
        head_cl.barrier()?;
        nihility_iq_kernels::qwen4::ops::gemv(
            &head_cl,
            &model.kt,
            model.weights.lm_head.addr(),
            model.ds.x.addr(),
            model.ds.logits.addr(),
            VOCAB,
            HIDDEN,
            1,
        )?;
        head_cl.copy(model.h_logits.addr(), model.ds.logits.addr(), VOCAB * 2)?;
        head_cl.barrier()?;
        model.kt.launch(
            &head_cl,
            "argmax_p1",
            64,
            &[
                KArg::Ptr(model.ds.logits.addr()),
                KArg::Ptr(argmax_scratch.addr()),
                KArg::Ptr(argmax_scratch.offset_addr(64 * 4)),
                KArg::I32(to_i32(VOCAB)?),
            ],
        )?;
        head_cl.barrier()?;
        model.kt.launch(
            &head_cl,
            "argmax_p2",
            1,
            &[
                KArg::Ptr(argmax_scratch.addr()),
                KArg::Ptr(argmax_scratch.offset_addr(64 * 4)),
                KArg::Ptr(argmax_out.addr()),
            ],
        )?;
        head_cl.barrier()?;
        head_cl.copy(h_token.addr(), argmax_out.addr(), 4)?;
        head_cl.barrier()?;
        head_ev.signal(&head_cl)?;
        head_cl.close()?;

        let mut stage_cls = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let cl = ctx.create_list(&copy_queue)?;
            cl.close()?;
            stage_cls.push(cl);
        }

        Ok(Self {
            embed_cl,
            dense_bodies,
            sparse_qsa_bodies,
            ple_bodies,
            moe_cls,
            head_cl,
            h_token,
            _argmax_scratch: argmax_scratch,
            _argmax_out: argmax_out,
            stage_cls,
            route_ev,
            slots_ev,
            head_ev,
            _ev_pool: ev_pool,
            copy_queue,
            ple_layer,
        })
    }

    pub fn begin_token_reset(&self) -> Result<(), EngineError> {
        for l in 0..self.moe_cls.len() {
            self.route_ev[l].reset_host()?;
            self.slots_ev[l].reset_host()?;
            self.stage_cls[l].reset()?;
        }
        self.head_ev.reset_host()?;
        Ok(())
    }

    pub fn read_greedy_token(&self) -> Result<u32, EngineError> {
        let s = self.h_token.slice::<u8>()?;
        let b: [u8; 4] = s
            .get(..4)
            .and_then(|x| x.try_into().ok())
            .ok_or_else(|| EngineError::new("token 缓冲异常"))?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn token_handles(&self, pos: usize, block_topk: usize) -> Vec<usize> {
        let mut handles = Vec::with_capacity(2 * self.moe_cls.len() + 2);
        handles.push(self.embed_cl.raw_handle());
        let sparse = (pos + 1) / BLOCK_SIZE > block_topk;
        for l in 0..self.moe_cls.len() {
            let bh = if l == self.ple_layer {
                let idx = if pos < 9 { pos } else { 18 + pos % 9 };
                self.ple_bodies[idx].raw_handle()
            } else if is_qsa_layer(l) && sparse {
                self.sparse_qsa_bodies[l / 4].raw_handle()
            } else {
                self.dense_bodies[l].raw_handle()
            };
            handles.push(bh);
            handles.push(self.moe_cls[l].raw_handle());
        }
        handles.push(self.head_cl.raw_handle());
        handles
    }
}
