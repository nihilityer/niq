//! Batch decode 预录组件命令列表与动态句柄组装。

mod record;

use nihility_iq_ze::{ZeEvent, ZeEventPool, ZeList};

use super::Qwen4Model;
use super::model::gdn_index;
use super::types::*;
use crate::error::EngineError;

const PLE_PHASES: usize = 18;

const PLE_PHASE_STARTS: [usize; PLE_PHASES] = [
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
    gdn_row_cls: Vec<Vec<Vec<ZeList>>>,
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
        let embed_cl = record::build_embed(model)?;
        let (ple_front_cls, ple_conv_cls) = record::build_ple_lists(model)?;

        let mut front_cls = Vec::with_capacity(max_batch);
        let mut post_cls = Vec::with_capacity(max_batch);
        let mut moe_cls = Vec::with_capacity(max_batch);
        for rows in 1..=max_batch {
            let mut fl = Vec::with_capacity(n_layers);
            let mut pl = Vec::with_capacity(n_layers);
            let mut ml = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                fl.push(record::record_front(model, rows, l)?);
                pl.push(record::record_post(model, rows, l, &route_ev[l])?);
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

        let layer_rows = record::build_layer_row_lists(model)?;
        let gdn_row_cls = layer_rows.gdn;
        let qsa_dense_cls = layer_rows.qsa_dense;
        let qsa_sparse_cls = layer_rows.qsa_sparse;
        let (head_cls, head_greedy_cls) = record::build_head_lists(model, &head_ev)?;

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
        phys_slot: &[usize],
    ) -> Vec<usize> {
        let b = positions.len();
        let mut handles = Vec::with_capacity(b * 6 * 40);
        handles.push(self.embed_cl.raw_handle());
        for l in 0..self.front_cls[0].len() {
            if l == self.ple_layer {
                handles.push(self.ple_front_cls[b - 1].raw_handle());
                for (r, &pos) in positions.iter().enumerate() {
                    let phys = phys_slot[r];
                    let idx = r * self.max_batch + phys;
                    handles.push(self.ple_conv_cls[idx][ple_phase_idx(pos)].raw_handle());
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
                    let phys = phys_slot.get(r).copied().unwrap_or(r);
                    handles.push(self.gdn_row_cls[gdn_index(l)][r][phys].raw_handle());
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
