//! 模型加载、会话重置与快照。

use crate::config::ModelConfig;
use crate::error::EngineError;
use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::ZeContext;

use super::experts::ExpertStore;
use super::ple::PleStore;
use super::scratch::{DScratch, PScratch};
use super::types::*;
use super::weights::{Uploader, find_weights_dir, layer_prefix, load_weights};
use super::{QsaKv, Qwen4Model, SessionCheckpoint};

fn expert_slots_per_layer(gb: f64) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "显存预算浮点换算槽数"
    )]
    let bytes = (gb.max(1.0) * 1_000_000_000.0).min(11_000_000_000.0) as u64;
    let total = usize::try_from(bytes / u64::try_from(EXPERT_SLOT_BYTES).unwrap_or(1_622_016))
        .unwrap_or(3000);
    (total / N_LAYERS).clamp(24, 120)
}

pub const fn gdn_index(layer: usize) -> usize {
    layer - (layer + 1) / 4
}

pub const fn qsa_index(layer: usize) -> usize {
    layer / 4
}

impl Qwen4Model {
    /// 加载 Qwen4 L0 模型。
    ///
    /// # Errors
    /// 权重文件缺失、L0 初始化或显存分配失败时返回错误。
    pub fn load(
        model_path: &std::path::Path,
        cfg: ModelConfig,
        max_ctx: usize,
        expert_cache_gb: f64,
    ) -> Result<Self, EngineError> {
        if cfg.hidden != HIDDEN || cfg.n_layer != N_LAYERS || cfg.n_expert != N_EXPERTS {
            return Err(EngineError::new(format!(
                "模型超参与 Qwen4-35B-A3B 不符: hidden={} layers={} experts={}",
                cfg.hidden, cfg.n_layer, cfg.n_expert
            )));
        }
        let ctx = ZeContext::init()?;
        let mut up = Uploader::new(&ctx)?;
        let kt = KernelTable::load(&ctx)?;
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let imm = ctx.create_list(&queue)?;
        let weights_dir = find_weights_dir(model_path)?;
        let weights = load_weights(&ctx, &weights_dir)?;
        let estore = ExpertStore::open_or_build(&weights_dir, &ctx, &mut up)?;
        let ple_prefix = layer_prefix(1) + "ple.ple_embedding.";
        let mult = weights
            .df
            .bf16_i64(&(ple_prefix.clone() + "layer_multipliers"))?;
        let offsets = weights
            .df
            .bf16_i64(&(ple_prefix.clone() + "ngram_heads_offsets"))?;
        let vocab_sizes = weights
            .df
            .bf16_i64(&(ple_prefix + "ngram_heads_vocab_sizes"))?;
        let ple = PleStore::open(&weights_dir, &mult, &offsets, &vocab_sizes, 248044)?;

        let kv_stride = ceil_div(max_ctx.max(256), 256) * 256;
        let qsa_count = cfg.n_layer / 4;
        let mut qsa_kv = Vec::with_capacity(qsa_count);
        for _ in 0..qsa_count {
            qsa_kv.push(QsaKv {
                k: ctx.alloc_device(2 * kv_stride * QSA_HEAD_DIM * 2)?,
                v: ctx.alloc_device(2 * kv_stride * QSA_HEAD_DIM * 2)?,
                ik: ctx.alloc_device(kv_stride * 128 * 2)?,
                ck: ctx.alloc_device((kv_stride / 4 + 4) * 128 * 2)?,
            });
        }
        let gdn_layers = cfg.n_layer - qsa_count;
        let gdn_s = ctx.alloc_device(gdn_layers * GDN_V_HEADS * GDN_D * GDN_D * 4)?;
        let gdn_cs = ctx.alloc_device(gdn_layers * 3 * GDN_QKV_DIM * 4)?;
        let gdn_heads = ctx.alloc_device(gdn_layers * 4)?;
        up.upload_to(&gdn_heads, &vec![0u8; gdn_layers * 4])?;

        let chunk_cap = 8192usize;
        let ps = PScratch::new(&ctx, chunk_cap)?;
        let ds = DScratch::new(&ctx)?;

        let used_base = ctx.allocated_device_bytes();
        let budget_total: usize = 14_600_000_000;
        if used_base >= budget_total {
            return Err(EngineError::new(format!(
                "基础权重与 KV 显存 {used_base} 超出安全预算 {budget_total}"
            )));
        }
        let budget_slots = (budget_total - used_base) / (N_LAYERS * EXPERT_SLOT_BYTES);
        if budget_slots < 16 {
            return Err(EngineError::new("可用显存不足以分配专家缓存槽"));
        }
        let slots_per_layer = expert_slots_per_layer(expert_cache_gb).min(budget_slots);
        let ecache = estore.create_decode_cache(&ctx, slots_per_layer)?;

        let ple_conv = ctx.alloc_device(9 * HC_WIDTH * 4)?;
        let h_ctrl = ctx.alloc_host(64)?;
        let d_ctrl = ctx.alloc_device(64)?;
        let h_rids = ctx.alloc_host(4096)?;
        let h_rw = ctx.alloc_host(4096)?;
        let h_logits = ctx.alloc_host(VOCAB * 2)?;
        let h_embed = ctx.alloc_host(HC_WIDTH * 2)?;

        let mut model = Self {
            ctx: ctx.clone(),
            queue,
            imm,
            kt,
            up,
            weights,
            estore,
            ecache,
            dgraph: None,
            ple,
            cfg,
            max_ctx: kv_stride,
            kv_stride,
            block_topk: 512,
            ps,
            ds,
            gdn_s,
            gdn_cs,
            gdn_heads,
            qsa_kv,
            ple_conv,
            h_ctrl,
            d_ctrl,
            h_rids,
            h_rw,
            h_logits,
            h_embed,
            history: Vec::new(),
            last_hit_rate: 0.0,
            last_stats: super::StepStats::default(),
            prefill_wait_ms: 0.0,
            prefill_plan_ms: 0.0,
        };
        model.block_topk = (usize::try_from(model.cfg.indexer_top_k).unwrap_or(2048)) / BLOCK_SIZE;
        model.dgraph = Some(super::dgraph::DecodeGraph::build(&model)?);
        Ok(model)
    }

    /// 清空会话与循环状态。
    ///
    /// # Errors
    /// GPU 状态清零失败时返回错误。
    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.reset_internal()
    }

    /// 保存循环与 PLE 状态快照到主机内存。
    ///
    /// # Errors
    /// GPU 回读失败时返回错误。
    pub fn save_checkpoint(&mut self) -> Result<SessionCheckpoint, EngineError> {
        let mut backup_gdn_s = vec![0u8; self.gdn_s.size()];
        let mut backup_gdn_cs = vec![0u8; self.gdn_cs.size()];
        let mut backup_gdn_heads = vec![0u8; self.gdn_heads.size()];
        let mut backup_ple_conv = vec![0u8; self.ple_conv.size()];
        self.read_dev_bytes(self.gdn_s.addr(), &mut backup_gdn_s)?;
        self.read_dev_bytes(self.gdn_cs.addr(), &mut backup_gdn_cs)?;
        self.read_dev_bytes(self.gdn_heads.addr(), &mut backup_gdn_heads)?;
        self.read_dev_bytes(self.ple_conv.addr(), &mut backup_ple_conv)?;
        Ok(SessionCheckpoint {
            backup_gdn_s,
            backup_gdn_cs,
            backup_gdn_heads,
            backup_ple_conv,
            history: self.history.clone(),
        })
    }

    /// 恢复循环与 PLE 状态快照（KV 原位由后续前向覆盖）。
    ///
    /// # Errors
    /// GPU 上传失败时返回错误。
    pub fn restore_checkpoint(&mut self, ck: &SessionCheckpoint) -> Result<(), EngineError> {
        self.write_dev_bytes(self.gdn_s.addr(), &ck.backup_gdn_s)?;
        self.write_dev_bytes(self.gdn_cs.addr(), &ck.backup_gdn_cs)?;
        self.write_dev_bytes(self.gdn_heads.addr(), &ck.backup_gdn_heads)?;
        self.write_dev_bytes(self.ple_conv.addr(), &ck.backup_ple_conv)?;
        self.history = ck.history.clone();
        Ok(())
    }

    pub(crate) fn read_dev_bytes(
        &self,
        src_addr: usize,
        dst: &mut [u8],
    ) -> Result<(), EngineError> {
        let host = self.ctx.alloc_host(dst.len().max(256))?;
        self.imm.copy(host.addr(), src_addr, dst.len())?;
        self.imm.exec_sync()?;
        let bytes = host.slice::<u8>()?;
        dst.copy_from_slice(&bytes[..dst.len()]);
        Ok(())
    }

    pub(crate) fn write_dev_bytes(
        &mut self,
        dst_addr: usize,
        src: &[u8],
    ) -> Result<(), EngineError> {
        self.up.upload_addr(dst_addr, src)
    }
}
