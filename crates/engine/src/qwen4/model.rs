//! 模型加载、显存预算与槽位重置。

use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::st::StStore;
use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::ZeContext;

use super::Qwen4Model;
use super::bscratch::BScratch;
use super::experts::ExpertStore;
use super::kv_pool::PagedKvPool;
use super::kv_snap_fmt::model_fingerprint;
use super::ple::PleStore;
use super::scratch::PScratch;
use super::slots::{SlotMeta, SlotStorage};
use super::snap_store::KvSnapshotStore;
use super::types::*;
use super::weights::{Uploader, layer_prefix, load_weights};

const VRAM_BUDGET_BYTES: usize = 15_500_000_000;

fn expert_slots_per_layer(gb: f64) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "显存预算浮点换算槽数"
    )]
    let bytes = (gb.max(1.0) * 1_000_000_000.0).min(11_000_000_000.0) as u64;
    let total = usize::try_from(bytes / u64::try_from(INT6_SLAB_BYTES).unwrap_or(2_457_600))
        .unwrap_or(3000);
    (total / N_LAYERS).clamp(24, 120)
}

pub const fn gdn_index(layer: usize) -> usize {
    layer - (layer + 1) / 4
}

pub const fn qsa_index(layer: usize) -> usize {
    layer / 4
}

fn image_cache_key(
    input: &crate::vision::ImageInput,
    pp: &super::vision_pre::PreprocessParams,
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(input.rgb.width().to_le_bytes());
    h.update(input.rgb.height().to_le_bytes());
    h.update(pp.min_pixels.to_le_bytes());
    h.update(pp.max_pixels.to_le_bytes());
    h.update(input.rgb.as_raw());
    h.finalize().into()
}

impl Qwen4Model {
    #[allow(clippy::too_many_arguments, reason = "模型与快照缓存配置参数")]
    pub fn load(
        model_path: &std::path::Path,
        cfg: ModelConfig,
        max_ctx: usize,
        expert_cache_gb: f64,
        max_batch: usize,
        kv_pool_gb: f64,
        kv_cache_dir: Option<std::path::PathBuf>,
        kv_cache_gb: f64,
    ) -> Result<Self, EngineError> {
        if !(1..=MAX_BATCH_LIMIT).contains(&max_batch) {
            return Err(EngineError::new(format!(
                "max_batch 需在 1..={MAX_BATCH_LIMIT}，实际 {max_batch}"
            )));
        }
        if cfg.hidden != HIDDEN || cfg.n_layer != N_LAYERS || cfg.n_expert != N_EXPERTS {
            return Err(EngineError::new(format!(
                "模型超参与 Qwen4-35B-A3B 不符: hidden={} layers={} experts={}",
                cfg.hidden, cfg.n_layer, cfg.n_expert
            )));
        }
        let ctx = ZeContext::init()?;
        let up = Uploader::new(&ctx)?;
        let kt = KernelTable::load(&ctx)?;
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let imm = ctx.create_list(&queue)?;
        let st = StStore::open(model_path)?;
        let ple_layer = cfg.ple_layer.unwrap_or(1);
        let weights = load_weights(&ctx, &st, ple_layer)?;
        let estore = ExpertStore::open(&st, &ctx)?;
        let ple_prefix = layer_prefix(ple_layer) + "ple.ple_embedding.";
        let mult = st.bf16_i64(&(ple_prefix.clone() + "layer_multipliers"))?;
        let offsets = st.bf16_i64(&(ple_prefix.clone() + "ngram_heads_offsets"))?;
        let vocab_sizes = st.bf16_i64(&(ple_prefix.clone() + "ngram_heads_vocab_sizes"))?;
        let ple = PleStore::open(&st, &ple_prefix, &mult, &offsets, &vocab_sizes, 248044)?;

        let kv_stride = ceil_div(max_ctx.max(256), 256) * 256;
        let chunk_cap = 8192usize;
        let ps = PScratch::new(&ctx, chunk_cap)?;
        let bs = BScratch::new(&ctx, max_batch)?;
        let kv_pool = PagedKvPool::new(&ctx, kv_stride, max_batch, cfg.n_layer / 4, kv_pool_gb)?;
        let model_fp = model_fingerprint(model_path)?;
        let snapshots = KvSnapshotStore::open(kv_cache_dir, kv_cache_gb, model_fp, kv_stride)?;
        let slots_buf = SlotStorage::new(&ctx, max_batch)?;

        let vision_enc = match cfg.vision {
            Some(vc) => Some(super::vision_enc::VisionEncoder::load(&ctx, &st, &vc)?),
            None => None,
        };
        let mrope_dev = ctx.alloc_device(kv_stride * 3 * 4)?;
        let mrope_host = ctx.alloc_host((chunk_cap + 4) * 3 * 4)?;
        let used_base = ctx.allocated_device_bytes();
        let budget_total: usize = VRAM_BUDGET_BYTES;
        if used_base >= budget_total {
            return Err(EngineError::new(format!(
                "基础权重与 KV 池显存 {used_base} 超出安全预算 {budget_total}"
            )));
        }
        let budget_slots = (budget_total - used_base) / (N_LAYERS * INT6_SLAB_BYTES);
        if budget_slots < 16 {
            return Err(EngineError::new("可用显存不足以分配专家缓存槽"));
        }
        let slots_per_layer = expert_slots_per_layer(expert_cache_gb).min(budget_slots);
        if slots_per_layer < max_batch * TOP_K {
            return Err(EngineError::new(format!(
                "专家缓存槽不足：{} 槽/层，低于 max_batch={} 所需并集上限 {} 槽/层；请调低 --kv-pool-gb 或 --max-batch",
                slots_per_layer,
                max_batch,
                max_batch * TOP_K
            )));
        }
        let ecache = estore.create_decode_cache(&ctx, slots_per_layer)?;

        let h_ctrl = ctx.alloc_host(max_batch * 64)?;
        let d_ctrl = ctx.alloc_device(max_batch * 64)?;
        let d_gdn_heads = ctx.alloc_device(max_batch * GDN_LAYERS * 4)?;
        let h_gdn_heads = ctx.alloc_host(max_batch * GDN_LAYERS * 4)?;
        let h_rids = ctx.alloc_host(N_LAYERS * max_batch * TOP_K * 4)?;
        let h_rw = ctx.alloc_host(N_LAYERS * max_batch * TOP_K * 4)?;
        let h_logits = ctx.alloc_host(max_batch * VOCAB * 2)?;
        let h_hidden = ctx.alloc_host(HIDDEN * 2)?;
        let h_embed = ctx.alloc_host(max_batch * HC_WIDTH * 2)?;

        let slot_meta: Vec<SlotMeta> = (0..max_batch).map(|_| SlotMeta::default()).collect();
        let mut model = Self {
            ctx: ctx.clone(),
            queue,
            imm,
            kt,
            up,
            weights,
            estore,
            ecache,
            bgraph: None,
            ple,
            cfg,
            max_ctx: kv_stride,
            block_topk: 512,
            max_batch,
            ps,
            bs,
            kv_pool,
            slots_buf,
            slot_meta,
            snapshots,
            next_restore_id: 1,
            h_ctrl,
            d_ctrl,
            d_gdn_heads,
            h_gdn_heads,
            h_rids,
            h_rw,
            h_logits,
            h_hidden,
            h_embed,
            last_hit_rate: 0.0,
            last_stats: super::StepStats::default(),
            prefill_wait_ms: 0.0,
            prefill_plan_ms: 0.0,
            vision_enc,
            mrope_dev,
            mrope_host,
            vit_cache: super::vit_cache::VitFeatureCache::new(512 * 1024 * 1024, 64),
            last_greedy: vec![(0, true); max_batch],
            phys_slot: (0..max_batch).collect(),
        };
        model.block_topk = (usize::try_from(model.cfg.indexer_top_k).unwrap_or(2048)) / BLOCK_SIZE;
        model.imm.zero(model.d_ctrl.addr(), model.d_ctrl.size())?;
        model
            .imm
            .zero(model.d_gdn_heads.addr(), model.d_gdn_heads.size())?;
        model.imm.exec_sync()?;
        model.kv_pool.upload_ptable(&model.slot_meta, &model.imm)?;
        model.bgraph = Some(super::batch_graph::BatchDecodeGraph::build(&model)?);
        for f in st.unique_files() {
            nihility_iq_ze::advise_random_access(&f)
                .map_err(|e| EngineError::new(format!("文件随机访问提示失败: {e}")))?;
        }
        Ok(model)
    }

    pub(crate) const fn has_vision(&self) -> bool {
        self.vision_enc.is_some()
    }

    pub(crate) fn encode_input_image(
        &mut self,
        model_dir: &std::path::Path,
        input: &crate::vision::ImageInput,
        feat_out: &mut Vec<u16>,
    ) -> Result<(Vec<[i32; 3]>, usize), EngineError> {
        let vc = self
            .cfg
            .vision
            .ok_or_else(|| EngineError::new("模型配置不含视觉塔参数"))?;
        let pp = super::vision_pre::PreprocessParams::from_dir(model_dir)?;
        let key = image_cache_key(input, &pp);
        if let Some(hit) = self.vit_cache.copy_into(&key, feat_out) {
            return Ok(hit);
        }
        let prep = super::vision_pre::prepare_image(input, &vc, &pp)?;
        let feat_start = feat_out.len();
        let enc = self
            .vision_enc
            .as_mut()
            .ok_or_else(|| EngineError::new("模型未加载视觉编码器"))?;
        let n_tok = enc.encode(&self.kt, &prep, feat_out)?;
        if n_tok != prep.rel_pos.len() || feat_out.len() - feat_start != n_tok * 2048 {
            return Err(EngineError::new("视觉合并 token 数与位置数不一致"));
        }
        let max_rel = prep.max_rel_plus1;
        self.vit_cache.insert(super::vit_cache::VitCacheEntry {
            key,
            rel_pos: prep.rel_pos.clone(),
            max_rel,
            features: feat_out[feat_start..].to_vec(),
        });
        Ok((prep.rel_pos, max_rel))
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        for m in &mut self.slot_meta {
            self.kv_pool.release_slot_pages(m)?;
            m.clear_runtime();
            m.page_ids.clear();
        }
        for (i, v) in self.phys_slot.iter_mut().enumerate() {
            *v = i;
        }
        self.slots_buf.clear_all(&self.imm)?;
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        self.last_hit_rate = 0.0;
        self.last_stats = super::StepStats::default();
        Ok(())
    }
}
