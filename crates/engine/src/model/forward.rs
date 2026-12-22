//! 单 token 步进的前向计算模型。

mod attn;
mod ffn;
mod layer;
mod ple;
mod session;

pub use session::SessionCheckpoint;

use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::gpu::context::GpuContext;
use crate::gpu::ops::Ops;
use crate::model::expert_cache::{ExpertCache, HotHit, UploadSpan};
use crate::model::weights::{
    GpuWeight, LayerWeights, PleWeights, load_layer, load_ple, upload_f32_vec,
};
use nihility_iq_gguf::format::{ModelGguf, TensorInfo};
use nihility_iq_gguf::quant;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug)]
struct GdnState {
    conv: wgpu::Buffer,
    ssm: wgpu::Buffer,
}

#[derive(Debug)]
struct QsaState {
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    raw_k: wgpu::Buffer,
    pool_k: wgpu::Buffer,
}

#[derive(Debug)]
struct Scratch {
    res_hc: wgpu::Buffer,
    xn: wgpu::Buffer,
    lo_inj: wgpu::Buffer,
    gate: wgpu::Buffer,
    inject: wgpu::Buffer,
    cur: wgpu::Buffer,
    block_out: wgpu::Buffer,
    q_full: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    q_n: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    k_n: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    attn_gated: wgpu::Buffer,
    qkvz: wgpu::Buffer,
    ba: wgpu::Buffer,
    conv_out: wgpu::Buffer,
    q_l2: wgpu::Buffer,
    k_l2: wgpu::Buffer,
    bg: wgpu::Buffer,
    core_out: wgpu::Buffer,
    normed_core: wgpu::Buffer,
    gated_core: wgpu::Buffer,
    router_io: wgpu::Buffer,
    s_gate: wgpu::Buffer,
    s_up: wgpu::Buffer,
    s_act: wgpu::Buffer,
    moe_shared: wgpu::Buffer,
    moe_hot: wgpu::Buffer,
    moe_cold: wgpu::Buffer,
    moe_tot: wgpu::Buffer,
    eg_buf: wgpu::Buffer,
    eu_buf: wgpu::Buffer,
    eact_buf: wgpu::Buffer,
    eout_buf: wgpu::Buffer,
    moe_weights: wgpu::Buffer,
    s_logit: wgpu::Buffer,
    embd: wgpu::Buffer,
    ple_packed: wgpu::Buffer,
    ple_emb: wgpu::Buffer,
    ple_k: wgpu::Buffer,
    ple_v: wgpu::Buffer,
    ple_kn: wgpu::Buffer,
    ple_qn: wgpu::Buffer,
    ple_gated: wgpu::Buffer,
    ple_gn: wgpu::Buffer,
    ple_co: wgpu::Buffer,
    idx_ik: wgpu::Buffer,
    idx_iq: wgpu::Buffer,
    idx_iqn: wgpu::Buffer,
    pool_tmp: wgpu::Buffer,
    pool_n: wgpu::Buffer,
    idx_scores: wgpu::Buffer,
    sel_idx: wgpu::Buffer,
    logits: wgpu::Buffer,
}

/// 单步统计指标。
#[derive(Debug, Clone, Copy, Default)]
pub struct StepStats {
    /// 位置
    pub pos: usize,
    /// 整步耗时毫秒
    pub step_ms: f64,
    /// 路由专家 CPU 耗时毫秒
    pub expert_ms: f64,
    /// 缓存命中专家数
    pub cached_experts: usize,
}

/// 前向模型。
#[derive(Debug)]
pub struct ForwardModel {
    ctx: Arc<GpuContext>,
    ops: Ops,
    gguf: Arc<ModelGguf>,
    cfg: ModelConfig,
    max_ctx: usize,
    layers: Vec<LayerWeights>,
    token_info: TensorInfo,
    lm_head: GpuWeight,
    out_norm: wgpu::Buffer,
    out_down: GpuWeight,
    out_up: GpuWeight,
    ple_w: Option<PleWeights>,
    ple_info: Option<TensorInfo>,
    ple_row_bytes: usize,
    gdn_states: Vec<Option<GdnState>>,
    qsa_states: Vec<Option<QsaState>>,
    ple_state: Option<wgpu::Buffer>,
    sc: Scratch,
    history: Vec<u32>,
    /// 累计统计
    pub last_stats: StepStats,
    expert_cache: Option<ExpertCache>,
    pending_hot: Vec<HotHit>,
    pending_layer: usize,
    pending_uploads: Vec<UploadSpan>,
    read_staging: wgpu::Buffer,
    /// 缓存命中率
    pub last_hit_rate: f64,
}

fn mk_buf(ctx: &GpuContext, name: &str, floats: usize) -> wgpu::Buffer {
    let bytes = vec![0u8; floats * 4];
    ctx.storage_from_bytes(name, &bytes)
}

fn to_u32(v: usize) -> Result<u32, EngineError> {
    u32::try_from(v).map_err(|_| EngineError::new("位置参数超出 u32"))
}

impl ForwardModel {
    /// 构建模型并把非专家权重加载到显存。
    ///
    /// # Errors
    /// 权重缺失、超参不支持或显存不足时返回错误。
    pub fn load(
        ctx: Arc<GpuContext>,
        gguf: Arc<ModelGguf>,
        cfg: ModelConfig,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        if cfg.hidden != 2048 || cfg.hc_count != 4 || cfg.head_dim != 256 {
            return Err(EngineError::new(
                "仅支持 hidden=2048、hc=4、head_dim=256 的配置",
            ));
        }
        let ops = Ops::new(Arc::clone(&ctx));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut gdn_states = Vec::with_capacity(cfg.n_layer);
        let mut qsa_states = Vec::with_capacity(cfg.n_layer);

        let kv_floats = max_ctx
            .checked_mul(cfg.n_kv_head * cfg.head_dim)
            .ok_or_else(|| EngineError::new("KV 缓冲大小溢出"))?;
        let pool_floats = (max_ctx / 4 + 4) * cfg.indexer_head_dim;

        for il in 0..cfg.n_layer {
            let w = load_layer(&ctx, &gguf, &cfg, il)?;
            if w.gdn.is_some() {
                gdn_states.push(Some(GdnState {
                    conv: mk_buf(&ctx, "gdn-conv-state", 3 * 8192),
                    ssm: mk_buf(&ctx, "gdn-ssm-state", 32 * 16384),
                }));
                qsa_states.push(None);
            } else {
                gdn_states.push(None);
                qsa_states.push(Some(QsaState {
                    k: mk_buf(&ctx, "qsa-k-cache", kv_floats),
                    v: mk_buf(&ctx, "qsa-v-cache", kv_floats),
                    raw_k: mk_buf(&ctx, "idx-raw-k", max_ctx * 128),
                    pool_k: mk_buf(&ctx, "idx-pool-k", pool_floats),
                }));
            }
            layers.push(w);
        }

        let token_info = gguf
            .tensor("token_embd.weight")
            .cloned()
            .ok_or_else(|| EngineError::new("缺少 token_embd"))?;
        let lm_head = GpuWeight::load(&ctx, &gguf, "output.weight")?;
        let out_norm = upload_f32_vec(&ctx, &gguf, "output_hc_norm.weight")?;
        let out_down = GpuWeight::load(&ctx, &gguf, "output_hc_down.weight")?;
        let out_up = GpuWeight::load(&ctx, &gguf, "output_hc_up.weight")?;

        let ple_layer = cfg.ple_layer;
        let ple_w = match ple_layer {
            Some(l) => Some(load_ple(&ctx, &gguf, l)?),
            None => None,
        };
        let ple_info = gguf.tensor("per_layer_token_embd.weight").cloned();
        let ple_row_bytes = match &ple_info {
            Some(t) => usize::try_from(t.dtype.row_bytes(128)?)
                .map_err(|_| EngineError::new("PLE 行宽溢出"))?,
            None => 0,
        };
        let ple_state = ple_layer.map(|_| mk_buf(&ctx, "ple-conv-state", 9 * 8192));

        let sc = Scratch {
            res_hc: mk_buf(&ctx, "res-hc", 8192),
            xn: mk_buf(&ctx, "xn", 8192),
            lo_inj: mk_buf(&ctx, "lo-inj", 512),
            gate: mk_buf(&ctx, "gate", 8192),
            inject: mk_buf(&ctx, "inject", 16),
            cur: mk_buf(&ctx, "cur", 2048),
            block_out: mk_buf(&ctx, "block-out", 2048),
            q_full: mk_buf(&ctx, "q-full", 8192),
            q_buf: mk_buf(&ctx, "q-buf", 4096),
            q_n: mk_buf(&ctx, "q-n", 4096),
            gate_buf: mk_buf(&ctx, "gate-buf", 4096),
            k_buf: mk_buf(&ctx, "k-buf", 512),
            k_n: mk_buf(&ctx, "k-n", 512),
            v_buf: mk_buf(&ctx, "v-buf", 512),
            attn_out: mk_buf(&ctx, "attn-out", 4096),
            attn_gated: mk_buf(&ctx, "attn-gated", 4096),
            qkvz: mk_buf(&ctx, "qkvz", 12288),
            ba: mk_buf(&ctx, "ba", 64),
            conv_out: mk_buf(&ctx, "conv-out", 8192),
            q_l2: mk_buf(&ctx, "q-l2", 2048),
            k_l2: mk_buf(&ctx, "k-l2", 2048),
            bg: mk_buf(&ctx, "bg", 64),
            core_out: mk_buf(&ctx, "core-out", 4096),
            normed_core: mk_buf(&ctx, "normed-core", 4096),
            gated_core: mk_buf(&ctx, "gated-core", 4096),
            router_io: mk_buf(&ctx, "router-io", 2304),
            s_gate: mk_buf(&ctx, "s-gate", 512),
            s_up: mk_buf(&ctx, "s-up", 512),
            s_act: mk_buf(&ctx, "s-act", 512),
            moe_shared: mk_buf(&ctx, "moe-shared", 2048),
            moe_hot: mk_buf(&ctx, "moe-hot", 2048),
            moe_cold: mk_buf(&ctx, "moe-cold", 2048),
            moe_tot: mk_buf(&ctx, "moe-tot", 2048),
            eg_buf: mk_buf(&ctx, "eg-buf", 4096),
            eu_buf: mk_buf(&ctx, "eu-buf", 4096),
            eact_buf: mk_buf(&ctx, "eact-buf", 4096),
            eout_buf: mk_buf(&ctx, "eout-buf", 16384),
            moe_weights: mk_buf(&ctx, "moe-w", 16),
            s_logit: mk_buf(&ctx, "s-logit", 4),
            embd: mk_buf(&ctx, "embd", 2048),
            ple_packed: mk_buf(&ctx, "ple-packed", 288),
            ple_emb: mk_buf(&ctx, "ple-emb", 2048),
            ple_k: mk_buf(&ctx, "ple-k", 8192),
            ple_v: mk_buf(&ctx, "ple-v", 2048),
            ple_kn: mk_buf(&ctx, "ple-kn", 8192),
            ple_qn: mk_buf(&ctx, "ple-qn", 8192),
            ple_gated: mk_buf(&ctx, "ple-gated", 8192),
            ple_gn: mk_buf(&ctx, "ple-gn", 8192),
            ple_co: mk_buf(&ctx, "ple-co", 8192),
            idx_ik: mk_buf(&ctx, "idx-ik", 128),
            idx_iq: mk_buf(&ctx, "idx-iq", 512),
            idx_iqn: mk_buf(&ctx, "idx-iqn", 512),
            pool_tmp: mk_buf(&ctx, "pool-tmp", 128),
            pool_n: mk_buf(&ctx, "pool-n", 128),
            idx_scores: mk_buf(&ctx, "idx-scores", max_ctx / 4 + 64),
            sel_idx: mk_buf(&ctx, "sel-idx", 4096),
            logits: mk_buf(&ctx, "logits", cfg.vocab_size),
        };

        let read_staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fwd-read-staging"),
            size: 2 * 1024 * 1024,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            ctx,
            ops,
            gguf,
            cfg,
            max_ctx,
            layers,
            token_info,
            lm_head,
            out_norm,
            out_down,
            out_up,
            ple_w,
            ple_info,
            ple_row_bytes,
            gdn_states,
            qsa_states,
            ple_state,
            sc,
            history: Vec::new(),
            last_stats: StepStats::default(),
            expert_cache: None,
            pending_hot: Vec::new(),
            pending_layer: 0,
            pending_uploads: Vec::new(),
            read_staging,
            last_hit_rate: 0.0,
        })
    }

    /// 清空所有循环、键值与位置状态。
    ///
    /// # Errors
    /// GPU 清零失败时返回错误。
    pub fn reset(&mut self) -> Result<(), EngineError> {
        let mut bufs = Vec::new();
        for s in self.gdn_states.iter().flatten() {
            bufs.push(&s.conv);
            bufs.push(&s.ssm);
        }
        for s in self.qsa_states.iter().flatten() {
            bufs.push(&s.k);
            bufs.push(&s.v);
            bufs.push(&s.raw_k);
            bufs.push(&s.pool_k);
        }
        if let Some(p) = &self.ple_state {
            bufs.push(p);
        }
        bufs.push(&self.sc.res_hc);
        self.ctx.clear_buffers(&bufs)?;
        self.history.clear();
        Ok(())
    }

    /// 挂载显存专家缓存。
    #[must_use]
    pub fn with_expert_cache(mut self, cache: Option<ExpertCache>) -> Self {
        self.expert_cache = cache;
        self
    }

    /// 专家缓存槽位数。
    #[must_use]
    pub fn expert_cache_slots(&self) -> usize {
        self.expert_cache
            .as_ref()
            .map_or(0, ExpertCache::slot_count)
    }

    /// 当前已处理 token 数。
    #[must_use]
    pub const fn position(&self) -> usize {
        self.history.len()
    }

    /// 顺序处理提示 token，返回最后一个位置的 logits。
    ///
    /// # Errors
    /// 上下文超长或前向失败时返回错误。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        if self.history.len() + tokens.len() > self.max_ctx {
            return Err(EngineError::new(format!("上下文超出上限 {}", self.max_ctx)));
        }
        let mut logits = Vec::new();
        for &t in tokens {
            logits = self.step(t)?;
        }
        Ok(logits)
    }

    /// 单 token 前进一步并返回全部词表 logits。
    ///
    /// # Errors
    /// 上下文超长、张量读取或 GPU 执行失败时返回错误。
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, EngineError> {
        let t0 = Instant::now();
        let pos = self.history.len();
        if pos >= self.max_ctx {
            return Err(EngineError::new("达到上下文长度上限"));
        }
        let pos_u32 = to_u32(pos)?;
        let row_b = usize::try_from(self.token_info.dtype.row_bytes(self.token_info.ne0())?)
            .map_err(|_| EngineError::new("嵌入行宽溢出"))?;
        let tok_idx = usize::try_from(token).map_err(|_| EngineError::new("token 编号溢出"))?;
        let t_rows = usize::try_from(self.token_info.row_count())
            .map_err(|_| EngineError::new("嵌入行数溢出"))?;
        if tok_idx >= t_rows {
            return Err(EngineError::new(format!("token id {token} 超出词表")));
        }
        let start = tok_idx * row_b;
        let ne0 =
            usize::try_from(self.token_info.ne0()).map_err(|_| EngineError::new("嵌入宽度溢出"))?;
        let mut emb = vec![0.0f32; ne0];
        let raw_row = &self.gguf.tensor_data("token_embd.weight")?[start..start + row_b];
        quant::dequantize(self.token_info.dtype, raw_row, ne0, &mut emb)?;
        self.ctx.write_f32(&self.sc.embd, 0, &emb);
        {
            let mut b = GpuBatch::new(&self.ctx);
            for c in 0..self.cfg.hc_count {
                self.ops.copy_f32(
                    &mut b,
                    &self.sc.embd,
                    0,
                    &self.sc.res_hc,
                    c * self.cfg.hidden,
                    self.cfg.hidden,
                )?;
            }
            b.submit()?;
        }

        let mut expert_ms_total = 0.0;
        for il in 0..self.cfg.n_layer {
            self.layer_step(il, pos_u32, token, &mut expert_ms_total)?;
        }

        let mut b = GpuBatch::new(&self.ctx);
        self.append_hot_ops(&mut b)?;
        self.append_moe_combine(&mut b)?;
        self.hc_pre(
            &mut b,
            &self.sc.res_hc,
            &self.out_norm,
            &self.out_down,
            &self.out_up,
            &self.sc.cur,
        )?;
        self.lm_head.gemv(
            &self.ops,
            &mut b,
            &self.sc.cur,
            0,
            &self.sc.logits,
            0,
            0,
            self.lm_head.rows,
        )?;
        let byte_len = u64::try_from(self.cfg.vocab_size * 4)
            .map_err(|_| EngineError::new("logits 字节数溢出"))?;
        let raw = b.submit_read_into(&self.sc.logits, 0, byte_len, &self.read_staging)?;
        let logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.history.push(token);
        self.last_stats = StepStats {
            pos,
            step_ms: t0.elapsed().as_secs_f64() * 1000.0,
            expert_ms: expert_ms_total,
            cached_experts: 0,
        };
        Ok(logits)
    }

    pub(super) fn hc_pre(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        norm: &wgpu::Buffer,
        down: &GpuWeight,
        up: &GpuWeight,
        mixed_out: &wgpu::Buffer,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        self.ops.rmsnorm(
            batch,
            res_hc,
            0,
            norm,
            0,
            hidden,
            &self.sc.xn,
            0,
            hidden,
            hc,
            self.cfg.rms_eps,
            false,
        )?;
        down.gemv(
            &self.ops,
            batch,
            &self.sc.xn,
            0,
            &self.sc.lo_inj,
            0,
            0,
            down.rows,
        )?;
        self.ops
            .scale_f32(batch, &self.sc.lo_inj, 0, down.rows, 1.0 / hc as f32)?;
        self.ops
            .silu_f32(batch, &self.sc.lo_inj, 0, self.cfg.hc_low_rank)?;
        up.gemv(
            &self.ops,
            batch,
            &self.sc.lo_inj,
            0,
            &self.sc.gate,
            0,
            0,
            up.rows,
        )?;
        let has_inject = down.rows > self.cfg.hc_low_rank;
        self.ops.hc_mix(
            batch,
            &self.sc.xn,
            &self.sc.gate,
            &self.sc.lo_inj,
            mixed_out,
            &self.sc.inject,
            hidden,
            hc,
            self.cfg.hc_low_rank,
            has_inject,
        )
    }
}
