//! Qwen4 视觉塔（ViT 27 层 + merger）L0 前向。

use super::types::{ceil_div, to_i32, to_u32};
use super::weights::Uploader;
use crate::config::VisionConfig;
use crate::error::EngineError;
use crate::st::StStore;
use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::{DevBuf, HostBuf, KArg, ZeContext, ZeList};

use super::vision_pre::PreparedImage;

const VIS_DIM: usize = 1152;
const VIS_HEAD_DIM: usize = 72;
const VIS_HEADS: usize = 16;
const VIS_LN_EPS: f32 = 1e-6;
const VIS_ROPE_THETA: f32 = 10_000.0;

fn load_dev(
    ctx: &ZeContext,
    up: &mut Uploader,
    st: &StStore,
    name: &str,
) -> Result<DevBuf, EngineError> {
    let bytes = st.bytes(name)?;
    let b = ctx.alloc_device(bytes.len().max(256))?;
    up.upload_to(&b, &bytes)?;
    Ok(b)
}

struct BlockW {
    n1w: DevBuf,
    n1b: DevBuf,
    n2w: DevBuf,
    n2b: DevBuf,
    qw: DevBuf,
    qb: DevBuf,
    ow: DevBuf,
    ob: DevBuf,
    f1w: DevBuf,
    f1b: DevBuf,
    f2w: DevBuf,
    f2b: DevBuf,
}

impl BlockW {
    fn load(
        ctx: &ZeContext,
        up: &mut Uploader,
        st: &StStore,
        i: usize,
    ) -> Result<Self, EngineError> {
        let p = format!("model.visual.blocks.{i}.");
        Ok(Self {
            n1w: load_dev(ctx, up, st, &format!("{p}norm1.weight"))?,
            n1b: load_dev(ctx, up, st, &format!("{p}norm1.bias"))?,
            n2w: load_dev(ctx, up, st, &format!("{p}norm2.weight"))?,
            n2b: load_dev(ctx, up, st, &format!("{p}norm2.bias"))?,
            qw: load_dev(ctx, up, st, &format!("{p}attn.qkv.weight"))?,
            qb: load_dev(ctx, up, st, &format!("{p}attn.qkv.bias"))?,
            ow: load_dev(ctx, up, st, &format!("{p}attn.proj.weight"))?,
            ob: load_dev(ctx, up, st, &format!("{p}attn.proj.bias"))?,
            f1w: load_dev(ctx, up, st, &format!("{p}mlp.linear_fc1.weight"))?,
            f1b: load_dev(ctx, up, st, &format!("{p}mlp.linear_fc1.bias"))?,
            f2w: load_dev(ctx, up, st, &format!("{p}mlp.linear_fc2.weight"))?,
            f2b: load_dev(ctx, up, st, &format!("{p}mlp.linear_fc2.bias"))?,
        })
    }
}

pub struct VisionEncoder {
    ctx: ZeContext,
    up: Uploader,
    list: ZeList,
    patch_w: DevBuf,
    patch_b: DevBuf,
    pos_embed: DevBuf,
    blocks: Vec<BlockW>,
    m_nw: DevBuf,
    m_nb: DevBuf,
    m_f1w: DevBuf,
    m_f1b: DevBuf,
    m_f2w: DevBuf,
    m_f2b: DevBuf,
    mlp_dim: usize,
}

impl VisionEncoder {
    pub fn load(ctx: &ZeContext, st: &StStore, cfg: &VisionConfig) -> Result<Self, EngineError> {
        if cfg.hidden_size != VIS_DIM || cfg.num_heads != VIS_HEADS || cfg.patch_size != 16 {
            return Err(EngineError::new("视觉塔超参与内置视觉内核不匹配"));
        }
        if !st.contains("model.visual.patch_embed.proj.weight") {
            return Err(EngineError::new(
                "模型目录缺少 model.visual.* 视觉权重，请先运行转换脚本 --only-vision",
            ));
        }
        let mut up = Uploader::new(ctx)?;
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let list = ctx.create_list(&queue)?;
        let patch_w = load_dev(ctx, &mut up, st, "model.visual.patch_embed.proj.weight")?;
        let patch_b = load_dev(ctx, &mut up, st, "model.visual.patch_embed.proj.bias")?;
        let pos_embed = load_dev(ctx, &mut up, st, "model.visual.pos_embed.weight")?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(BlockW::load(ctx, &mut up, st, i)?);
        }
        let mp = "model.visual.merger.";
        let m_nw = load_dev(ctx, &mut up, st, &format!("{mp}norm.weight"))?;
        let m_nb = load_dev(ctx, &mut up, st, &format!("{mp}norm.bias"))?;
        let m_f1w = load_dev(ctx, &mut up, st, &format!("{mp}linear_fc1.weight"))?;
        let m_f1b = load_dev(ctx, &mut up, st, &format!("{mp}linear_fc1.bias"))?;
        let m_f2w = load_dev(ctx, &mut up, st, &format!("{mp}linear_fc2.weight"))?;
        let m_f2b = load_dev(ctx, &mut up, st, &format!("{mp}linear_fc2.bias"))?;
        Ok(Self {
            ctx: ctx.clone(),
            up,
            list,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            m_nw,
            m_nb,
            m_f1w,
            m_f1b,
            m_f2w,
            m_f2b,
            mlp_dim: cfg.intermediate_size,
        })
    }

    #[allow(clippy::too_many_arguments, reason = "视觉 GEMM 矩阵与偏置形状参数")]
    fn gemm(
        &self,
        kt: &KernelTable,
        a: usize,
        w: usize,
        bias: usize,
        res: usize,
        out: usize,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
    ) -> Result<(), EngineError> {
        let gx = ceil_div(m, 32) * ceil_div(n, 32);
        self.kt_launch(
            kt,
            "niq_vis_gemm",
            gx,
            &[
                KArg::Ptr(a),
                KArg::Ptr(w),
                KArg::Ptr(bias),
                KArg::Ptr(res),
                KArg::Ptr(out),
                KArg::I32(to_i32(m)?),
                KArg::I32(to_i32(n)?),
                KArg::I32(to_i32(k)?),
                KArg::I32(mode),
            ],
        )
    }

    fn kt_launch(
        &self,
        kt: &KernelTable,
        key: &str,
        gx: usize,
        args: &[KArg],
    ) -> Result<(), EngineError> {
        kt.launch(&self.list, key, to_u32(gx, "视觉内核 grid")?, args)?;
        self.list.barrier()?;
        Ok(())
    }

    fn ln(
        &self,
        kt: &KernelTable,
        x: usize,
        w: usize,
        b: usize,
        out: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        self.kt_launch(
            kt,
            "niq_vis_ln",
            rows,
            &[
                KArg::Ptr(x),
                KArg::Ptr(w),
                KArg::Ptr(b),
                KArg::Ptr(out),
                KArg::I32(to_i32(rows)?),
                KArg::I32(to_i32(VIS_DIM)?),
                KArg::F32(VIS_LN_EPS),
            ],
        )
    }

    pub fn encode(
        &mut self,
        kt: &KernelTable,
        img: &PreparedImage,
        out_feat: &mut Vec<u16>,
    ) -> Result<usize, EngineError> {
        let p = img.patch_count(3 * 2 * 16 * 16);
        if p == 0 || !p.is_multiple_of(4) {
            return Err(EngineError::new(format!("视觉 patch 数 {p} 非法")));
        }
        let dev = &self.ctx;
        let patch_in = dev.alloc_device(p * 1536 * 2)?;
        let pos_idx = dev.alloc_device(img.interp_idx.len() * 4)?;
        let pos_w = dev.alloc_device(img.interp_w.len() * 4)?;
        let pos_hw = dev.alloc_device(img.pos_hw.len() * 4)?;
        self.up
            .upload_to(&patch_in, bytemuck::cast_slice(&img.patches_bf16))?;
        self.up
            .upload_to(&pos_idx, bytemuck::cast_slice(&img.interp_idx))?;
        self.up
            .upload_to(&pos_w, bytemuck::cast_slice(&img.interp_w))?;
        self.up
            .upload_to(&pos_hw, bytemuck::cast_slice(&img.pos_hw))?;

        let hidden = dev.alloc_device(p * VIS_DIM * 2)?;
        let ln_buf = dev.alloc_device(p * VIS_DIM * 2)?;
        let qkv_raw = dev.alloc_device(p * 3 * VIS_DIM * 2)?;
        let qkv_rope = dev.alloc_device(p * 3 * VIS_DIM * 2)?;
        let attn_out = dev.alloc_device(p * VIS_DIM * 2)?;
        let fc1_out = dev.alloc_device(p * self.mlp_dim * 2)?;

        self.gemm(
            kt,
            patch_in.addr(),
            self.patch_w.addr(),
            self.patch_b.addr(),
            0,
            hidden.addr(),
            p,
            VIS_DIM,
            1536,
            0,
        )?;
        self.kt_launch(
            kt,
            "niq_vis_pos",
            p,
            &[
                KArg::Ptr(hidden.addr()),
                KArg::Ptr(self.pos_embed.addr()),
                KArg::Ptr(pos_idx.addr()),
                KArg::Ptr(pos_w.addr()),
                KArg::I32(to_i32(p)?),
                KArg::I32(to_i32(VIS_DIM)?),
            ],
        )?;

        for blk in &self.blocks {
            self.ln(
                kt,
                hidden.addr(),
                blk.n1w.addr(),
                blk.n1b.addr(),
                ln_buf.addr(),
                p,
            )?;
            self.gemm(
                kt,
                ln_buf.addr(),
                blk.qw.addr(),
                0,
                0,
                qkv_raw.addr(),
                p,
                3 * VIS_DIM,
                VIS_DIM,
                0,
            )?;
            self.kt_launch(
                kt,
                "niq_vis_rope",
                ceil_div(p * 2 * VIS_DIM, 64),
                &[
                    KArg::Ptr(qkv_raw.addr()),
                    KArg::Ptr(blk.qb.addr()),
                    KArg::Ptr(pos_hw.addr()),
                    KArg::Ptr(qkv_rope.addr()),
                    KArg::I32(to_i32(p)?),
                    KArg::I32(to_i32(VIS_DIM)?),
                    KArg::I32(to_i32(VIS_HEAD_DIM)?),
                    KArg::F32(VIS_ROPE_THETA),
                ],
            )?;
            self.kt_launch(
                kt,
                "niq_vis_sdpa",
                ceil_div(p, 32) * VIS_HEADS,
                &[
                    KArg::Ptr(qkv_rope.addr()),
                    KArg::Ptr(attn_out.addr()),
                    KArg::I32(to_i32(p)?),
                    KArg::I32(to_i32(VIS_DIM)?),
                    KArg::I32(to_i32(VIS_HEADS)?),
                    KArg::F32(1.0 / 72.0_f32.sqrt()),
                    KArg::I32(to_i32(VIS_HEAD_DIM)?),
                ],
            )?;
            self.gemm(
                kt,
                attn_out.addr(),
                blk.ow.addr(),
                blk.ob.addr(),
                hidden.addr(),
                hidden.addr(),
                p,
                VIS_DIM,
                VIS_DIM,
                0,
            )?;
            self.ln(
                kt,
                hidden.addr(),
                blk.n2w.addr(),
                blk.n2b.addr(),
                ln_buf.addr(),
                p,
            )?;
            self.gemm(
                kt,
                ln_buf.addr(),
                blk.f1w.addr(),
                blk.f1b.addr(),
                0,
                fc1_out.addr(),
                p,
                self.mlp_dim,
                VIS_DIM,
                1,
            )?;
            self.gemm(
                kt,
                fc1_out.addr(),
                blk.f2w.addr(),
                blk.f2b.addr(),
                hidden.addr(),
                hidden.addr(),
                p,
                VIS_DIM,
                self.mlp_dim,
                0,
            )?;
            self.list.exec_sync()?;
        }

        let n_tok = p / 4;
        self.ln(
            kt,
            hidden.addr(),
            self.m_nw.addr(),
            self.m_nb.addr(),
            ln_buf.addr(),
            p,
        )?;
        self.gemm(
            kt,
            ln_buf.addr(),
            self.m_f1w.addr(),
            self.m_f1b.addr(),
            0,
            fc1_out.addr(),
            n_tok,
            4 * VIS_DIM,
            4 * VIS_DIM,
            2,
        )?;
        self.gemm(
            kt,
            fc1_out.addr(),
            self.m_f2w.addr(),
            self.m_f2b.addr(),
            0,
            attn_out.addr(),
            n_tok,
            2048,
            4 * VIS_DIM,
            0,
        )?;

        let host: HostBuf = dev.alloc_host(n_tok * 2048 * 2)?;
        self.list
            .copy(host.addr(), attn_out.addr(), n_tok * 2048 * 2)?;
        self.list.exec_sync()?;
        let vals = host.slice::<u16>()?;
        out_feat.clear();
        out_feat.extend_from_slice(&vals[..n_tok * 2048]);
        Ok(n_tok)
    }
}
