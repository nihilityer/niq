//! 非专家 `BF16` 权重加载（从标准 `safetensors` 分片读取后上传显存）。

use crate::error::EngineError;
use crate::st::{StStore, StTensor};
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList};

use super::types::*;

#[derive(Debug)]
pub struct Uploader {
    staging: HostBuf,
    pub list: ZeList,
}

impl Uploader {
    pub fn new(ctx: &ZeContext) -> Result<Self, EngineError> {
        let staging = ctx.alloc_host(32 * 1024 * 1024)?;
        let queue = ctx.create_queue(ctx.compute_ordinal())?;
        let list = ctx.create_list(&queue)?;
        Ok(Self { staging, list })
    }

    pub fn upload_to(&mut self, dst: &DevBuf, bytes: &[u8]) -> Result<(), EngineError> {
        self.upload_addr(dst.addr(), bytes)
    }

    pub fn upload_addr(&mut self, dst_addr: usize, bytes: &[u8]) -> Result<(), EngineError> {
        let cap = self.staging.size();
        let mut done = 0usize;
        while done < bytes.len() {
            let end = (done + cap).min(bytes.len());
            let chunk = bytes
                .get(done..end)
                .ok_or_else(|| EngineError::new("上传切片越界"))?;
            self.staging.write_bytes(chunk)?;
            self.list
                .copy(dst_addr + done, self.staging.addr(), chunk.len())?;
            self.list.exec_sync()?;
            done = end;
        }
        Ok(())
    }
}

pub fn to_dev_bytes(
    ctx: &ZeContext,
    up: &mut Uploader,
    bytes: &[u8],
) -> Result<DevBuf, EngineError> {
    let b = ctx.alloc_device(bytes.len().max(256))?;
    up.upload_to(&b, bytes)?;
    Ok(b)
}

pub fn to_dev_f32(ctx: &ZeContext, up: &mut Uploader, vals: &[f32]) -> Result<DevBuf, EngineError> {
    to_dev_bytes(ctx, up, bytemuck::cast_slice(vals))
}

pub fn layer_prefix(l: usize) -> String {
    format!("model.language_model.layers.{l}.")
}

#[derive(Debug)]
pub struct HcWeights {
    pub norm_w: DevBuf,
    pub w_down_cat: DevBuf,
    pub w_up: DevBuf,
}

impl HcWeights {
    pub fn down_addr(&self) -> usize {
        self.w_down_cat.addr()
    }

    pub fn inject_addr(&self) -> usize {
        self.w_down_cat.offset_addr(HC_LOW_RANK * HC_WIDTH * 2)
    }
}

fn load_hc(
    ctx: &ZeContext,
    up: &mut Uploader,
    st: &StStore,
    prefix: &str,
) -> Result<HcWeights, EngineError> {
    let norm_f32 = st.bf16_f32(&(prefix.to_owned() + "hc_norm.weight"))?;
    let norm_w = to_dev_f32(ctx, up, &norm_f32)?;
    let down = prefix.to_owned() + "input_mix_weight_down.weight";
    let inject = prefix.to_owned() + "block_inject_weight.weight";
    let w_down_cat_bytes = if st.contains(&inject) {
        let names = vec![down, inject];
        st.concat_padded_rows(&names, 512)?
    } else {
        let d = st.bytes(&down)?;
        let mut v = vec![0u8; 512 * HC_WIDTH * 2];
        v[..d.len()].copy_from_slice(&d);
        v
    };
    let w_down_cat = to_dev_bytes(ctx, up, &w_down_cat_bytes)?;
    let w_up = to_dev_bytes(
        ctx,
        up,
        &st.bytes(&(prefix.to_owned() + "input_mix_weight_up.weight"))?,
    )?;
    Ok(HcWeights {
        norm_w,
        w_down_cat,
        w_up,
    })
}

#[derive(Debug)]
pub struct GdnWeights {
    pub w_lin: DevBuf,
    pub conv_w: DevBuf,
    pub norm_w: DevBuf,
    pub a_log: DevBuf,
    pub dt_bias: DevBuf,
    pub w_out: DevBuf,
}

fn load_gdn(
    ctx: &ZeContext,
    up: &mut Uploader,
    st: &StStore,
    lp: &str,
) -> Result<GdnWeights, EngineError> {
    let p = lp.to_owned() + "linear_attn.";
    let names = vec![
        format!("{p}in_proj_qkv.weight"),
        format!("{p}in_proj_z.weight"),
        format!("{p}in_proj_a.weight"),
        format!("{p}in_proj_b.weight"),
    ];
    let w_lin_b = st.concat_padded_rows(&names, GDN_LIN_N_PAD)?;
    let w_lin = to_dev_bytes(ctx, up, &w_lin_b)?;
    let conv_w = to_dev_bytes(ctx, up, &st.bytes(&(p.clone() + "conv1d.weight"))?)?;
    let norm_w = to_dev_f32(ctx, up, &st.bf16_f32(&(p.clone() + "norm.weight"))?)?;
    let a_log = to_dev_f32(ctx, up, &st.bf16_f32(&(p.clone() + "A_log"))?)?;
    let dt_bias = to_dev_bytes(ctx, up, &st.bytes(&(p.clone() + "dt_bias"))?)?;
    let w_out = to_dev_bytes(ctx, up, &st.bytes(&(p + "out_proj.weight"))?)?;
    Ok(GdnWeights {
        w_lin,
        conv_w,
        norm_w,
        a_log,
        dt_bias,
        w_out,
    })
}

#[derive(Debug)]
pub struct QsaWeights {
    pub w_qkv: DevBuf,
    pub w_o: DevBuf,
    pub w_idx: DevBuf,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub idx_q_norm: DevBuf,
    pub idx_k_norm: DevBuf,
}

fn load_qsa(
    ctx: &ZeContext,
    up: &mut Uploader,
    st: &StStore,
    lp: &str,
) -> Result<QsaWeights, EngineError> {
    let p = lp.to_owned() + "self_attn.";
    let names = vec![
        format!("{p}q_proj.weight"),
        format!("{p}k_proj.weight"),
        format!("{p}v_proj.weight"),
    ];
    let w_qkv = to_dev_bytes(ctx, up, &st.concat_rows(&names)?)?;
    let w_o = to_dev_bytes(ctx, up, &st.bytes(&(p.clone() + "o_proj.weight"))?)?;
    let w_idx = to_dev_bytes(
        ctx,
        up,
        &st.concat_padded_rows(&[format!("{p}indexer.index_qk_proj.weight")], IDX_N_PAD)?,
    )?;
    let q_norm = to_dev_bytes(ctx, up, &st.plus_one_bf16(&(p.clone() + "q_norm.weight"))?)?;
    let k_norm = to_dev_bytes(ctx, up, &st.plus_one_bf16(&(p.clone() + "k_norm.weight"))?)?;
    let idx_q_norm = to_dev_bytes(
        ctx,
        up,
        &st.plus_one_bf16(&(p.clone() + "indexer.q_layernorm.weight"))?,
    )?;
    let idx_k_norm = to_dev_bytes(
        ctx,
        up,
        &st.plus_one_bf16(&(p + "indexer.k_layernorm.weight"))?,
    )?;
    Ok(QsaWeights {
        w_qkv,
        w_o,
        w_idx,
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
    })
}

#[derive(Debug)]
pub struct MoeWeights {
    pub w_router: DevBuf,
    pub w_sgate: DevBuf,
    pub s_gu: DevBuf,
    pub s_down: DevBuf,
}

fn load_moe(
    ctx: &ZeContext,
    up: &mut Uploader,
    st: &StStore,
    lp: &str,
) -> Result<MoeWeights, EngineError> {
    let p = lp.to_owned() + "mlp.";
    let w_router = to_dev_bytes(ctx, up, &st.bytes(&(p.clone() + "gate.weight"))?)?;
    let w_sgate = to_dev_bytes(
        ctx,
        up,
        &st.concat_padded_rows(&[format!("{p}shared_expert_gate.weight")], 256)?,
    )?;
    let gu_names = vec![
        format!("{p}shared_expert.gate_proj.weight"),
        format!("{p}shared_expert.up_proj.weight"),
    ];
    let s_gu = to_dev_bytes(ctx, up, &st.concat_rows(&gu_names)?)?;
    let s_down = to_dev_bytes(ctx, up, &st.bytes(&(p + "shared_expert.down_proj.weight"))?)?;
    Ok(MoeWeights {
        w_router,
        w_sgate,
        s_gu,
        s_down,
    })
}

#[derive(Debug)]
pub struct LayerWeights {
    pub hc_attn: HcWeights,
    pub hc_mlp: HcWeights,
    pub gdn: Option<GdnWeights>,
    pub qsa: Option<QsaWeights>,
    pub moe: MoeWeights,
}

#[derive(Debug)]
pub struct PleWeights {
    pub w_key: DevBuf,
    pub w_val: DevBuf,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub norm_conv: DevBuf,
    pub conv_w: DevBuf,
}

#[derive(Debug)]
pub struct ModelWeights {
    pub embed: StTensor,
    pub lm_head: DevBuf,
    pub mixer: HcWeights,
    pub ple: PleWeights,
    pub layers: Vec<LayerWeights>,
}

pub fn load_weights(
    ctx: &ZeContext,
    st: &StStore,
    ple_layer: usize,
) -> Result<ModelWeights, EngineError> {
    let mut up = Uploader::new(ctx)?;
    let embed = st.tensor("model.language_model.embed_tokens.weight")?;
    if embed.dtype != "BF16" {
        return Err(EngineError::new("embed_tokens 不是 BF16 张量"));
    }
    let lm_head = to_dev_bytes(ctx, &mut up, &st.bytes("lm_head.weight")?)?;
    let mixer = load_hc(
        ctx,
        &mut up,
        st,
        "model.language_model.hyper_connection_mixer.",
    )?;
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let lp = layer_prefix(l);
        let hc_attn = load_hc(ctx, &mut up, st, &(lp.clone() + "attn_hyper_connection."))?;
        let hc_mlp = load_hc(ctx, &mut up, st, &(lp.clone() + "mlp_hyper_connection."))?;
        let moe = load_moe(ctx, &mut up, st, &lp)?;
        if is_qsa_layer(l) {
            layers.push(LayerWeights {
                hc_attn,
                hc_mlp,
                gdn: None,
                qsa: Some(load_qsa(ctx, &mut up, st, &lp)?),
                moe,
            });
        } else {
            layers.push(LayerWeights {
                hc_attn,
                hc_mlp,
                gdn: Some(load_gdn(ctx, &mut up, st, &lp)?),
                qsa: None,
                moe,
            });
        }
    }
    let pp = format!("model.language_model.layers.{ple_layer}.ple.");
    let ple = PleWeights {
        w_key: to_dev_bytes(ctx, &mut up, &st.bytes(&(pp.clone() + "key_proj.weight"))?)?,
        w_val: to_dev_bytes(
            ctx,
            &mut up,
            &st.bytes(&(pp.clone() + "value_proj.weight"))?,
        )?,
        norm_key: to_dev_f32(
            ctx,
            &mut up,
            &st.bf16_f32(&(pp.clone() + "norm_key.weight"))?,
        )?,
        norm_query: to_dev_f32(
            ctx,
            &mut up,
            &st.bf16_f32(&(pp.clone() + "norm_query.weight"))?,
        )?,
        norm_conv: to_dev_f32(
            ctx,
            &mut up,
            &st.bf16_f32(&(pp.clone() + "norm_conv.weight"))?,
        )?,
        conv_w: to_dev_bytes(ctx, &mut up, &st.bytes(&(pp + "conv1d.weight"))?)?,
    };
    Ok(ModelWeights {
        embed,
        lm_head,
        mixer,
        ple,
        layers,
    })
}
