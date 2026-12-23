#![allow(unsafe_code, reason = "只读权重 mmap")]
//! 非专家 BF16 权重与元数据加载。

use crate::error::EngineError;
use half::bf16;
use memmap2::Mmap;
use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use super::types::*;

#[derive(Debug, Deserialize)]
pub struct TensorEntry {
    offset: usize,
    size: usize,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct IndexFile {
    bf16: HashMap<String, TensorEntry>,
}

#[derive(Debug)]
pub struct DenseFile {
    pub mmap: Mmap,
    pub entries: HashMap<String, TensorEntry>,
}

impl DenseFile {
    pub fn open(path: &Path) -> Result<Self, EngineError> {
        let f = File::open(path)?;
        let mmap = unsafe { Mmap::map(&f) }?;
        let idx_path = path.with_file_name("weights_index.json");
        let text = std::fs::read_to_string(&idx_path)?;
        let idx: IndexFile = serde_json::from_str(&text)?;
        Ok(Self {
            mmap,
            entries: idx.bf16,
        })
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry, EngineError> {
        self.entries
            .get(name)
            .ok_or_else(|| EngineError::new(format!("dense 缺少张量 {name}")))
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8], EngineError> {
        let e = self.entry(name)?;
        let end = e
            .offset
            .checked_add(e.size)
            .ok_or_else(|| EngineError::new("张量偏移溢出"))?;
        self.mmap
            .get(e.offset..end)
            .ok_or_else(|| EngineError::new(format!("张量 {name} 超出文件")))
    }

    pub fn bf16_f32(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        let raw = self.bytes(name)?;
        if !raw.len().is_multiple_of(2) {
            return Err(EngineError::new(format!("张量 {name} 字节非偶数")));
        }
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect())
    }

    pub fn bf16_i64(&self, name: &str) -> Result<Vec<i64>, EngineError> {
        let e = self.entry(name)?;
        if e.dtype != "I64" {
            return Err(EngineError::new(format!("张量 {name} 非 I64")));
        }
        let raw = self.bytes(name)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    }

    pub fn plus_one_bf16(&self, name: &str) -> Result<Vec<u8>, EngineError> {
        let raw = self.bytes(name)?;
        let mut out = Vec::with_capacity(raw.len());
        for c in raw.as_chunks::<2>().0.iter() {
            let v = bf16::from_le_bytes(*c).to_f32() + 1.0;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        Ok(out)
    }

    pub fn concat_rows(&self, names: &[String]) -> Result<Vec<u8>, EngineError> {
        let mut out = Vec::new();
        for n in names {
            out.extend_from_slice(self.bytes(n)?);
        }
        Ok(out)
    }

    pub fn concat_padded_rows(
        &self,
        names: &[String],
        n_pad: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let data = self.concat_rows(names)?;
        let mut rows_total = 0usize;
        for n in names {
            rows_total += self.entry(n)?.shape.first().copied().unwrap_or(1);
        }
        if rows_total == 0 || !data.len().is_multiple_of(rows_total) || n_pad < rows_total {
            return Err(EngineError::new("权重拼接行数不匹配"));
        }
        let row_bytes = data.len() / rows_total;
        let mut out = vec![0u8; n_pad * row_bytes];
        out[..data.len()].copy_from_slice(&data);
        Ok(out)
    }
}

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
    df: &DenseFile,
    prefix: &str,
) -> Result<HcWeights, EngineError> {
    let norm_f32 = df.bf16_f32(&(prefix.to_owned() + "hc_norm.weight"))?;
    let norm_w = to_dev_f32(ctx, up, &norm_f32)?;
    let down = prefix.to_owned() + "input_mix_weight_down.weight";
    let inject = prefix.to_owned() + "block_inject_weight.weight";
    let w_down_cat_bytes = if df.entries.contains_key(&inject) {
        let names = vec![down, inject];
        df.concat_padded_rows(&names, 512)?
    } else {
        let d = df.bytes(&down)?;
        let mut v = vec![0u8; 512 * HC_WIDTH * 2];
        v[..d.len()].copy_from_slice(d);
        v
    };
    let w_down_cat = to_dev_bytes(ctx, up, &w_down_cat_bytes)?;
    let w_up = to_dev_bytes(
        ctx,
        up,
        df.bytes(&(prefix.to_owned() + "input_mix_weight_up.weight"))?,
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
    df: &DenseFile,
    lp: &str,
) -> Result<GdnWeights, EngineError> {
    let p = lp.to_owned() + "linear_attn.";
    let names = vec![
        format!("{p}in_proj_qkv.weight"),
        format!("{p}in_proj_z.weight"),
        format!("{p}in_proj_a.weight"),
        format!("{p}in_proj_b.weight"),
    ];
    let w_lin_b = df.concat_padded_rows(&names, GDN_LIN_N_PAD)?;
    let w_lin = to_dev_bytes(ctx, up, &w_lin_b)?;
    let conv_w = to_dev_bytes(ctx, up, df.bytes(&(p.clone() + "conv1d.weight"))?)?;
    let norm_w = to_dev_f32(ctx, up, &df.bf16_f32(&(p.clone() + "norm.weight"))?)?;
    let a_log = to_dev_f32(ctx, up, &df.bf16_f32(&(p.clone() + "A_log"))?)?;
    let dt_bias = to_dev_bytes(ctx, up, df.bytes(&(p.clone() + "dt_bias"))?)?;
    let w_out = to_dev_bytes(ctx, up, df.bytes(&(p + "out_proj.weight"))?)?;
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
    df: &DenseFile,
    lp: &str,
) -> Result<QsaWeights, EngineError> {
    let p = lp.to_owned() + "self_attn.";
    let names = vec![
        format!("{p}q_proj.weight"),
        format!("{p}k_proj.weight"),
        format!("{p}v_proj.weight"),
    ];
    let w_qkv = to_dev_bytes(ctx, up, &df.concat_rows(&names)?)?;
    let w_o = to_dev_bytes(ctx, up, df.bytes(&(p.clone() + "o_proj.weight"))?)?;
    let w_idx = to_dev_bytes(
        ctx,
        up,
        &df.concat_padded_rows(&[format!("{p}indexer.index_qk_proj.weight")], IDX_N_PAD)?,
    )?;
    let q_norm = to_dev_bytes(ctx, up, &df.plus_one_bf16(&(p.clone() + "q_norm.weight"))?)?;
    let k_norm = to_dev_bytes(ctx, up, &df.plus_one_bf16(&(p.clone() + "k_norm.weight"))?)?;
    let idx_q_norm = to_dev_bytes(
        ctx,
        up,
        &df.plus_one_bf16(&(p.clone() + "indexer.q_layernorm.weight"))?,
    )?;
    let idx_k_norm = to_dev_bytes(
        ctx,
        up,
        &df.plus_one_bf16(&(p + "indexer.k_layernorm.weight"))?,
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
    df: &DenseFile,
    lp: &str,
) -> Result<MoeWeights, EngineError> {
    let p = lp.to_owned() + "mlp.";
    let w_router = to_dev_bytes(ctx, up, df.bytes(&(p.clone() + "gate.weight"))?)?;
    let w_sgate = to_dev_bytes(
        ctx,
        up,
        &df.concat_padded_rows(&[format!("{p}shared_expert_gate.weight")], 256)?,
    )?;
    let gu_names = vec![
        format!("{p}shared_expert.gate_proj.weight"),
        format!("{p}shared_expert.up_proj.weight"),
    ];
    let s_gu = to_dev_bytes(ctx, up, &df.concat_rows(&gu_names)?)?;
    let s_down = to_dev_bytes(ctx, up, df.bytes(&(p + "shared_expert.down_proj.weight"))?)?;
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
    pub df: DenseFile,
    pub lm_head: DevBuf,
    pub mixer: HcWeights,
    pub ple: PleWeights,
    pub layers: Vec<LayerWeights>,
}

pub fn find_weights_dir(model_path: &Path) -> Result<PathBuf, EngineError> {
    if let Ok(d) = std::env::var("NIQ_WEIGHTS_DIR") {
        let p = PathBuf::from(d);
        if p.join("dense_bf16.bin").exists() {
            return Ok(p);
        }
        return Err(EngineError::new(format!(
            "NIQ_WEIGHTS_DIR 目录缺少 dense_bf16.bin: {}",
            p.display()
        )));
    }
    if let Some(parent) = model_path.parent() {
        for cand in [parent.join("qwen4_l0_weights"), parent.to_path_buf()] {
            if cand.join("dense_bf16.bin").exists() {
                return Ok(cand);
            }
        }
    }
    Err(EngineError::new(
        "未找到权重目录：请设置 NIQ_WEIGHTS_DIR 或在模型同目录放置 qwen4_l0_weights",
    ))
}

pub fn load_weights(ctx: &ZeContext, dir: &Path) -> Result<ModelWeights, EngineError> {
    let mut up = Uploader::new(ctx)?;
    let df = DenseFile::open(&dir.join("dense_bf16.bin"))?;
    let lm_head = to_dev_bytes(ctx, &mut up, df.bytes("lm_head.weight")?)?;
    let mixer = load_hc(
        ctx,
        &mut up,
        &df,
        "model.language_model.hyper_connection_mixer.",
    )?;
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let lp = layer_prefix(l);
        let hc_attn = load_hc(ctx, &mut up, &df, &(lp.clone() + "attn_hyper_connection."))?;
        let hc_mlp = load_hc(ctx, &mut up, &df, &(lp.clone() + "mlp_hyper_connection."))?;
        let moe = load_moe(ctx, &mut up, &df, &lp)?;
        if is_qsa_layer(l) {
            layers.push(LayerWeights {
                hc_attn,
                hc_mlp,
                gdn: None,
                qsa: Some(load_qsa(ctx, &mut up, &df, &lp)?),
                moe,
            });
        } else {
            layers.push(LayerWeights {
                hc_attn,
                hc_mlp,
                gdn: Some(load_gdn(ctx, &mut up, &df, &lp)?),
                qsa: None,
                moe,
            });
        }
    }
    let pp = "model.language_model.layers.1.ple.";
    let ple = PleWeights {
        w_key: to_dev_bytes(
            ctx,
            &mut up,
            df.bytes(&(pp.to_owned() + "key_proj.weight"))?,
        )?,
        w_val: to_dev_bytes(
            ctx,
            &mut up,
            df.bytes(&(pp.to_owned() + "value_proj.weight"))?,
        )?,
        norm_key: to_dev_f32(
            ctx,
            &mut up,
            &df.bf16_f32(&(pp.to_owned() + "norm_key.weight"))?,
        )?,
        norm_query: to_dev_f32(
            ctx,
            &mut up,
            &df.bf16_f32(&(pp.to_owned() + "norm_query.weight"))?,
        )?,
        norm_conv: to_dev_f32(
            ctx,
            &mut up,
            &df.bf16_f32(&(pp.to_owned() + "norm_conv.weight"))?,
        )?,
        conv_w: to_dev_bytes(ctx, &mut up, df.bytes(&(pp.to_owned() + "conv1d.weight"))?)?,
    };
    Ok(ModelWeights {
        df,
        lm_head,
        mixer,
        ple,
        layers,
    })
}
