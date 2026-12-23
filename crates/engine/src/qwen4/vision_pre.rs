//! 图像预处理（缩放、切块与插值位置表）。

use crate::config::VisionConfig;
use crate::error::EngineError;
use crate::vision::ImageInput;
use half::bf16;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawPreSize {
    shortest_edge: usize,
    longest_edge: usize,
}

#[derive(Debug, Deserialize)]
struct RawPreprocess {
    size: RawPreSize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct PreprocessParams {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl PreprocessParams {
    pub fn from_dir(dir: &Path) -> Result<Self, EngineError> {
        let raw: RawPreprocess = serde_json::from_slice(
            &std::fs::read(dir.join("preprocessor_config.json")).map_err(|e| {
                EngineError::new(format!("读取 preprocessor_config.json 失败: {e}"))
            })?,
        )?;
        Ok(Self {
            min_pixels: raw.size.shortest_edge,
            max_pixels: raw.size.longest_edge,
            mean: raw.image_mean,
            std: raw.image_std,
        })
    }
}

#[derive(Debug)]
pub struct PreparedImage {
    pub patches_bf16: Vec<u16>,
    pub interp_idx: Vec<i32>,
    pub interp_w: Vec<f32>,
    pub pos_hw: Vec<i32>,
    pub rel_pos: Vec<[i32; 3]>,
    pub max_rel_plus1: usize,
}

impl PreparedImage {
    pub const fn patch_count(&self, patch_dim: usize) -> usize {
        self.patches_bf16.len() / patch_dim
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    reason = "图像几何像素与浮点坐标换算"
)]
fn smart_resize(
    h: usize,
    w: usize,
    factor: usize,
    min_px: usize,
    max_px: usize,
) -> Result<(usize, usize), EngineError> {
    if min_px == 0 || max_px < min_px {
        return Err(EngineError::new("图像像素范围配置非法"));
    }
    let ratio = h.max(w) as f64 / h.min(w).max(1) as f64;
    if ratio > 200.0 {
        return Err(EngineError::new(format!("图像长宽比 {ratio:.1} 超过 200")));
    }
    let ff = factor as f64;
    let hf = h as f64 / ff;
    let wf = w as f64 / ff;
    let mut hb = hf.round_ties_even() * factor as f64;
    let mut wb = wf.round_ties_even() * factor as f64;
    if hb * wb > max_px as f64 {
        let beta = (h as f64 * w as f64 / max_px as f64).sqrt();
        hb = factor as f64 * (h as f64 / beta / ff).floor().max(1.0);
        wb = factor as f64 * (w as f64 / beta / ff).floor().max(1.0);
        if hb * wb > max_px as f64 {
            hb = factor as f64;
            wb = factor as f64;
        }
    } else if hb * wb < min_px as f64 {
        let beta = (min_px as f64 / (h as f64 * w as f64)).sqrt();
        hb = (h as f64 * beta / ff).ceil() * factor as f64;
        wb = (w as f64 * beta / ff).ceil() * factor as f64;
    }
    let hu = hb as usize;
    let wu = wb as usize;
    Ok((hu.max(factor), wu.max(factor)))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    reason = "图像几何像素与浮点坐标换算"
)]
fn axis_taps(pos: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let denom = size.saturating_sub(1).max(1) as f32;
    let src = pos as f32 * (side - 1) as f32 / denom;
    let fl = src.floor();
    let fl_i = fl as isize;
    let last = side.saturating_sub(1) as isize;
    let i0 = fl_i.clamp(0, last) as usize;
    let i1 = (fl_i + 1).clamp(0, last) as usize;
    let w0 = (1.0 - (src - fl).abs()).max(0.0);
    let w1 = (1.0 - (src - fl - 1.0).abs()).max(0.0);
    ([i0, i1], [w0, w1])
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    reason = "图像几何像素与浮点坐标换算"
)]
pub fn prepare_image(
    input: &ImageInput,
    vc: &VisionConfig,
    pp: &PreprocessParams,
) -> Result<PreparedImage, EngineError> {
    let factor = vc.patch_size * vc.spatial_merge_size;
    let (new_h, new_w) = smart_resize(
        usize::try_from(input.rgb.height()).map_err(|_| EngineError::new("高度转换失败"))?,
        usize::try_from(input.rgb.width()).map_err(|_| EngineError::new("宽度转换失败"))?,
        factor,
        pp.min_pixels,
        pp.max_pixels,
    )?;
    let resized = image::imageops::resize(
        &input.rgb,
        u32::try_from(new_w).map_err(|_| EngineError::new("缩放宽度溢出"))?,
        u32::try_from(new_h).map_err(|_| EngineError::new("缩放高度溢出"))?,
        image::imageops::FilterType::CatmullRom,
    );
    let grid_h = new_h / vc.patch_size;
    let grid_w = new_w / vc.patch_size;
    let grid_t = 1usize;
    let merge = vc.spatial_merge_size;
    if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
        return Err(EngineError::new("图像 patch 网格不能被 merge_size 整除"));
    }

    let plane = new_h * new_w;
    let mut norm = vec![0.0f32; 3 * plane];
    for y in 0..new_h {
        for x in 0..new_w {
            let px = resized
                .get_pixel(u32::try_from(x).unwrap_or(0), u32::try_from(y).unwrap_or(0))
                .0;
            for c in 0..3 {
                norm[c * plane + y * new_w + x] =
                    (f32::from(px[c]) / 255.0 - pp.mean[c]) / pp.std[c];
            }
        }
    }

    let ps = vc.patch_size;
    let t_size = vc.temporal_patch_size;
    let patch_dim = 3 * t_size * ps * ps;
    let p_cnt = grid_t * grid_h * grid_w;
    let side = (vc.num_position_embeddings as f64).sqrt() as usize;
    let mut patches_bf16 = Vec::with_capacity(p_cnt * patch_dim);
    let mut interp_idx = Vec::with_capacity(p_cnt * 4);
    let mut interp_w = Vec::with_capacity(p_cnt * 4);
    let mut pos_hw = Vec::with_capacity(p_cnt * 2);

    for br in 0..grid_h / merge {
        for bc in 0..grid_w / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    let rp = br * merge + ir;
                    let cp = bc * merge + ic;
                    pos_hw.push(i32::try_from(rp).map_err(|_| EngineError::new("行号溢出"))?);
                    pos_hw.push(i32::try_from(cp).map_err(|_| EngineError::new("列号溢出"))?);
                    let (hi, hw) = axis_taps(rp, grid_h, side);
                    let (wi, ww) = axis_taps(cp, grid_w, side);
                    for a in 0..2 {
                        for b in 0..2 {
                            interp_idx.push(
                                i32::try_from(hi[a] * side + wi[b])
                                    .map_err(|_| EngineError::new("插值索引溢出"))?,
                            );
                            interp_w.push(hw[a] * ww[b]);
                        }
                    }
                    for c in 0..3usize {
                        for _ in 0..t_size {
                            for ph in 0..ps {
                                for pw in 0..ps {
                                    let v =
                                        norm[c * plane + (rp * ps + ph) * new_w + (cp * ps + pw)];
                                    patches_bf16.push(bf16::from_f32(v).to_bits());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let llm_h = grid_h / merge;
    let llm_w = grid_w / merge;
    let mut rel_pos = Vec::with_capacity(grid_t * llm_h * llm_w);
    for t in 0..grid_t {
        for r in 0..llm_h {
            for c in 0..llm_w {
                rel_pos.push([
                    i32::try_from(t).map_err(|_| EngineError::new("t 位置溢出"))?,
                    i32::try_from(r).map_err(|_| EngineError::new("h 位置溢出"))?,
                    i32::try_from(c).map_err(|_| EngineError::new("w 位置溢出"))?,
                ]);
            }
        }
    }

    Ok(PreparedImage {
        patches_bf16,
        interp_idx,
        interp_w,
        pos_hw,
        max_rel_plus1: grid_t.max(llm_h).max(llm_w),
        rel_pos,
    })
}
