//! 多模态提示展开与视觉特征编码。

use super::{Engine, EngineError, MultimodalRequest, OwnedMmData};
use crate::chat::{encode_segments, render_segments};

impl Engine {
    pub(super) fn build_mm_data(
        &mut self,
        req: MultimodalRequest<'_>,
    ) -> Result<(Vec<u32>, Option<OwnedMmData>), EngineError> {
        if req.images.is_empty() {
            return Ok((self.encode_messages(req.messages, req.opts)?, None));
        }
        let segs = render_segments(&self.tok, req.messages, req.opts)?;
        let base_ids = encode_segments(&self.tok, &segs)?;
        self.build_mm_from_base(base_ids, req.images)
    }

    pub(super) fn build_mm_from_base(
        &mut self,
        base_ids: Vec<u32>,
        images: &[crate::vision::ImageInput],
    ) -> Result<(Vec<u32>, Option<OwnedMmData>), EngineError> {
        if images.is_empty() {
            if base_ids.contains(&self.image_token_id) {
                return Err(EngineError::new("提示含图像占位但未提供图像"));
            }
            return Ok((base_ids, None));
        }
        if !self.model.has_vision() {
            return Err(EngineError::new("当前模型未加载视觉权重，无法处理图像输入"));
        }
        let mut all_features: Vec<u16> = Vec::new();
        let mut rels: Vec<Vec<[i32; 3]>> = Vec::with_capacity(images.len());
        let mut max_rels: Vec<usize> = Vec::with_capacity(images.len());
        let mut counts: Vec<usize> = Vec::with_capacity(images.len());
        for im in images {
            let mut feat = Vec::new();
            let (rel, max_rel) = self
                .model
                .encode_input_image(&self.model_dir, im, &mut feat)?;
            if rel.is_empty() || feat.len() != rel.len() * 2048 {
                return Err(EngineError::new("视觉特征长度与位置数不一致"));
            }
            counts.push(rel.len());
            rels.push(rel);
            max_rels.push(max_rel);
            all_features.extend_from_slice(&feat);
        }

        let placeholders = base_ids
            .iter()
            .filter(|&&t| t == self.image_token_id)
            .count();
        if placeholders != images.len() {
            return Err(EngineError::new(format!(
                "图像占位数量 {placeholders} 与图像数量 {} 不一致",
                images.len()
            )));
        }
        let mut ids = Vec::with_capacity(base_ids.len() + counts.iter().sum::<usize>());
        let mut image_spans = Vec::with_capacity(images.len());
        let mut idx = 0usize;
        for id in base_ids {
            if id == self.image_token_id {
                let n = counts[idx];
                let start = ids.len();
                ids.resize(start + n, self.image_token_id);
                image_spans.push((start, n));
                idx += 1;
            } else {
                ids.push(id);
            }
        }
        if image_spans.len() != images.len() {
            return Err(EngineError::new("图像占位区间数与图像数量不一致"));
        }

        let mut pos3 = Vec::with_capacity(ids.len());
        let mut feat_row_at = Vec::with_capacity(ids.len());
        let mut feat_cursor = 0usize;
        let mut cur_pos: i32 = 0;
        let mut s = 0usize;
        let mut k = 0usize;
        while s < ids.len() {
            if k < image_spans.len() && image_spans[k].0 == s {
                let (start, n) = image_spans[k];
                if n != rels[k].len() || n == 0 {
                    return Err(EngineError::new("图像占位长度与特征行数不一致"));
                }
                let f0 =
                    i32::try_from(feat_cursor).map_err(|_| EngineError::new("特征行号超出 i32"))?;
                let f1 = f0
                    .checked_add(i32::try_from(n).map_err(|_| EngineError::new("特征行数溢出"))?)
                    .ok_or_else(|| EngineError::new("特征行号溢出"))?;
                for (frow, &r) in (f0..f1).zip(rels[k].iter()) {
                    pos3.push([cur_pos + r[0], cur_pos + r[1], cur_pos + r[2]]);
                    feat_row_at.push(frow);
                }
                feat_cursor += n;
                let mr = i32::try_from(max_rels[k])
                    .map_err(|_| EngineError::new("视觉最大位置转换失败"))?;
                cur_pos = cur_pos
                    .checked_add(mr)
                    .ok_or_else(|| EngineError::new("mRoPE 位置溢出"))?;
                s = start + n;
                k += 1;
            } else {
                pos3.push([cur_pos, cur_pos, cur_pos]);
                feat_row_at.push(-1);
                cur_pos = cur_pos
                    .checked_add(1)
                    .ok_or_else(|| EngineError::new("文本 mRoPE 位置溢出"))?;
                s += 1;
            }
        }
        if k != image_spans.len() {
            return Err(EngineError::new("存在未对齐到连续图像段的占位 token"));
        }
        let n_prompt =
            i32::try_from(ids.len()).map_err(|_| EngineError::new("提示 token 数超出 i32"))?;
        let rope_delta = cur_pos - n_prompt;
        use sha2::Digest;
        let mut row_digests = Vec::with_capacity(all_features.len() / 2048);
        for row in all_features.as_chunks::<2048>().0 {
            let bytes: &[u8] = bytemuck::cast_slice(row);
            row_digests.push(sha2::Sha256::digest(bytes).into());
        }
        Ok((
            ids,
            Some(OwnedMmData {
                features: all_features,
                feat_row_at,
                row_digests,
                pos3,
                rope_delta,
            }),
        ))
    }

    pub(super) fn encode_raw_base_ids(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        self.tok.encode_special_aware(text)
    }
}
