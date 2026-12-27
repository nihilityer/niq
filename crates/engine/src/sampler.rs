//! 温度、Top-K、Top-P 采样器。

/// 采样参数。
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    /// 温度，零表示贪心
    pub temperature: f32,
    /// Top-K 截断
    pub top_k: usize,
    /// Top-P 核采样阈值
    pub top_p: f32,
    /// 最小相对概率阈值
    pub min_p: f32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        }
    }
}

/// 采样器状态。
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    /// 参数
    pub params: SampleParams,
    rng_state: u64,
}

impl Sampler {
    /// 新建采样器。
    #[must_use]
    pub const fn new(params: SampleParams, seed: u64) -> Self {
        Self {
            params,
            rng_state: seed ^ 0x9E3779B97F4A7C15,
        }
    }

    const fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let raw = u32::try_from(self.next_u64() >> 40).unwrap_or(0);
        (raw as f32) / 16777216.0
    }

    /// 从 logits 采样下一个 token 编号。
    #[must_use]
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let clean: Vec<f32>;
        let logits = if logits.iter().all(|v| v.is_finite()) {
            logits
        } else {
            clean = logits
                .iter()
                .map(|&v| if v.is_finite() { v } else { f32::NEG_INFINITY })
                .collect();
            clean.as_slice()
        };
        if !self.params.temperature.is_finite() || self.params.temperature <= 1e-6 {
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = i;
                }
            }
            return u32::try_from(best).unwrap_or(0);
        }

        let top_n = if self.params.top_k == 0 {
            2048.min(logits.len())
        } else {
            self.params.top_k.min(logits.len())
        };
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.select_nth_unstable_by(top_n.saturating_sub(1), |&a, &b| {
            logits[b].total_cmp(&logits[a])
        });
        let mut cand: Vec<(usize, f32)> = idx[..top_n]
            .iter()
            .map(|&i| (i, logits[i] / self.params.temperature))
            .collect();
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mx = cand.first().map_or(0.0, |c| c.1);
        let mut probs: Vec<(usize, f32)> = cand.iter().map(|&(i, l)| (i, (l - mx).exp())).collect();
        let total: f32 = probs.iter().map(|p| p.1).sum();
        if !total.is_finite() || total <= 0.0 {
            return u32::try_from(cand.first().map_or(0, |c| c.0)).unwrap_or(0);
        }
        for p in &mut probs {
            p.1 /= total;
        }
        let max_p = probs.first().map_or(0.0, |p| p.1);
        if self.params.min_p > 0.0 {
            let thresh = max_p * self.params.min_p;
            probs.retain(|p| p.1 >= thresh);
        }
        if self.params.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = 0usize;
            for p in &probs {
                cum += p.1;
                keep += 1;
                if cum >= self.params.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }
        let renorm: f32 = probs.iter().map(|p| p.1).sum();
        if !renorm.is_finite() || renorm <= 0.0 {
            let id = cand.first().map_or(0, |c| c.0);
            return u32::try_from(id).unwrap_or(0);
        }
        let u = self.next_f32() * renorm;
        let mut acc = 0.0;
        for &(id, p) in &probs {
            acc += p;
            if u <= acc {
                return u32::try_from(id).unwrap_or(0);
            }
        }
        probs
            .last()
            .and_then(|p| u32::try_from(p.0).ok())
            .unwrap_or(0)
    }

    /// 在约束允许的 token 集合内采样。
    pub fn sample_allowed(&mut self, logits: &[f32], allowed: &[u32]) -> u32 {
        let mut cand: Vec<(usize, f32)> = allowed
            .iter()
            .filter_map(|&t| usize::try_from(t).ok())
            .filter(|&i| i < logits.len())
            .map(|i| {
                let l = logits[i];
                (i, if l.is_finite() { l } else { f32::NEG_INFINITY })
            })
            .collect();
        if cand.is_empty() {
            return 0;
        }
        if !self.params.temperature.is_finite() || self.params.temperature <= 1e-6 {
            let mut best = 0usize;
            for k in 1..cand.len() {
                if cand[k].1 > cand[best].1 {
                    best = k;
                }
            }
            let id = u32::try_from(cand[best].0).unwrap_or(0);
            return id;
        }
        for c in &mut cand {
            c.1 /= self.params.temperature;
        }
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let top_n = if self.params.top_k == 0 {
            2048.min(cand.len())
        } else {
            self.params.top_k.min(cand.len())
        };
        cand.truncate(top_n);
        let mx = cand.first().map_or(0.0, |c| c.1);
        let mut probs: Vec<(usize, f32)> = cand.iter().map(|&(i, l)| (i, (l - mx).exp())).collect();
        let total: f32 = probs.iter().map(|p| p.1).sum();
        if !total.is_finite() || total <= 0.0 {
            return u32::try_from(cand.first().map_or(0, |c| c.0)).unwrap_or(0);
        }
        for p in &mut probs {
            p.1 /= total;
        }
        let max_p = probs.first().map_or(0.0, |p| p.1);
        if self.params.min_p > 0.0 {
            let thresh = max_p * self.params.min_p;
            probs.retain(|p| p.1 >= thresh);
        }
        if self.params.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = 0usize;
            for p in &probs {
                cum += p.1;
                keep += 1;
                if cum >= self.params.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }
        let renorm: f32 = probs.iter().map(|p| p.1).sum();
        if !renorm.is_finite() || renorm <= 0.0 {
            return cand.first().map_or(0, |c| u32::try_from(c.0).unwrap_or(0));
        }
        let u = self.next_f32() * renorm;
        let mut acc = 0.0;
        for &(id, p) in &probs {
            acc += p;
            if u <= acc {
                return u32::try_from(id).unwrap_or(0);
            }
        }
        probs
            .last()
            .and_then(|p| u32::try_from(p.0).ok())
            .unwrap_or(0)
    }
}
