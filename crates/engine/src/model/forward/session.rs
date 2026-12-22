//! 多轮会话 GPU 状态快照。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

/// 会话状态快照。
pub struct SessionCheckpoint {
    backup_gdn: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    backup_ple: Option<wgpu::Buffer>,
    history: Vec<u32>,
}

impl SessionCheckpoint {
    /// 快照对应的 token 历史。
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }
}

impl std::fmt::Debug for SessionCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCheckpoint")
            .field("ids_len", &self.history.len())
            .finish_non_exhaustive()
    }
}

impl ForwardModel {
    /// 保存当前循环与 PLE 状态快照到显存备份缓冲。
    ///
    /// # Errors
    /// 缓冲分配或 GPU 拷贝失败时返回错误。
    pub fn save_checkpoint(&self) -> Result<SessionCheckpoint, EngineError> {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let mut backup_gdn = Vec::new();
        let mut batch = GpuBatch::new(&self.ctx);
        for s in self.gdn_states.iter().flatten() {
            let cb = self.ctx.buffer("ckpt-gdn-conv", s.conv.size(), usage);
            let sb = self.ctx.buffer("ckpt-gdn-ssm", s.ssm.size(), usage);
            batch.copy(&s.conv, 0, &cb, 0, s.conv.size());
            batch.copy(&s.ssm, 0, &sb, 0, s.ssm.size());
            backup_gdn.push((cb, sb));
        }
        let backup_ple = match &self.ple_state {
            Some(p) => {
                let b = self.ctx.buffer("ckpt-ple", p.size(), usage);
                batch.copy(p, 0, &b, 0, p.size());
                Some(b)
            }
            None => None,
        };
        batch.submit()?;
        Ok(SessionCheckpoint {
            backup_gdn,
            backup_ple,
            history: self.history.clone(),
        })
    }

    /// 恢复到指定前缀快照（键值缓存原位未覆盖）。
    ///
    /// # Errors
    /// GPU 拷贝失败时返回错误。
    pub fn restore_checkpoint(&mut self, ckpt: &SessionCheckpoint) -> Result<(), EngineError> {
        let mut batch = GpuBatch::new(&self.ctx);
        for (i, s) in self.gdn_states.iter().flatten().enumerate() {
            if let Some((cb, sb)) = ckpt.backup_gdn.get(i) {
                batch.copy(cb, 0, &s.conv, 0, s.conv.size());
                batch.copy(sb, 0, &s.ssm, 0, s.ssm.size());
            }
        }
        if let (Some(bk), Some(dst)) = (&ckpt.backup_ple, &self.ple_state) {
            batch.copy(bk, 0, dst, 0, dst.size());
        }
        batch.submit()?;
        self.history = ckpt.history.clone();
        Ok(())
    }
}
