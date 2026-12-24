//! 分页 KV 池与快照暂存区之间的块搬运内核封装。

use nihility_iq_kernels::qwen4::KernelTable;
use nihility_iq_ze::{KArg, ZeList};

use super::kv_pool::{KvTensorKind, PagedKvPool};
use super::types::*;
use crate::error::EngineError;

impl PagedKvPool {
    #[allow(clippy::too_many_arguments, reason = "分页块搬运内核参数")]
    fn xfer(
        &self,
        list: &ZeList,
        kt: &KernelTable,
        qi: usize,
        kind: KvTensorKind,
        start_unit: usize,
        count_units: usize,
        to_ext: bool,
        ptable_addr: usize,
    ) -> Result<(), EngineError> {
        if count_units == 0 {
            return Ok(());
        }
        let (pool_addr, head_dim, kv_heads, upage, shift, pool_units) = self.kind_params(qi, kind);
        let total_vecs = kv_heads
            .checked_mul(count_units)
            .and_then(|v| v.checked_mul(head_dim / 8))
            .ok_or_else(|| EngineError::new("分页搬运元素数溢出"))?;
        list.barrier()?;
        kt.launch(
            list,
            "niq_kv_page_xfer",
            to_u32(ceil_div(total_vecs, 64), "分页搬运 grid 溢出")?,
            &[
                KArg::Ptr(self.staging_host.addr()),
                KArg::Ptr(pool_addr),
                KArg::Ptr(ptable_addr),
                KArg::I32(to_i32(start_unit)?),
                KArg::I32(to_i32(count_units)?),
                KArg::I32(shift),
                KArg::I32(to_i32(upage)?),
                KArg::I32(to_i32(head_dim)?),
                KArg::I32(to_i32(kv_heads)?),
                KArg::I32(to_i32(pool_units)?),
                KArg::I32(if to_ext { 0 } else { 1 }),
            ],
        )?;
        list.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments, reason = "分页块读取内核参数")]
    pub fn gather_to_vec(
        &self,
        list: &ZeList,
        kt: &KernelTable,
        qi: usize,
        kind: KvTensorKind,
        start_unit: usize,
        count_units: usize,
        ptable_addr: usize,
    ) -> Result<Vec<u8>, EngineError> {
        self.xfer(
            list,
            kt,
            qi,
            kind,
            start_unit,
            count_units,
            true,
            ptable_addr,
        )?;
        list.exec_sync()?;
        let (_, head_dim, kv_heads, _, _, _) = self.kind_params(qi, kind);
        let nbytes = count_units * kv_heads * head_dim * 2;
        let s = self.staging_host.slice::<u8>()?;
        let view = s
            .get(..nbytes)
            .ok_or_else(|| EngineError::new("暂存区字节长度不足"))?;
        Ok(view.to_vec())
    }

    #[allow(clippy::too_many_arguments, reason = "分页块恢复内核参数")]
    pub fn scatter_from_vec(
        &self,
        list: &ZeList,
        kt: &KernelTable,
        qi: usize,
        kind: KvTensorKind,
        start_unit: usize,
        count_units: usize,
        ptable_addr: usize,
        data: &[u8],
    ) -> Result<(), EngineError> {
        let (_, head_dim, kv_heads, _, _, _) = self.kind_params(qi, kind);
        let nbytes = count_units * kv_heads * head_dim * 2;
        if data.len() != nbytes || nbytes > self.staging_host.size() {
            return Err(EngineError::new("恢复快照块字节长度不符"));
        }
        self.staging_host.write_bytes(data)?;
        self.xfer(
            list,
            kt,
            qi,
            kind,
            start_unit,
            count_units,
            false,
            ptable_addr,
        )?;
        list.exec_sync()?;
        Ok(())
    }
}
