//! 设备/主机缓冲与模块/内核 RAII 类型。

#![allow(unsafe_code, reason = "Level Zero 资源释放与切片封装")]

use super::error::ZeError;
use super::ffi::{
    Handle, KernelDesc, ModuleDesc, ZE_MODULE_FORMAT_NATIVE, ZE_STYPE_KERNEL_DESC,
    ZE_STYPE_MODULE_DESC, check,
};
use super::runtime::{ZeContext, ZeInner};
use std::rc::Rc;

/// 设备显存缓冲。
#[derive(Debug)]
pub struct DevBuf {
    inner: Rc<ZeInner>,
    handle: Handle,
    size: usize,
}

impl DevBuf {
    pub(crate) fn new(inner: &Rc<ZeInner>, handle: Handle, size: usize) -> Self {
        Self {
            inner: Rc::clone(inner),
            handle,
            size,
        }
    }

    /// 设备地址值。
    #[must_use]
    pub fn addr(&self) -> usize {
        self.handle.addr()
    }

    /// 带字节偏移的设备地址。
    #[must_use]
    pub fn offset_addr(&self, off: usize) -> usize {
        self.handle.addr() + off
    }

    /// 缓冲字节数。
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            self.inner
                .dev_bytes
                .set(self.inner.dev_bytes.get().saturating_sub(self.size));
            unsafe {
                let _ = (self.inner.api.mem_free)(self.inner.ctx, self.handle);
            }
        }
    }
}

/// 固定主机内存缓冲（`USM` 主机分配，CPU 与 GPU 均可寻址）。
#[derive(Debug)]
pub struct HostBuf {
    inner: Rc<ZeInner>,
    handle: Handle,
    size: usize,
}

impl HostBuf {
    pub(crate) fn new(inner: &Rc<ZeInner>, handle: Handle, size: usize) -> Self {
        Self {
            inner: Rc::clone(inner),
            handle,
            size,
        }
    }

    /// 主机地址值。
    #[must_use]
    pub fn addr(&self) -> usize {
        self.handle.addr()
    }

    /// 带字节偏移的主机地址。
    #[must_use]
    pub fn offset_addr(&self, off: usize) -> usize {
        self.handle.addr() + off
    }

    /// 缓冲字节数。
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// 写入原始字节。
    ///
    /// # Errors
    /// 数据超出缓冲大小时返回错误。
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<(), ZeError> {
        if bytes.len() > self.size {
            return Err(ZeError::new("写入超出固定内存大小"));
        }
        let dst = std::ptr::with_exposed_provenance_mut::<u8>(self.handle.addr());
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        Ok(())
    }

    /// 在指定字节偏移写入原始字节。
    ///
    /// # Errors
    /// 偏移与长度之和超出缓冲大小时返回错误。
    pub fn write_at_bytes(&self, offset: usize, bytes: &[u8]) -> Result<(), ZeError> {
        if offset
            .checked_add(bytes.len())
            .map(|e| e > self.size)
            .unwrap_or(true)
        {
            return Err(ZeError::new("固定内存偏移写入越界"));
        }
        let dst = std::ptr::with_exposed_provenance_mut::<u8>(self.handle.addr() + offset);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        Ok(())
    }

    /// 只读切片视图（调用方需保证访问期间 GPU 不同时写入）。
    ///
    /// # Errors
    /// 元素字节数不能整除缓冲大小时返回错误。
    pub fn slice<T: Copy>(&self) -> Result<&[T], ZeError> {
        let es = std::mem::size_of::<T>();
        if es == 0 || !self.size.is_multiple_of(es) {
            return Err(ZeError::new("固定内存长度不能整除元素大小"));
        }
        let len = self.size / es;
        let p = std::ptr::with_exposed_provenance::<T>(self.handle.addr());
        unsafe { Ok(std::slice::from_raw_parts(p, len)) }
    }

    /// 可变切片视图（调用方需保证访问期间 GPU 不同时写入）。
    ///
    /// # Errors
    /// 元素字节数不能整除缓冲大小时返回错误。
    pub fn slice_mut<T: Copy>(&mut self) -> Result<&mut [T], ZeError> {
        let es = std::mem::size_of::<T>();
        if es == 0 || !self.size.is_multiple_of(es) {
            return Err(ZeError::new("固定内存长度不能整除元素大小"));
        }
        let len = self.size / es;
        let p = std::ptr::with_exposed_provenance_mut::<T>(self.handle.addr());
        unsafe { Ok(std::slice::from_raw_parts_mut(p, len)) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            unsafe {
                let _ = (self.inner.api.mem_free)(self.inner.ctx, self.handle);
            }
        }
    }
}

/// `Level Zero` 原生模块。
#[derive(Debug)]
pub struct ZeModule {
    inner: Rc<ZeInner>,
    handle: Handle,
}

impl ZeModule {
    /// 从原生二进制字节加载模块。
    ///
    /// # Errors
    /// 模块创建失败时返回错误。
    pub fn load(ctx: &ZeContext, bytes: &[u8]) -> Result<Self, ZeError> {
        let inner = ctx.inner_rc();
        let md = ModuleDesc {
            stype: ZE_STYPE_MODULE_DESC,
            pnext: std::ptr::null(),
            format: ZE_MODULE_FORMAT_NATIVE,
            input_size: bytes.len(),
            input: bytes.as_ptr().cast(),
            build_flags: std::ptr::null(),
            constants: std::ptr::null(),
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (inner.api.module_create)(
                    inner.ctx,
                    inner.dev,
                    &md,
                    &mut handle,
                    std::ptr::null_mut(),
                ),
                "zeModuleCreate NATIVE",
            )?;
        }
        Ok(Self {
            inner: Rc::clone(&inner),
            handle,
        })
    }
}

impl Drop for ZeModule {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            unsafe {
                let _ = (self.inner.api.module_destroy)(self.handle);
            }
        }
    }
}

/// `Level Zero` 内核句柄。
#[derive(Debug)]
pub struct ZeKernel {
    inner: Rc<ZeInner>,
    handle: Handle,
}

impl ZeKernel {
    /// 按符号名创建内核。
    ///
    /// # Errors
    /// 名称含 NUL 或内核创建失败时返回错误。
    pub fn create(module: &ZeModule, name: &str) -> Result<Self, ZeError> {
        let cname = super::ffi::cstring(name)?;
        let kd = KernelDesc {
            stype: ZE_STYPE_KERNEL_DESC,
            pnext: std::ptr::null(),
            flags: 0,
            name: cname.as_ptr(),
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (module.inner.api.kernel_create)(module.handle, &kd, &mut handle),
                "zeKernelCreate",
            )?;
        }
        Ok(Self {
            inner: Rc::clone(&module.inner),
            handle,
        })
    }

    pub(crate) const fn raw(&self) -> Handle {
        self.handle
    }
}

impl Drop for ZeKernel {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            unsafe {
                let _ = (self.inner.api.kernel_destroy)(self.handle);
            }
        }
    }
}
