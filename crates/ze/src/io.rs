//! 跨平台文件定位读取。

#![allow(unsafe_code, reason = "系统 posix_fadvise 调用")]

use crate::error::ZeError;
use std::fs::File;

/// 从指定字节偏移精确读取填满缓冲区。
///
/// # Errors
/// 读取失败或提前遇到 EOF 时返回错误。
pub fn read_at_exact(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), ZeError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, offset)?;
            if n == 0 {
                return Err(ZeError::new("文件定位读取遇到 EOF"));
            }
            let tmp = buf;
            buf = tmp
                .get_mut(n..)
                .ok_or_else(|| ZeError::new("读取切片越界"))?;
            offset = offset
                .checked_add(u64::try_from(n).map_err(|_| ZeError::new("读长转换溢出"))?)
                .ok_or_else(|| ZeError::new("文件偏移溢出"))?;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(ZeError::new("文件定位读取遇到 EOF"));
            }
            let tmp = buf;
            buf = tmp
                .get_mut(n..)
                .ok_or_else(|| ZeError::new("读取切片越界"))?;
            offset = offset
                .checked_add(u64::try_from(n).map_err(|_| ZeError::new("读长转换溢出"))?)
                .ok_or_else(|| ZeError::new("文件偏移溢出"))?;
        }
        Ok(())
    }
}

/// 提示系统后续对该文件做随机访问（关闭预读放大）。
///
/// # Errors
/// 系统随机访问提示失败时返回错误。
pub fn advise_random_access(file: &File) -> Result<(), ZeError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_RANDOM: i32 = 1;
        let rc = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM) };
        if rc != 0 {
            return Err(ZeError::new(format!("posix_fadvise 失败: {rc}")));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        Ok(())
    }
}
