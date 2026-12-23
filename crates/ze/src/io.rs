//! 跨平台文件定位读取。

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
