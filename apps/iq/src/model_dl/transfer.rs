//! 单文件下载与校验。

use crate::error::AppError;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;
use ureq::{Agent, Error};

const MAX_ATTEMPTS: u32 = 8;
const IO_BUF_SIZE: usize = 1024 * 1024;

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

fn sha256_hex(path: &Path) -> Result<String, AppError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(IO_BUF_SIZE, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUF_SIZE];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        write!(hex, "{b:02x}").map_err(|_| AppError::new("哈希格式化失败"))?;
    }
    Ok(hex)
}

fn open_part(part: &Path, append: bool) -> Result<File, AppError> {
    if append {
        OpenOptions::new()
            .append(true)
            .open(part)
            .map_err(|e| AppError::new(format!("打开续传文件失败 {}: {e}", part.display())))
    } else {
        File::create(part)
            .map_err(|e| AppError::new(format!("创建临时文件失败 {}: {e}", part.display())))
    }
}

fn fetch_to_part(agent: &Agent, url: &str, part: &Path, size: u64) -> Result<(), AppError> {
    let mut offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if offset > size {
        fs::remove_file(part)?;
        offset = 0;
    }
    let mut req = agent.get(url);
    if offset > 0 {
        req = req.header("Range", format!("bytes={offset}-"));
    }
    let mut resp = match req.call() {
        Ok(r) => r,
        Err(Error::StatusCode(416)) => {
            if fs::metadata(part).map(|m| m.len()).unwrap_or(0) == size {
                return Ok(());
            }
            drop(fs::remove_file(part));
            return Err(AppError::new("服务器拒绝续传区间，已重置进度"));
        }
        Err(e) => {
            return Err(AppError::new(format!("下载请求失败: {e}")));
        }
    };
    let status = resp.status().as_u16();
    if status == 416 {
        if offset == size {
            return Ok(());
        }
        drop(fs::remove_file(part));
        return Err(AppError::new("服务器拒绝续传区间，已重置进度"));
    }
    let append = status == 206 && offset > 0;
    let mut file = open_part(part, append)?;
    {
        let mut reader = BufReader::with_capacity(IO_BUF_SIZE, resp.body_mut().as_reader());
        io::copy(&mut reader, &mut file)
            .map_err(|e| AppError::new(format!("传输中断（保留断点可续传）: {e}")))?;
        file.flush()
            .map_err(|e| AppError::new(format!("写入文件失败: {e}")))?;
    }
    drop(file);
    let actual = fs::metadata(part)?.len();
    if actual != size {
        return Err(AppError::new(format!(
            "下载大小不完整: {actual} / {size} 字节"
        )));
    }
    Ok(())
}

fn finalize_part(part: &Path, dest: &Path) -> Result<(), AppError> {
    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(part, dest).map_err(|e| {
        AppError::new(format!(
            "重命名临时文件失败 {} -> {}: {e}",
            part.display(),
            dest.display()
        ))
    })
}

/// 确保文件就绪。
///
/// # Errors
/// 失败时返回错误。
pub fn ensure_file(
    agent: &Agent,
    url: &str,
    dest: &Path,
    size: u64,
    sha256: Option<&str>,
) -> Result<bool, AppError> {
    let expect_sha = sha256.map(str::trim).filter(|s| s.len() == 64);
    if dest.is_file() && fs::metadata(dest)?.len() == size {
        match expect_sha {
            Some(expect) if !sha256_hex(dest)?.eq_ignore_ascii_case(expect) => {}
            _ => return Ok(false),
        }
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let part = part_path(dest);
    let mut last_err = String::from("未知错误");
    for attempt in 1..=MAX_ATTEMPTS {
        match fetch_to_part(agent, url, &part, size) {
            Ok(()) => {
                let verified = match expect_sha {
                    Some(expect) => sha256_hex(&part)?.eq_ignore_ascii_case(expect),
                    None => true,
                };
                if verified {
                    finalize_part(&part, dest)?;
                    return Ok(true);
                }
                drop(fs::remove_file(&part));
                last_err = "SHA-256 校验不一致".to_owned();
            }
            Err(e) => {
                last_err = e.message;
            }
        }
        if attempt < MAX_ATTEMPTS {
            thread::sleep(Duration::from_secs(1u64 << attempt.min(4)));
        }
    }
    Err(AppError::new(format!(
        "下载失败（{size} 字节）: {last_err}"
    )))
}
