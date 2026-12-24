//! 请求体解析。

use super::systemone::SystemOneRequest;
use std::collections::HashMap;
use std::io::{Cursor, Read};

const MAX_DECOMPRESSED: u64 = 64 * 1024 * 1024;

/// 解析请求体。
///
/// # Errors
/// 格式错误时报错。
pub fn parse_request_body(
    content_type: Option<&str>,
    content_encoding: Option<&str>,
    body: &[u8],
) -> Result<(SystemOneRequest, HashMap<String, Vec<u8>>), String> {
    if let Some(ct) = content_type
        && ct.to_ascii_lowercase().starts_with("multipart/form-data")
    {
        let boundary = boundary_from_ct(ct).ok_or_else(|| "multipart 缺少 boundary".to_owned())?;
        let parts = parse_multipart(body, boundary.as_bytes())?;
        let req_json = parts
            .get("request")
            .ok_or_else(|| "multipart 缺少 request 部件".to_owned())?;
        let req: SystemOneRequest = serde_json::from_slice(req_json)
            .map_err(|e| format!("multipart request JSON 解析失败: {e}"))?;
        let mut files = HashMap::new();
        for (name, data) in parts {
            if name != "request" {
                files.insert(name, data);
            }
        }
        return Ok((req, files));
    }

    let json_bytes = if content_encoding.is_some_and(|ce| ce.to_ascii_lowercase().contains("zstd"))
    {
        let cur = Cursor::new(body);
        let decoder = ruzstd::decoding::StreamingDecoder::new(cur)
            .map_err(|e| format!("zstd 解码器创建失败: {e}"))?;
        let mut out = Vec::new();
        let mut limited = decoder.take(MAX_DECOMPRESSED + 1);
        std::io::copy(&mut limited, &mut out).map_err(|e| format!("zstd 解压失败: {e}"))?;
        if u64::try_from(out.len()).unwrap_or(u64::MAX) > MAX_DECOMPRESSED {
            return Err("zstd 解压后体积超限".to_owned());
        }
        out
    } else {
        body.to_vec()
    };

    let req: SystemOneRequest =
        serde_json::from_slice(&json_bytes).map_err(|e| format!("JSON 解析失败: {e}"))?;
    Ok((req, HashMap::new()))
}

fn boundary_from_ct(ct: &str) -> Option<String> {
    for param in ct.split(';').skip(1) {
        let p = param.trim();
        if let Some(val) = p.strip_prefix("boundary=") {
            let v = val.trim().trim_matches('"');
            if !v.is_empty() && v.len() <= 70 {
                return Some(v.to_owned());
            }
        }
    }
    None
}

fn find_subslice(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from >= hay.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

fn field_name_from_dispo(dispo: &str) -> Option<String> {
    for seg in dispo.split(';').skip(1) {
        let t = seg.trim();
        if let Some(v) = t.strip_prefix("name=") {
            return Some(v.trim_matches('"').to_owned());
        }
    }
    None
}

fn parse_multipart(body: &[u8], boundary: &[u8]) -> Result<HashMap<String, Vec<u8>>, String> {
    let mut delim = b"--".to_vec();
    delim.extend_from_slice(boundary);
    let mut out = HashMap::new();

    let first =
        find_subslice(body, &delim, 0).ok_or_else(|| "未找到 multipart 起始边界".to_owned())?;
    let mut pos = first + delim.len();
    loop {
        if body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if body.get(pos..pos + 1) == Some(b"\n") {
            pos += 1;
        }
        let next =
            find_subslice(body, &delim, pos).ok_or_else(|| "multipart 结束边界缺失".to_owned())?;
        let mut seg_end = next;
        if seg_end >= 2 && &body[seg_end - 2..seg_end] == b"\r\n" {
            seg_end -= 2;
        } else if seg_end >= 1 && body[seg_end - 1] == b'\n' {
            seg_end -= 1;
        }
        let seg = &body[pos..seg_end];
        let (hdr, data) = split_headers(seg)?;
        let name = header_value(hdr, "content-disposition")
            .and_then(field_name_from_dispo)
            .ok_or_else(|| "multipart 部件缺少 name".to_owned())?;
        out.insert(name, data.to_vec());
        pos = next + delim.len();
    }
    Ok(out)
}

fn split_headers(seg: &[u8]) -> Result<(&str, &[u8]), String> {
    let idx =
        find_subslice(seg, b"\r\n\r\n", 0).ok_or_else(|| "multipart 头部不完整".to_owned())?;
    let hstr = std::str::from_utf8(&seg[..idx]).map_err(|_| "multipart 头部非 UTF-8".to_owned())?;
    Ok((hstr, &seg[idx + 4..]))
}

fn header_value<'a>(hdr: &'a str, key: &str) -> Option<&'a str> {
    let want = key.to_ascii_lowercase();
    for line in hdr.lines() {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case(&want)
        {
            return Some(v.trim());
        }
    }
    None
}
