#!/usr/bin/env python3
"""下载并组装 nihility-iq 所需的 Qwen4-35B-A3B 权重目录。

输出目录内容（供 engine 加载）：
  - dense_bf16.bin + weights_index.json bf16 段（官方 BF16 非专家主干与 lm_head）
  - experts_nf4.bin + weights_index.json nf4 段（BNB nested NF4 路由专家）
  - ple_nf4/shard_*.{weight,absmax,quant_map}（NF4 PLE 嵌入分片）
首次加载模型时 Rust 端会自动把 experts_nf4.bin 转成 experts_compact.bin。
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import struct
import threading
import time
import urllib.request

NF4_REPO = "Blackwood416/Qwen4-35B-A3B-BNB-NF4"
BF16_REPO = "Qwen/Qwen4-35B-A3B"
CHUNK_BYTES = 32 * 1024 * 1024


def make_opener(proxy):
    if proxy:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    return urllib.request.build_opener()


def http_get(opener, url, byte_range=None, timeout=180, retries=5):
    headers = {"Connection": "close", "User-Agent": "nihility-iq-weights"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + attempt * 2.0)
    raise RuntimeError(f"请求失败 {url} ({byte_range}): {last}")


def list_shards(source, repo, opener):
    if source == "modelscope":
        url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
        listing = json.loads(http_get(opener, url, timeout=60).decode("utf-8"))
        files = listing["Data"]["Files"]
        return sorted(
            f["Path"] for f in files
            if f["Path"].endswith(".safetensors") and f["Path"].startswith("model-")
        )
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    listing = json.loads(http_get(opener, url, timeout=60).decode("utf-8"))
    return sorted(
        f["path"] for f in listing
        if f.get("type") == "file"
        and f["path"].endswith(".safetensors")
        and f["path"].startswith("model-")
    )


def shard_url(source, repo, shard):
    if source == "modelscope":
        return f"https://www.modelscope.cn/models/{repo}/resolve/master/{shard}"
    return f"https://huggingface.co/{repo}/resolve/main/{shard}"


def fetch_shard_headers(source, repo, opener, workers=12):
    shards = list_shards(source, repo, opener)
    print(f"[{repo}] {len(shards)} 个 safetensors 分片", flush=True)
    meta = {}
    lock = threading.Lock()

    def one(shard):
        base = shard_url(source, repo, shard)
        head = http_get(opener, base, (0, 7), timeout=60)
        hlen = struct.unpack("<Q", head)[0]
        body = http_get(opener, base, (8, 8 + hlen - 1), timeout=120)
        tensors = json.loads(body[:hlen].decode("utf-8"))
        tensors.pop("__metadata__", None)
        with lock:
            meta[shard] = {
                "header_len": hlen,
                "data_base": 8 + hlen,
                "tensors": tensors,
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, shards))
    return meta


def build_packed_and_index(meta, group):
    selected = {}
    for shard in sorted(meta["shards"]):
        sinfo = meta["shards"][shard]
        base_abs = sinfo.get("data_base") or (8 + sinfo["header_len"])
        for name, v in sinfo["tensors"].items():
            if group == "bf16":
                keep = (
                    name == "lm_head.weight"
                    or (
                        name.startswith("model.language_model.")
                        and ".mlp.experts." not in name
                        and "ngram_embedding" not in name
                    )
                )
            else:
                keep = name.startswith("model.language_model.layers.") and ".mlp.experts." in name
            if keep:
                st, en = v["data_offsets"]
                selected[name] = (shard, base_abs + st, en - st, v["dtype"], v["shape"])
    packed = {}
    index = {}
    offset = 0
    for name in sorted(selected):
        shard, abs_start, size, dtype, shape = selected[name]
        packed[name] = (shard, abs_start, size)
        index[name] = {"offset": offset, "size": size, "dtype": dtype, "shape": shape}
        offset += size
    return packed, index, offset


def download_packed(group, packed, index, total_bytes, out_path, source, repo, opener, workers, cache_dir):
    part_path = out_path.with_name(out_path.name + ".part")
    prog_path = cache_dir / f"progress_{group}.json"
    done = set(json.loads(prog_path.read_text())) if prog_path.exists() else set()

    tasks = []
    for name, (shard, abs_start, size) in packed.items():
        base_off = index[name]["offset"]
        n_chunks = max(1, (size + CHUNK_BYTES - 1) // CHUNK_BYTES)
        for ci in range(n_chunks):
            rel = ci * CHUNK_BYTES
            n = min(CHUNK_BYTES, size - rel)
            tasks.append((f"{name}#{ci}", shard, abs_start + rel, n, base_off + rel))

    todo = [t for t in tasks if t[0] not in done]
    fd = os.open(str(part_path), os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, total_bytes)
    lock = threading.Lock()
    done_bytes = sum(t[3] for t in tasks if t[0] in done)
    t0 = time.time()

    def worker(task):
        nonlocal done_bytes
        tid, shard, a0, n, out_off = task
        url = shard_url(source, repo, shard)
        for attempt in range(5):
            try:
                data = http_get(opener, url, (a0, a0 + n - 1), timeout=180, retries=1)
                if len(data) != n:
                    raise RuntimeError(f"短读 {tid}: {len(data)} != {n}")
                with lock:
                    os.pwrite(fd, data, out_off)
                    done.add(tid)
                    done_bytes += n
                    if len(done) % 32 == 0 or len(done) == len(tasks):
                        tmp_p = prog_path.with_suffix(".json.tmp")
                        tmp_p.write_text(json.dumps(sorted(done)))
                        os.replace(tmp_p, prog_path)
                        gb = done_bytes / 1e9
                        el = max(time.time() - t0, 0.01)
                        print(
                            f"{group}: {len(done)}/{len(tasks)} 块 ({gb:.2f} GB, {gb * 1000 / el:.1f} MB/s)",
                            flush=True,
                        )
                return
            except Exception:  # noqa: BLE001
                time.sleep(2.0 + attempt * 3.0)
        raise RuntimeError(f"分块下载失败: {tid}")

    print(f"{group}: 共 {len(tasks)} 块，待下载 {len(todo)} 块", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(worker, todo))
    os.fsync(fd)
    os.close(fd)
    if part_path.stat().st_size != total_bytes:
        raise RuntimeError(f"{group} 文件大小不符")
    os.replace(part_path, out_path)


def download_ple(meta, out_dir, source, opener, workers):
    pdir = out_dir / "ple_nf4"
    pdir.mkdir(parents=True, exist_ok=True)
    items = []
    for shard in sorted(meta["shards"]):
        sinfo = meta["shards"][shard]
        base_abs = sinfo.get("data_base") or (8 + sinfo["header_len"])
        for i in range(128):
            base = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}"
            for suffix, key in (
                (".weight", base + ".weight"),
                (".absmax", base + ".weight.absmax"),
                (".quant_map", base + ".weight.quant_map"),
            ):
                if key in sinfo["tensors"]:
                    st, en = sinfo["tensors"][key]["data_offsets"]
                    items.append((f"shard_{i}{suffix}", shard, base_abs + st, en - st, key))

    def one(it):
        fname, shard, a0, n, _key = it
        part_p = pdir / (fname + ".part")
        data = http_get(opener, shard_url(source, NF4_REPO, shard), (a0, a0 + n - 1), timeout=180)
        if len(data) != n:
            raise RuntimeError(f"PLE 短读 {fname}: {len(data)} != {n}")
        part_p.write_bytes(data)
        os.replace(part_p, pdir / fname)

    todo = [
        it for it in items
        if not ((pdir / it[0]).exists() and (pdir / it[0]).stat().st_size == it[3])
    ]
    print(f"PLE: 共 {len(items)} 文件，待下载 {len(todo)} 个", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    manifest = {it[0]: {"size": it[3], "key": it[4]} for it in items}
    (pdir / "manifest.json").write_text(json.dumps(manifest))


def main():
    ap = argparse.ArgumentParser(description="下载 Qwen4-35B-A3B L0 原生推理权重目录")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="输出目录（如 <模型目录>/qwen4_l0_weights）")
    ap.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    ap.add_argument("--proxy", default=None, help="HTTP/HTTPS 代理（默认直连 ModelScope；HF 默认读环境代理）")
    ap.add_argument("--workers", type=int, default=16, help="并发下载线程数")
    ap.add_argument("--skip-ple", action="store_true", help="跳过 PLE NF4 分片下载")
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    cache_dir = out / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    proxy = args.proxy
    if proxy is None and args.source == "huggingface":
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    opener = make_opener(proxy)

    hdr_path = cache_dir / "shard_headers.json"
    headers = None
    if hdr_path.exists():
        cached = json.loads(hdr_path.read_text())
        if cached.get("source") == args.source:
            headers = cached["groups"]
    if headers is None:
        headers = {
            "nf4": {"shards": fetch_shard_headers(args.source, NF4_REPO, opener)},
            "bf16": {"shards": fetch_shard_headers(args.source, BF16_REPO, opener)},
        }
        hdr_path.write_text(json.dumps({"source": args.source, "groups": headers}))

    packed_bf, idx_bf, total_bf = build_packed_and_index(headers["bf16"], "bf16")
    packed_nf, idx_nf, total_nf = build_packed_and_index(headers["nf4"], "nf4")

    download_packed("bf16", packed_bf, idx_bf, total_bf, out / "dense_bf16.bin", args.source, BF16_REPO, opener, args.workers, cache_dir)
    download_packed("nf4", packed_nf, idx_nf, total_nf, out / "experts_nf4.bin", args.source, NF4_REPO, opener, args.workers, cache_dir)

    full_index = {
        "bf16": idx_bf,
        "nf4": idx_nf,
        "bf16_total_bytes": total_bf,
        "nf4_total_bytes": total_nf,
    }
    tmp_idx = out / "weights_index.json.tmp"
    tmp_idx.write_text(json.dumps(full_index))
    os.replace(tmp_idx, out / "weights_index.json")

    if not args.skip_ple:
        download_ple(headers["nf4"], out, args.source, opener, args.workers)

    print(f"权重准备完成: {out}", flush=True)
    print("首次加载模型时将自动生成 experts_compact.bin。", flush=True)


if __name__ == "__main__":
    main()
