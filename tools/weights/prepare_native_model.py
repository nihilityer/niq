#!/usr/bin/env python3
"""从官方 HF BF16 权重制作 nihility-iq 原生模型目录（专家 INT6 group-64，PLE 行级 INT8，标准 safetensors）。

布局：
  - config.json / generation_config.json
  - tokenizer.json / tokenizer_config.json / vocab.json / merges.txt / chat_template.jinja
  - model.safetensors.index.json 与 model-XXXXX-of-XXXXX.safetensors（标准 safetensors 格式）
  - 非专家张量保持原 BF16/I64 标准张量名与形状
  - 每层专家打包为标准 U8 张量 `<prefix>int6_slab`（shape [256, 2457600]，每专家一个 slab）
    slab 内布局：gate_up 6-bit packed 3字节/4权重、gate_up BF16 scales、down 6-bit packed、down BF16 scales
  - PLE 每分片打包为标准 U8 张量 `<ple_prefix>ngram_embedding.shard_{i}.int8`（shape [rows, 130]），
    每行 128 个 int8 权重 + 2 字节小端 BF16 scale（行级对称量化）。
  - 视觉塔 `model.visual.*` 保留官方 BF16 原张量，单独写入标准分片 `model-visual.safetensors`
    并登记到同一 `model.safetensors.index.json`，同时附带 `preprocessor_config.json`。

运行期只用标准 safetensors 头 + 标准索引文件定位字节，不依赖本脚本的任何中间文件。
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import shutil
import struct
import subprocess
import threading
import time
import urllib.request

import numpy as np

NF4_PLE_SRC_REPO = "Qwen/Qwen4-35B-A3B"
BF16_REPO = "Qwen/Qwen4-35B-A3B"

N_LAYERS = 40
N_EXPERTS = 256
GU_N, GU_K = 1024, 2048
DN_N, DN_K = 2048, 512
GU_W_BYTES = GU_N * GU_K * 3 // 4
GU_S_BYTES = GU_N * (GU_K // 64) * 2
DN_W_BYTES = DN_N * DN_K * 3 // 4
DN_S_BYTES = DN_N * (DN_K // 64) * 2
GU_W_OFF = 0
GU_S_OFF = GU_W_BYTES
DN_W_OFF = GU_S_OFF + GU_S_BYTES
DN_S_OFF = DN_W_OFF + DN_W_BYTES
SLAB_BYTES = DN_S_OFF + DN_S_BYTES  # 2,457,600

PLE_HEAD_DIM = 128
PLE_ROW_BYTES = PLE_HEAD_DIM + 2  # 130
PLE_CHUNKS_PER_SHARD = 8
EXP_EXPERTS_PER_TASK = 8

SHARD_SMALL_BYTES = 1_500_000_000


def bf16_le_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_le_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def pack_i6_u8(q_int8: np.ndarray) -> np.ndarray:
    # q_int8: [ec, N, K] 值域 [-31, 31]，按每 4 个权重 3 字节打包
    u = (q_int8.reshape(-1, 4).astype(np.int32) + 32).astype(np.uint32)
    w = u[:, 0] | (u[:, 1] << 6) | (u[:, 2] << 12) | (u[:, 3] << 18)
    out = np.empty((w.size, 3), dtype=np.uint8)
    out[:, 0] = (w & 0xFF).astype(np.uint8)
    out[:, 1] = ((w >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((w >> 16) & 0xFF).astype(np.uint8)
    return out.reshape(q_int8.shape[0], q_int8.shape[1] * q_int8.shape[2] * 3 // 4)


def quant_group_int6(arr2: np.ndarray):
    # arr2: [rows, K] float32 连续，返回 int8 [-31,31] 的 q 与 float32 scale [rows*K/64]
    arr2 = np.ascontiguousarray(arr2, dtype=np.float32)
    rows, k = arr2.shape
    g = arr2.reshape(-1, 64)
    amax = np.max(np.abs(g), axis=1)
    scale = np.where(amax > 1e-20, amax / 31.0, 1e-12).astype(np.float32)
    q = np.rint(g / scale[:, None]).clip(-31, 31).astype(np.int8).reshape(rows, k)
    return q, scale.reshape(-1)


def make_opener(proxy):
    op = urllib.request.build_opener()
    op._proxy_url = proxy
    return op


def http_get(opener, url, byte_range=None, timeout=240, retries=6):
    # opener 非空表示显式指定了代理；用 curl 做高效 Range 下载
    last = None
    for attempt in range(retries):
        cmd = [
            "curl", "-sfL", "--max-time", str(timeout),
            "-A", "nihility-iq-native-convert",
        ]
        proxy_url = getattr(opener, "_proxy_url", None)
        if proxy_url:
            cmd += ["-x", proxy_url]
        if byte_range is not None:
            cmd += ["-r", f"{byte_range[0]}-{byte_range[1]}"]
        cmd.append(url)
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=timeout + 15)
            if out.returncode == 0:
                return out.stdout
            last = RuntimeError(out.stderr.decode("utf-8", "replace")[:200])
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(0.8 + attempt * 1.5)
    raise RuntimeError(f"下载失败 {url} ({byte_range}): {last}")


def shard_url(source, repo, shard):
    if source == "modelscope":
        return f"https://www.modelscope.cn/models/{repo}/resolve/master/{shard}"
    return f"https://huggingface.co/{repo}/resolve/main/{shard}"


def download_to_file(opener, url, dst: pathlib.Path):
    tmp = dst.with_name(dst.name + ".dl")
    tmp.write_bytes(http_get(opener, url, timeout=120))
    os.replace(tmp, dst)


def fetch_index_and_headers(source, opener):
    idx_url = (
        f"https://www.modelscope.cn/models/{BF16_REPO}/resolve/master/model.safetensors.index.json"
        if source == "modelscope"
        else f"https://huggingface.co/{BF16_REPO}/resolve/main/model.safetensors.index.json"
    )
    hf_index = json.loads(http_get(opener, idx_url, timeout=60).decode("utf-8"))
    wm = hf_index["weight_map"]
    needed_shards = sorted(set(wm.values()))
    meta = {}

    def one(shard):
        url = shard_url(source, BF16_REPO, shard)
        h = http_get(opener, url, (0, 7), timeout=60)
        hlen = struct.unpack("<Q", h)[0]
        body = http_get(opener, url, (8, 8 + hlen - 1), timeout=120)
        tensors = json.loads(body[:hlen].decode("utf-8"))
        tensors.pop("__metadata__", None)
        meta[shard] = {"data_base": 8 + hlen, "tensors": tensors}

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(one, needed_shards))

    tensors = {}
    for shard, sinfo in meta.items():
        base = sinfo["data_base"]
        for name, v in sinfo["tensors"].items():
            st, en = v["data_offsets"]
            tensors[name] = (shard, base + st, en - st, v["dtype"], v["shape"])
    return tensors


def align8(b: bytes) -> bytes:
    pad = (-len(b)) % 8
    return b + b" " * pad



def run_only_experts(args, out: pathlib.Path, tmp: pathlib.Path, opener):
    import numpy as _np
    local_idx = json.loads((out / "model.safetensors.index.json").read_text())
    old_wm = local_idx["weight_map"]
    # 专家分片沿用 model-00006..00025-of-000NN.safetensors 命名（与原专家分片位置一致）
    exp_shard_set = {fn for t, fn in old_wm.items() if t.endswith(".int8_slab") or t.endswith(".int6_slab")}
    nums = sorted(int(fn.split("-")[1]) for fn in exp_shard_set)
    assert len(nums) == 20, f"预期 20 个专家分片，实际 {len(nums)}"
    num_total = len(set(old_wm.values()))
    expert_files = [f"model-{n:05d}-of-{num_total:05d}.safetensors" for n in nums]
    slab_names = {l: f"model.language_model.layers.{l}.mlp.experts.int6_slab" for l in range(N_LAYERS)}

    # 读取各专家分片 header，构建预分配布局
    part_sizes = []
    sorted_l_by_file = {}
    # 从旧 slab 张量名映射原分片，保持每层仍落在原分片里
    old_l_by_fn = {}
    for tname, fn in old_wm.items():
        if tname.endswith(".int8_slab") or tname.endswith(".int6_slab"):
            l = int(tname.split(".")[3])
            old_l_by_fn.setdefault(fn, []).append(l)
    for fn in expert_files:
        ls = sorted(old_l_by_fn[fn])
        assert len(ls) == 2
        sorted_l_by_file[fn] = ls

    tmap_file = tmp / "tensors_map.json"
    if tmap_file.exists():
        tensors = {k: tuple(v) for k, v in json.loads(tmap_file.read_text()).items()}
    else:
        tensors = fetch_index_and_headers(args.source, opener)
        tmap_file.write_text(json.dumps(tensors))

    part_fds = {}
    new_index_entries = {}
    off_map = {}
    total_file_sz = {}
    for fn in expert_files:
        d = {}
        off = 0
        for l in sorted_l_by_file[fn]:
            size = N_EXPERTS * SLAB_BYTES
            d[slab_names[l]] = ("U8", [N_EXPERTS, SLAB_BYTES], size, off)
            off += size
        hdr = {}
        for name in sorted(d):
            dt, sh, sz, ro = d[name]
            hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [ro, ro + sz]}
            new_index_entries[name] = fn
        hj = align8(json.dumps(hdr, separators=(",", ":")).encode("utf-8"))
        base = 8 + len(hj)
        for name in d:
            off_map[name] = base + d[name][3]
        total_sz = base + off
        total_file_sz[fn] = total_sz
        part = out / (fn + ".part")
        fd = os.open(str(part), os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, total_sz)
        os.pwrite(fd, struct.pack("<Q", len(hj)) + hj, 0)
        part_fds[fn] = fd

    tasks = []
    for e0 in range(0, N_EXPERTS, EXP_EXPERTS_PER_TASK):
        ec = min(EXP_EXPERTS_PER_TASK, N_EXPERTS - e0)
        for l in range(N_LAYERS):
            gu_shard, gu_a0, _, _, _ = tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
            dn_shard, dn_a0, _, _, _ = tensors[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
            tasks.append((f"i6:{l}:{e0}", l, slab_names[l], e0, ec,
                          gu_shard, gu_a0 + e0 * GU_N * GU_K * 2,
                          dn_shard, dn_a0 + e0 * DN_N * DN_K * 2))

    prog = tmp / "progress_i6.json"
    done = set(json.loads(prog.read_text())) if prog.exists() else set()
    todo = [t for t in tasks if t[0] not in done]
    lock = threading.Lock()
    t0 = time.time()
    last_log = [time.time()]

    def worker(t):
        tid, l, sname, e0, ec, gsh, ga0, dsh, da0 = t
        gu_raw = http_get(opener, shard_url(args.source, BF16_REPO, gsh), (ga0, ga0 + ec * GU_N * GU_K * 2 - 1))
        if len(gu_raw) != ec * GU_N * GU_K * 2:
            raise RuntimeError(f"GU 短读 {tid}")
        dn_raw = http_get(opener, shard_url(args.source, BF16_REPO, dsh), (da0, da0 + ec * DN_N * DN_K * 2 - 1))
        if len(dn_raw) != ec * DN_N * DN_K * 2:
            raise RuntimeError(f"DN 短读 {tid}")
        qg, sg = quant_group_int6(bf16_le_to_f32(gu_raw).reshape(ec * GU_N, GU_K))
        qd, sd = quant_group_int6(bf16_le_to_f32(dn_raw).reshape(ec * DN_N, DN_K))
        pg = pack_i6_u8(qg.reshape(ec, GU_N, GU_K))
        pd = pack_i6_u8(qd.reshape(ec, DN_N, DN_K))
        slab = np.zeros((ec, SLAB_BYTES), dtype=np.uint8)
        gu_sb = f32_to_bf16_le_bytes(sg)
        dn_sb = f32_to_bf16_le_bytes(sd)
        slab[:, GU_W_OFF:GU_S_OFF] = pg
        slab[:, GU_S_OFF:DN_W_OFF] = np.frombuffer(gu_sb, dtype=np.uint8).reshape(ec, GU_S_BYTES)
        slab[:, DN_W_OFF:DN_S_OFF] = pd
        slab[:, DN_S_OFF:] = np.frombuffer(dn_sb, dtype=np.uint8).reshape(ec, DN_S_BYTES)
        fn = new_index_entries[sname]
        with lock:
            os.pwrite(part_fds[fn], slab.tobytes(), off_map[sname] + e0 * SLAB_BYTES)
            done.add(tid)
            now = time.time()
            if now - last_log[0] >= 5.0:
                last_log[0] = now
                tmp_p = tmp / "progress_i6.json.tmp"
                tmp_p.write_text(json.dumps(sorted(done)))
                os.replace(tmp_p, prog)
                print(f"INT6 专家进度 {len(done)}/{len(tasks)} 块 ({now - t0:.0f}s)", flush=True)

    print(f"INT6 专家增量转换：{len(tasks)} 块，本次待跑 {len(todo)} 块", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, t) for t in todo]
        for f in futs:
            f.result()

    for fn, fd in part_fds.items():
        os.fsync(fd)
        os.close(fd)
        os.replace(out / (fn + ".part"), out / fn)

    # 重写标准索引：保留非专家/PLE 原映射，专家换成 int6_slab
    wm = {k: v for k, v in old_wm.items() if ".int8_slab" not in k and ".int6_slab" not in k}
    wm.update(new_index_entries)
    # 计算 payload total_size（读各最终分片头精确求和）
    total_payload = 0
    for fn in sorted(set(wm.values())):
        with open(out / fn, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode())
            for k, v in hdr.items():
                if k != "__metadata__":
                    total_payload += v["data_offsets"][1] - v["data_offsets"][0]
    idx_tmp = out / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps({"metadata": {"total_size": total_payload}, "weight_map": wm}, separators=(",", ":")))
    os.replace(idx_tmp, out / "model.safetensors.index.json")
    shutil.rmtree(tmp)
    print(f"INT6_EXPERTS_DONE: {out}（专家分片 20 个已原子替换并更新索引）", flush=True)


def run_vision(args, out: pathlib.Path, tmp: pathlib.Path, opener):
    tmap_file = tmp / "tensors_map.json"
    if tmap_file.exists():
        tensors = {k: tuple(v) for k, v in json.loads(tmap_file.read_text()).items()}
    else:
        tensors = fetch_index_and_headers(args.source, opener)
        tmap_file.write_text(json.dumps(tensors))
    vis_names = sorted(n for n in tensors if n.startswith("model.visual."))
    if not vis_names:
        raise RuntimeError("官方索引中未找到 model.visual.* 视觉张量")

    hdr = {}
    off_map = {}
    off = 0
    for name in vis_names:
        shard, abs_off, size, dtype, shape = tensors[name]
        if dtype != "BF16":
            raise RuntimeError(f"视觉张量 {name} 非 BF16: {dtype}")
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + size]}
        off_map[name] = (shard, abs_off, size, off)
        off += size
    hj = align8(json.dumps(hdr, separators=(",", ":")).encode("utf-8"))
    data_base = 8 + len(hj)
    total_sz = data_base + off

    vis_file = "model-visual.safetensors"
    part = out / (vis_file + ".part")
    fd = os.open(str(part), os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, total_sz)
    os.pwrite(fd, struct.pack("<Q", len(hj)) + hj, 0)

    done = 0
    lock = threading.Lock()

    def fetch_one(item):
        name, (shard, abs_off, size, rel_off) = item
        url = shard_url(args.source, BF16_REPO, shard)
        raw = http_get(opener, url, (abs_off, abs_off + size - 1), timeout=240)
        if len(raw) != size:
            raise RuntimeError(f"视觉张量短读 {name}: {len(raw)} != {size}")
        with lock:
            os.pwrite(fd, raw, data_base + rel_off)
            nonlocal done
            done += 1
            if done % 30 == 0 or done == len(vis_names):
                print(f"视觉张量进度 {done}/{len(vis_names)}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 16)) as ex:
        futs = [ex.submit(fetch_one, it) for it in off_map.items()]
        for f in futs:
            f.result()

    os.fsync(fd)
    os.close(fd)
    os.replace(part, out / vis_file)

    for fn in ("preprocessor_config.json", "processor_config.json"):
        dst = out / fn
        if args.source == "modelscope":
            u = f"https://www.modelscope.cn/models/{BF16_REPO}/resolve/master/{fn}"
        else:
            u = f"https://huggingface.co/{BF16_REPO}/resolve/main/{fn}"
        download_to_file(opener, u, dst)

    local_idx_path = out / "model.safetensors.index.json"
    local_idx = json.loads(local_idx_path.read_text())
    wm = {k: v for k, v in local_idx["weight_map"].items() if not k.startswith("model.visual.")}
    for name in vis_names:
        wm[name] = vis_file
    total_payload = 0
    for fn in sorted(set(wm.values())):
        with open(out / fn, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr2 = json.loads(f.read(hlen).decode())
            for k, v in hdr2.items():
                if k != "__metadata__":
                    total_payload += v["data_offsets"][1] - v["data_offsets"][0]
    idx_tmp = out / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps({"metadata": {"total_size": total_payload}, "weight_map": wm}, separators=(",", ":")))
    os.replace(idx_tmp, local_idx_path)
    print(f"VISION_DONE: {vis_file}（{len(vis_names)} 个 BF16 视觉张量已写入并更新索引）", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("models/qwen4-35b-a3b"))
    ap.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    ap.add_argument("--proxy", default=None, help="代理地址（默认直连 ModelScope）")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only-experts", action="store_true", help="复用目录中已有非专家/PLE 分片，仅重生成 INT6 专家分片与索引")
    ap.add_argument("--only-vision", action="store_true", help="在已有模型目录上补充官方 BF16 视觉塔分片与索引")
    args = ap.parse_args()

    proxy = args.proxy or os.environ.get("https_proxy") if args.source == "huggingface" else args.proxy
    opener = make_opener(proxy)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".convert_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if args.only_experts:
        run_only_experts(args, out, tmp, opener)
        return
    if args.only_vision:
        run_vision(args, out, tmp, opener)
        if tmp.exists() and not (tmp / "progress.json").exists():
            shutil.rmtree(tmp)
        return

    # 1. 标准配置文件与 tokenizer 文件
    small_files = {
        "config.json": "config.json",
        "generation_config.json": "generation_config.json",
        "tokenizer.json": "tokenizer-compat/tokenizer.json",
        "tokenizer_config.json": "tokenizer-compat/tokenizer_config.json",
        "vocab.json": "tokenizer-compat/vocab.json",
        "merges.txt": "tokenizer-compat/merges.txt",
        "chat_template.jinja": "tokenizer-compat/chat_template.jinja",
    }
    for dst_name, src_path in small_files.items():
        dst = out / dst_name
        if not dst.exists():
            url = (
                f"https://www.modelscope.cn/models/{BF16_REPO}/resolve/master/{src_path}"
                if args.source == "modelscope"
                else f"https://huggingface.co/{BF16_REPO}/resolve/main/{src_path}"
            )
            download_to_file(opener, url, dst)
    print("标准 config/tokenizer 文件已就位", flush=True)

    # 2. 官方张量位置表（缓存于临时目录）
    tmap_file = tmp / "tensors_map.json"
    if tmap_file.exists():
        tensors = {k: tuple(v) for k, v in json.loads(tmap_file.read_text()).items()}
    else:
        tensors = fetch_index_and_headers(args.source, opener)
        tmap_file.write_text(json.dumps(tensors))
    print(f"官方张量位置表加载完成: {len(tensors)} 项", flush=True)

    ple_prefix = None
    for k in tensors:
        if ".ple.ple_embedding.ngram_embedding.shard_0.weight" in k:
            ple_prefix = k.rsplit("ngram_embedding.shard_0.weight", 1)[0]
            break
    assert ple_prefix is not None, "未找到 PLE 嵌入张量"
    ple_layer_name = ple_prefix  # model.language_model.layers.1.ple.ple_embedding.

    # 收集 PLE 各分片真实行数，决定 PLE 分组输出 shard（每组 16 个 PLE 分片，共 8 组）
    ple_shapes = {}
    for i in range(128):
        key = f"{ple_prefix}ngram_embedding.shard_{i}.weight"
        _, _, size, dtype, shape = tensors[key]
        assert dtype == "BF16" and len(shape) == 2 and shape[1] == PLE_HEAD_DIM
        assert size == shape[0] * PLE_HEAD_DIM * 2
        ple_shapes[i] = shape[0]

    non_exp_names = sorted(
        n for n in tensors
        if n == "lm_head.weight"
        or (
            n.startswith("model.language_model.")
            and ".mlp.experts." not in n
            and "ngram_embedding" not in n
        )
    )

    shard_payloads = []  # list of dict name -> (dtype, shape, size, payload_off)
    cur = {}
    cur_off = 0
    cur_bytes = 0
    for n in non_exp_names:
        _, _, size, dtype, shape = tensors[n]
        if cur and cur_bytes + size > SHARD_SMALL_BYTES:
            shard_payloads.append(cur)
            cur = {}
            cur_off = 0
            cur_bytes = 0
        cur[n] = (dtype, shape, size, cur_off)
        cur_off += size
        cur_bytes += size
    if cur:
        shard_payloads.append(cur)

    for l0 in range(0, N_LAYERS, 2):
        d = {}
        off = 0
        for l in (l0, l0 + 1):
            name = f"model.language_model.layers.{l}.mlp.experts.int6_slab"
            size = N_EXPERTS * SLAB_BYTES
            d[name] = ("U8", [N_EXPERTS, SLAB_BYTES], size, off)
            off += size
        shard_payloads.append(d)

    for g in range(8):
        d = {}
        off = 0
        for i in range(g * 16, g * 16 + 16):
            rows = ple_shapes[i]
            size = rows * PLE_ROW_BYTES
            name = f"{ple_layer_name}ngram_embedding.shard_{i}.int8"
            d[name] = ("U8", [rows, PLE_ROW_BYTES], size, off)
            off += size
        shard_payloads.append(d)

    num_shards = len(shard_payloads)
    shard_names = [f"model-{i + 1:05d}-of-{num_shards:05d}.safetensors" for i in range(num_shards)]

    # 构建 weight_map 与 shard header 偏移
    weight_map = {}
    tensor_abs_off = {}  # name -> 在输出 shard 文件中的绝对起始字节
    shard_total_file_bytes = []
    for si, d in enumerate(shard_payloads):
        hdr = {}
        for name in sorted(d.keys()):
            dtype, shape, size, rel_off = d[name]
            hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [rel_off, rel_off + size]}
            weight_map[name] = shard_names[si]
        hj = align8(json.dumps(hdr, separators=(",", ":")).encode("utf-8"))
        data_start = 8 + len(hj)
        shard_total_file_bytes.append(data_start + cur_bytes_of(d))
        for name, (_, _, _, rel_off) in d.items():
            tensor_abs_off[name] = data_start + rel_off

    # 预分配 .part 文件并写 header（仅尚未完成的分片）
    prog_path = tmp / "progress.json"
    done = set(json.loads(prog_path.read_text())) if prog_path.exists() else set()
    fds = {}
    lock = threading.Lock()
    for si, fname in enumerate(shard_names):
        part = out / (fname + ".part")
        final = out / fname
        if final.exists() and final.stat().st_size == shard_total_file_bytes[si]:
            # 已完成分片的所有 task 视为完成（由下面按文件判断统一处理）
            pass
        fd = os.open(str(part), os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, shard_total_file_bytes[si])
        fds[si] = fd

    for si, fname in enumerate(shard_names):
        part = out / (fname + ".part")
        hdr = {}
        for name in sorted(shard_payloads[si].keys()):
            dtype, shape, size, rel_off = shard_payloads[si][name]
            hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [rel_off, rel_off + size]}
        hj = align8(json.dumps(hdr, separators=(",", ":")).encode("utf-8"))
        os.pwrite(fds[si], struct.pack("<Q", len(hj)) + hj, 0)

    # 构建任务列表 (task_id, kind, payload)
    tasks = []
    for name in non_exp_names:
        shard, a0, size, _dt, _sh = tensors[name]
        n_chunks = max(1, (size + 32 * 1024 * 1024 - 1) // (32 * 1024 * 1024))
        for ci in range(n_chunks):
            rel = ci * 32 * 1024 * 1024
            n = min(32 * 1024 * 1024, size - rel)
            tasks.append((f"nonexp:{name}#{ci}", "nonexp", (name, shard, a0 + rel, n, rel)))

    for l in range(N_LAYERS):
        gu_shard, gu_a0, gu_sz, _d1, _s1 = tensors[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
        dn_shard, dn_a0, dn_sz, _d2, _s2 = tensors[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
        slab_name = f"model.language_model.layers.{l}.mlp.experts.int6_slab"
        for e0 in range(0, N_EXPERTS, EXP_EXPERTS_PER_TASK):
            ec = min(EXP_EXPERTS_PER_TASK, N_EXPERTS - e0)
            tasks.append((
                f"exp:{l}:{e0}", "exp",
                (l, slab_name, e0, ec, gu_shard, gu_a0 + e0 * GU_N * GU_K * 2,
                 dn_shard, dn_a0 + e0 * DN_N * DN_K * 2),
            ))

    for i in range(128):
        pkey = f"{ple_layer_name}ngram_embedding.shard_{i}.weight"
        pshard, pa0, psz, _d, pshape = tensors[pkey]
        rows = pshape[0]
        rows_per_task = (rows + PLE_CHUNKS_PER_SHARD - 1) // PLE_CHUNKS_PER_SHARD
        tname = f"{ple_layer_name}ngram_embedding.shard_{i}.int8"
        for ci in range(PLE_CHUNKS_PER_SHARD):
            r0 = ci * rows_per_task
            rn = min(rows_per_task, rows - r0)
            if rn <= 0:
                continue
            tasks.append((
                f"ple:{i}:{ci}", "ple",
                (tname, pshard, pa0 + r0 * PLE_HEAD_DIM * 2, r0, rn),
            ))

    # 若目标分片已是完整 final 文件，则跳过属于该分片的任务
    def task_shard_idx(t):
        kind = t[1]
        p = t[2]
        if kind == "nonexp":
            return weight_map[p[0]] and shard_names.index(weight_map[p[0]])
        if kind == "exp":
            return shard_names.index(weight_map[p[1]])
        return shard_names.index(weight_map[p[0]])

    todo = [t for t in tasks if t[0] not in done]
    # 已完整落盘的 shard 即使 progress 丢失也跳过其任务
    skip_done_shards = set()
    for si, fname in enumerate(shard_names):
        final = out / fname
        if final.exists() and final.stat().st_size == shard_total_file_bytes[si]:
            skip_done_shards.add(fname)
    todo = [t for t in todo if shard_names[task_shard_idx(t)] not in skip_done_shards]

    print(f"输出共 {num_shards} 个标准 safetensors 分片；任务 {len(tasks)}，本次待执行 {len(todo)}", flush=True)

    done_bytes = [0]
    t0 = time.time()
    last_log = [time.time()]

    def write_at(si, data, file_off):
        with lock:
            os.pwrite(fds[si], data, file_off)

    def mark_done(tid, nbytes):
        with lock:
            done.add(tid)
            done_bytes[0] += nbytes
            now = time.time()
            if now - last_log[0] >= 5.0 or len(done) == len(tasks):
                last_log[0] = now
                tmp_p = tmp / "progress.json.tmp"
                tmp_p.write_text(json.dumps(sorted(done)))
                os.replace(tmp_p, prog_path)
                print(
                    f"进度 {len(done)}/{len(tasks)} 任务完成，本轮已处理 {done_bytes[0] / 1e9:.2f} GB，用时 {now - t0:.0f}s",
                    flush=True,
                )

    def quant_group_int8(block_f32, group_size):
        block_f32 = np.ascontiguousarray(block_f32, dtype=np.float32)
        rows, k = block_f32.shape
        g = block_f32.reshape(rows * (k // group_size), group_size)
        amax = np.max(np.abs(g), axis=1)
        scale = amax / 127.0
        scale = np.where(scale > 1e-20, scale, 1e-12).astype(np.float32)
        q = np.rint(g / scale[:, None]).clip(-127, 127).astype(np.int8)
        return q.reshape(rows, k), scale

    def worker(t):
        tid, kind, p = t
        if kind == "nonexp":
            name, shard, a0, n, rel = p
            data = http_get(opener, shard_url(args.source, BF16_REPO, shard), (a0, a0 + n - 1))
            if len(data) != n:
                raise RuntimeError(f"短读 {tid}: {len(data)} != {n}")
            si = shard_names.index(weight_map[name])
            # 输出张量内偏移 = rel
            write_at(si, data, tensor_abs_off[name] + rel)
            mark_done(tid, n)
        elif kind == "exp":
            l, slab_name, e0, ec, gu_shard, gu_a0, dn_shard, dn_a0 = p
            gu_raw = http_get(opener, shard_url(args.source, BF16_REPO, gu_shard), (gu_a0, gu_a0 + ec * GU_N * GU_K * 2 - 1))
            if len(gu_raw) != ec * GU_N * GU_K * 2:
                raise RuntimeError(f"GU 短读 {tid}")
            dn_raw = http_get(opener, shard_url(args.source, BF16_REPO, dn_shard), (dn_a0, dn_a0 + ec * DN_N * DN_K * 2 - 1))
            if len(dn_raw) != ec * DN_N * DN_K * 2:
                raise RuntimeError(f"DN 短读 {tid}")
            gu_f = bf16_le_to_f32(gu_raw).reshape(ec * GU_N, GU_K)
            dn_f = bf16_le_to_f32(dn_raw).reshape(ec * DN_N, DN_K)
            qg, sg = quant_group_int6(gu_f.reshape(ec * GU_N, GU_K))
            qd, sd = quant_group_int6(dn_f.reshape(ec * DN_N, DN_K))
            slab_np = np.zeros((ec, SLAB_BYTES), dtype=np.uint8)
            slab_np[:, GU_W_OFF:GU_S_OFF] = pack_i6_u8(qg.reshape(ec, GU_N, GU_K))
            slab_np[:, GU_S_OFF:DN_W_OFF] = np.frombuffer(f32_to_bf16_le_bytes(sg.reshape(-1)), dtype=np.uint8).reshape(ec, GU_S_BYTES)
            slab_np[:, DN_W_OFF:DN_S_OFF] = pack_i6_u8(qd.reshape(ec, DN_N, DN_K))
            slab_np[:, DN_S_OFF:] = np.frombuffer(f32_to_bf16_le_bytes(sd.reshape(-1)), dtype=np.uint8).reshape(ec, DN_S_BYTES)
            si = shard_names.index(weight_map[slab_name])
            out_off = tensor_abs_off[slab_name] + e0 * SLAB_BYTES
            write_at(si, slab_np.tobytes(), out_off)
            mark_done(tid, ec * SLAB_BYTES)
        else:
            tname, pshard, a0, r0, rn = p
            raw = http_get(opener, shard_url(args.source, BF16_REPO, pshard), (a0, a0 + rn * PLE_HEAD_DIM * 2 - 1))
            if len(raw) != rn * PLE_HEAD_DIM * 2:
                raise RuntimeError(f"PLE 短读 {tid}")
            f = bf16_le_to_f32(raw).reshape(rn, PLE_HEAD_DIM)
            q, s = quant_group_int8(f, PLE_HEAD_DIM)
            row_np = np.zeros((rn, PLE_ROW_BYTES), dtype=np.uint8)
            row_np[:, :PLE_HEAD_DIM] = q.view(np.uint8).reshape(rn, PLE_HEAD_DIM)
            sb = f32_to_bf16_le_bytes(s.reshape(-1))
            row_np[:, PLE_HEAD_DIM:] = np.frombuffer(sb, dtype=np.uint8).reshape(rn, 2)
            si = shard_names.index(weight_map[tname])
            out_off = tensor_abs_off[tname] + r0 * PLE_ROW_BYTES
            write_at(si, row_np.tobytes(), out_off)
            mark_done(tid, rn * PLE_ROW_BYTES)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, t) for t in todo]
        for f in futures:
            f.result()  # 任一失败直接抛出并终止

    for fd in fds.values():
        os.fsync(fd)
        os.close(fd)

    for fname in shard_names:
        part = out / (fname + ".part")
        final = out / fname
        os.replace(part, final)

    total_payload = sum(cur_bytes_of(d) for d in shard_payloads)
    index_doc = {"metadata": {"total_size": total_payload}, "weight_map": weight_map}
    idx_tmp = out / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps(index_doc, separators=(",", ":")))
    os.replace(idx_tmp, out / "model.safetensors.index.json")
    run_vision(args, out, tmp, opener)
    shutil.rmtree(tmp)
    print(f"NATIVE_MODEL_DONE: {out}（{num_shards} 个 safetensors 分片）", flush=True)


def cur_bytes_of(d):
    return sum(v[2] for v in d.values())


if __name__ == "__main__":
    main()
