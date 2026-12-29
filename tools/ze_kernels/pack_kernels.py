#!/usr/bin/env python3
"""Selects required DG2 kernels, verifies them via pure Level Zero, and packs them.

Build-time tool only. Produces kernels.bin + manifest.json embedded by the Rust engine.
"""
import ctypes as C
import glob
import json
import os
import struct
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WORK = os.environ.get("WORK", os.path.join(REPO_ROOT, "target", "ze_kernels"))
DEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "kernels", "assets", "qwen4"
)


def elf_zts_symbols(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, _ = struct.unpack_from("<HHH", data, 58)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            return []
        vals = struct.unpack_from("<IIQQQQIIQQ", data, off)
        secs.append((vals[0], vals[1], vals[4], vals[5], vals[6], vals[9]))
    out = []
    for _, stype, offset, size, link, entsize in secs:
        if stype != 2 or link >= len(secs) or not entsize:
            continue
        str_off, str_size = secs[link][2], secs[link][3]
        strtab = data[str_off:str_off + str_size]
        for i in range(size // entsize):
            so = offset + i * entsize
            st_name = struct.unpack_from("<I", data, so)[0]
            end = strtab.find(b"\x00", st_name)
            if end < 0:
                continue
            s = strtab[st_name:end].decode("utf-8", "replace")
            if s.startswith("_ZTS"):
                out.append(s)
    return out


def main():
    os.makedirs(DEST, exist_ok=True)
    files = sorted(glob.glob(os.path.join(WORK, "static", "aurex.*")) +
                   glob.glob(os.path.join(WORK, "static", "driver.*")))
    sym_to_file = {}
    for f in files:
        for s in set(elf_zts_symbols(f)):
            sym_to_file.setdefault(s, f)

    obs = json.load(open(os.path.join(WORK, "out", "observed_launches.json")))["kernels"]

    def find_obs(substr):
        m = [k for k in obs if substr in k["name"]]
        assert len(m) == 1, f"{substr}: {len(m)} matches"
        k = m[0]
        return k["name"], k["args"], k["wg"][0]

    entries = {}

    def add_obs(key, substr, wg_override=None):
        sym, args, wg = find_obs(substr)
        entries[key] = {"symbol": sym, "args": args, "wg": wg_override or wg}

    add_obs("gemv_bf16_r1", "GemvBf16KernelILi1EEE")
    add_obs("gemv_bf16_r2", "GemvBf16KernelILi2EEE")
    add_obs("gemv_bf16_r3", "GemvBf16KernelILi3EEE")
    add_obs("gemv_bf16_r4", "GemvBf16KernelILi4EEE")
    add_obs("gemm_nt_cab4", "GemmExt128x256PureNoneILb1ELb0ELb0EEE")
    add_obs("hc_norm", "EsimdHcInjectGroupedRmsNormKernelE")
    for r in (1, 2, 3, 4):
        add_obs(f"hc_down_r{r}", f"EsimdHcDecodeDownInjectKernelILi{r}EEE")
        add_obs(f"hc_up_r{r}", f"EsimdHcDecodeUpMixKernelILi{r}ELi256EEE")
        add_obs(f"moe_front_r{r}", f"EsimdMoeFrontFusedKernelILi{r}ELi2ELi8EEE")
    add_obs("router_topk256", "EsimdRouterSoftmaxTopK256KernelE")

    add_obs("moe_accum", "EsimdMoeOrderedAccumulateKernelE")
    add_obs("gdn_dec", "EsimdGdnDecodeBf16KernelILb1EEE")
    add_obs("gdn_commit", "EsimdGdnCommitConvHistoryKernelE")
    add_obs("qsa_sel_topk", "EsimdQsaSelectTopKBlocksFastKernelE")
    add_obs("qsa_sdpa_p1", "EsimdSdpaQsa256Phase1Bf16KernelILi8EEE")
    add_obs("qsa_sdpa_merge", "EsimdSdpaQsa256MergeGateKernelE")
    add_obs("grouped_gemm_l_nt_bf16", "GroupedGemmBf16NoBiasKernelILb1ELb1ELb0EEE")
    add_obs("grouped_gemm_s_nt_bf16", "GroupedGemmBf16NoBiasKernelILb0ELb1ELb0EEE")

    def add_static(key, suffix, args, wg):
        matches = [s for s in sym_to_file if s.endswith(suffix)]
        assert len(matches) == 1, f"{key}: suffix {suffix} matches {len(matches)}"
        entries[key] = {"symbol": matches[0], "args": args, "wg": wg}

    add_static("grouped_swiglu_l_nt", "GroupedSwigluGemmLargeBf16KernelE", [8, 8, 8, 8, 4, 4, 4, 4], 32)
    add_static("grouped_swiglu_s_nt", "GroupedSwigluGemmBf16KernelILb1EEE", [8, 8, 8, 8, 4, 4, 4, 4], 32)
    add_static("gdn_scan_xmx", "EsimdGdnChunkScanXmxKernelE", [8, 8, 8, 4, 4], 16)

    niq_defs = [
        ("niq_gdn_prep", "NiqGdnPrepare", [8] * 6 + [4] * 6 + [8], 16),
        ("niq_gdn_finish", "NiqGdnFinish", [8, 8, 8, 4, 4, 4, 4, 4, 8], 16),
        ("niq_ring_write", "NiqBf16RowsToF32Ring", [8, 8, 4, 4, 4, 4, 4], 64),
        ("niq_hc_mix_red", "NiqHcMixReduceSigmoid", [8, 8, 8, 4, 4, 4], 64),
        ("niq_ple_conv_pre", "NiqPleConvPrefill", [8, 8, 8, 4, 4, 4, 8, 8, 8], 64),
        ("niq_qsa_idx_pre", "NiqQsaIndexerPrefill", [8] * 9 + [4] * 3, 32),
        ("niq_qsa_bscore", "NiqQsaBlockScoresPrefill", [8] * 4 + [4] * 3, 128),
        ("niq_qsa_decode_map", "NiqQsaDecodeMapBlocks", [8] * 4 + [4], 64),
        ("niq_qsa_pre_map", "NiqQsaPrefillMapBuild", [8] * 5 + [4] * 4, 64),
        ("niq_kv_page_xfer", "NiqKvPageXfer", [8] * 3 + [4] * 8, 64),
        ("niq_qsa_topk", "NiqQsaSelectTopKPrefill", [8] * 2 + [4] * 5, 256),
        ("niq_dequant_int6", "NiqDequantInt6", [8, 4, 4, 4, 8], 64),
        ("niq_vis_gemm", "NiqVisGemmBiasAct", [8] * 5 + [4] * 4, 256),
        ("niq_vis_ln", "NiqVisLayerNorm", [8] * 4 + [4] * 3, 64),
        ("niq_vis_pos", "NiqVisAddPosEmbed", [8] * 4 + [4] * 2, 64),
        ("niq_vis_rope", "NiqVisQkvBiasRope", [8] * 4 + [4] * 4, 64),
        ("niq_vis_sdpa", "NiqVisSdpa", [8, 8, 4, 4, 4, 4, 4], 256),
        ("niq_moe_bgu_int6", "NiqMoeBatchGuInt6", [8] * 5 + [4] * 4, 64),
        ("niq_moe_bdn_int6", "NiqMoeBatchDownInt6", [8] * 5 + [4] * 4, 64),
        ("niq_argmax_bf16_blk", "NiqArgmaxBf16Block", [8, 8, 4, 4], 256),
        ("niq_argmax_bf16_red", "NiqArgmaxBf16Reduce", [8, 8, 8, 4], 128),
        ("niq_swiglu", "NiqSwiglu", [8, 8, 4, 4], 64),
        ("niq_moe_red", "NiqMoeGatherReduce", [8] * 4 + [4] * 4 + [8] * 2, 64),
        ("niq_hc_down_epi", "NiqHcDownEpilogue", [8, 8, 8, 4, 4], 64),
        ("niq_gather_bf16", "NiqGatherRowsBf16", [8, 8, 8, 4, 4], 64),
        ("niq_ple_gv", "NiqPleGateValue", [8, 8, 8, 8, 4, 4, 4, 4], 16),
        ("niq_qsa_pre_prep", "NiqQsaPrefillPrepare", [8] * 10 + [4] * 9, 16),
        ("niq_qsa_score_paged", "NiqQsaScoreHistPaged", [8] * 6 + [4] * 2, 32),
        ("niq_sdpa_pre_paged", "NiqSdpaPreQsaPaged", [8] * 8 + [4] * 8, 4),
    ]
    for key, cname, args, wg in niq_defs:
        add_static(key, f"N3niq{len(cname)}{cname}E", args, wg)
    for r in (2, 3, 4):
        add_static(f"hc_down_r{r}", f"EsimdHcDecodeDownInjectKernelILi{r}EEE", [8] * 5 + [4] * 3, 16)
        add_static(f"hc_up_r{r}", f"EsimdHcDecodeUpMixKernelILi{r}ELi256EEE", [8] * 4 + [4], 32)

    ze = C.CDLL("libze_loader.so.1")
    P, U32, SZ, I32 = C.c_void_p, C.c_uint32, C.c_size_t, C.c_int32

    def proto(n, *a):
        fn = getattr(ze, n)
        fn.restype = I32
        fn.argtypes = list(a)
        return fn

    zeInit = proto("zeInit", U32)
    zeDriverGet = proto("zeDriverGet", C.POINTER(U32), C.POINTER(P))
    zeDeviceGet = proto("zeDeviceGet", P, C.POINTER(U32), C.POINTER(P))
    zeContextCreate = proto("zeContextCreate", P, P, C.POINTER(P))
    zeModuleCreate = proto("zeModuleCreate", P, P, P, C.POINTER(P), P)
    zeKernelCreate = proto("zeKernelCreate", P, P, C.POINTER(P))
    zeKernelGetProperties = proto("zeKernelGetProperties", P, P)
    zeKernelDestroy = proto("zeKernelDestroy", P)
    zeModuleDestroy = proto("zeModuleDestroy", P)
    zeContextDestroy = proto("zeContextDestroy", P)

    class MD(C.Structure):
        _fields_ = [("stype", I32), ("pNext", P), ("format", I32), ("inputSize", SZ),
                    ("pInputModule", P), ("pBuildFlags", C.c_char_p), ("pConstants", P)]

    class KD(C.Structure):
        _fields_ = [("stype", I32), ("pNext", P), ("flags", U32), ("pKernelName", C.c_char_p)]

    class CD(C.Structure):
        _fields_ = [("stype", I32), ("pNext", P), ("flags", U32)]

    assert zeInit(1) == 0
    dc = U32(0)
    zeDriverGet(C.byref(dc), None)
    dr = (P * dc.value)()
    zeDriverGet(C.byref(dc), dr)
    nd = U32(0)
    zeDeviceGet(dr[0], C.byref(nd), None)
    dv = (P * nd.value)()
    zeDeviceGet(dr[0], C.byref(nd), dv)
    ctx = P()
    cd = CD(0xD, None, 0)
    assert zeContextCreate(dr[0], C.byref(cd), C.byref(ctx)) == 0

    mod_handles = {}
    mod_blobs = []
    mod_offsets = {}
    blob = bytearray()
    max_spill = 0

    for key in sorted(entries):
        e = entries[key]
        path = sym_to_file[e["symbol"]]
        if path not in mod_handles:
            raw = open(path, "rb").read()
            arr = (C.c_ubyte * len(raw)).from_buffer_copy(raw)
            m = MD(0x1B, None, 1, len(raw), C.cast(arr, P), None, None)
            mh = P()
            r = zeModuleCreate(ctx, dv[0], C.byref(m), C.byref(mh), None)
            assert r == 0, f"{key}: zeModuleCreate 0x{r:x}"
            mod_handles[path] = (mh, arr)
            off = len(blob)
            blob.extend(raw)
            while len(blob) % 256:
                blob.append(0)
            mod_offsets[path] = (len(mod_blobs), off, len(raw))
            mod_blobs.append(path)
        mh = mod_handles[path][0]
        kd = KD(0x1D, None, 0, e["symbol"].encode())
        kh = P()
        r = zeKernelCreate(mh, C.byref(kd), C.byref(kh))
        assert r == 0, f"{key}: zeKernelCreate 0x{r:x}"
        rawp = (C.c_uint32 * 32)()
        rawp[0] = 0x1E
        assert zeKernelGetProperties(kh, C.cast(rawp, P)) == 0
        num_args, local_mem, priv, spill = rawp[4], rawp[12], rawp[13], rawp[14]
        req_wg = [rawp[5], rawp[6], rawp[7]]
        zeKernelDestroy(kh)
        assert num_args == len(e["args"]), f"{key}: L0 num_args {num_args} != expected {len(e['args'])}"
        max_spill = max(max_spill, spill)
        e["module"] = mod_offsets[path][0]
        e["slm"] = local_mem
        e["priv"] = priv
        e["spill"] = spill
        e["req_wg"] = req_wg
        if spill != 0 or priv != 0:
            print(f"WARN spill/priv nonzero {key}: spill={spill} priv={priv}")

    for mh, arr in mod_handles.values():
        zeModuleDestroy(mh)
    zeContextDestroy(ctx)

    mods_meta = []
    for path in mod_blobs:
        _, off, size = mod_offsets[path]
        mods_meta.append({"offset": off, "size": size})

    manifest = {"modules": mods_meta, "kernels": entries}
    with open(os.path.join(DEST, "kernels.bin"), "wb") as f:
        f.write(blob)
    with open(os.path.join(DEST, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"packed {len(entries)} kernels into {len(mods_meta)} modules, "
          f"kernels.bin={len(blob)/1024/1024:.2f} MiB, max_spill={max_spill} -> {DEST}")


if __name__ == "__main__":
    main()
