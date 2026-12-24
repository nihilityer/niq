#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在冻结官方 Qwen4-35B-A3B 上批量 prefill 并缓存最后 token hidden（可断点续传）。

产出目录结构：
  <out-dir>/canonical/shard_00000.safetensors  (键 "h"，bf16 [N, 2048])
  <out-dir>/canonical/shard_00000.json         (元数据行，最后写入作为提交标记)
  <out-dir>/choice_shuffle_0/...
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompting
from model_loader import (
    collate_hf_features,
    forward_last_hidden,
    load_frozen_model,
    load_processor_and_tokenizer,
    prepare_features_parallel,
    prepare_hf_feature,
    run_preflight_checks,
)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_pils_for(rec, pack_dir):
    from PIL import Image
    ims = []
    for rel in rec.get("images") or []:
        p = Path(pack_dir) / rel
        with Image.open(p) as im:
            ims.append(im.convert("RGB"))
    return ims


def approx_len(rec):
    return len(rec.get("state") or "") + len(rec.get("instructions") or "") + 650 * len(rec.get("images") or [])


def build_tasks_for_pass(pack_dir, pack_mod, pass_name, num_slots, limit_per_split=0):
    """构造该 pass 的任务列表，长度分桶排序使每分片内序列长度相近。"""
    tasks = []
    splits = ["train", "val", "calibration", "test"] if pass_name == "canonical" else ["train"]
    shuffle_k = int(pass_name.split("_")[-1]) if pass_name.startswith("choice_shuffle_") else -1
    rng = random.Random(42000 + shuffle_k)

    for sp in splits:
        rows = read_jsonl(Path(pack_dir) / "data" / f"{sp}.jsonl")
        if pass_name != "canonical":
            rows = [r for r in rows if r["q_type"] == "choice"]
        rng.shuffle(rows)
        if limit_per_split > 0:
            rows = rows[:limit_per_split]
        for rec in rows:
            rec_use = rec
            if pass_name != "canonical":
                rec_use = prompting.shuffled_choice_record(rec, rng)
            prompt = pack_mod.build_prompt(rec_use)
            slots = pack_mod.active_slots(rec_use)
            gold_global = pack_mod.gold_slot_index(rec_use)
            # 校验 active_slots 与槽位下标一致
            if list(slots) != list(range(len(slots))):
                raise ValueError(f"非连续 active_slots 不支持: {slots}")
            c_obj = prompting.parse_criteria(rec_use)
            meta = {
                "sample_id": rec["sample_id"],
                "split": sp,
                "q_type": rec["q_type"],
                "source": rec["source"],
                "is_abstain": bool("__abstain__" in c_obj) if isinstance(c_obj, dict) else False,
                "active_slots": [int(s) for s in slots],
                "gold_pos": int(gold_global),
                "num_options": len(prompting.parse_criteria(rec_use)),
            }
            tasks.append((approx_len(rec_use), rec["sample_id"], rec_use, prompt, meta))

    tasks.sort(key=lambda x: (x[0], x[1]))
    return [t[1:] for t in tasks]


def _count_token_matches(proc, t, ref_rows, pack_dir):
    orig_tok = getattr(proc, "tokenizer", None)
    if orig_tok is not None:
        proc.tokenizer = t
    matched = 0
    first_bad = None
    try:
        for ref in ref_rows:
            ims = load_pils_for({"images": ref.get("images") or []}, pack_dir)
            f = prepare_hf_feature(proc, ref["prompt_text"], ims)
            ids = f["input_ids"].view(-1).tolist()
            exp = list(ref["ids"])
            if ids == exp:
                matched += 1
            elif first_bad is None:
                pos = next((i for i in range(min(len(ids), len(exp))) if ids[i] != exp[i]), min(len(ids), len(exp)))
                first_bad = (
                    f"sample={ref['sample_id']} len_hf={len(ids)} len_niq={len(exp)} "
                    f"first_diff={pos} hf={ids[max(0,pos-3):pos+5]} niq={exp[max(0,pos-3):pos+5]}"
                )
    finally:
        if orig_tok is not None:
            proc.tokenizer = orig_tok
    return matched, first_bad


def check_niq_token_parity(proc, tok, compat_tok, ref_rows, pack_dir):
    """强制校验 processor 展开的 input_ids 与 niq 参考 IDs 完全一致（返回选中的方案名与分词器）。"""
    candidates = [("default", tok)]
    if compat_tok is not None:
        candidates.append(("compat", compat_tok))
    last_info = None
    for label, t in candidates:
        matched, first_bad = _count_token_matches(proc, t, ref_rows, pack_dir)
        print(f"[extract] token 对齐检查({label} 分词器): {matched}/{len(ref_rows)} 完全一致", flush=True)
        if first_bad:
            print(f"[extract]   首个不一致: {first_bad}", flush=True)
        if matched == len(ref_rows):
            return label, t
        last_info = (label, matched, len(ref_rows), first_bad)
    raise RuntimeError(f"HF 分词/图像展开 token 序列与 niq 参考不一致，拒绝在错位输入上训练: {last_info}")


def shard_done(out_pass_dir, shard_idx, expected_ids, expected_dim):
    jp = out_pass_dir / f"shard_{shard_idx:05d}.json"
    sp = out_pass_dir / f"shard_{shard_idx:05d}.safetensors"
    if not jp.is_file() or not sp.is_file():
        return False
    try:
        meta = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return False
    ids = [r["sample_id"] for r in meta.get("rows", [])]
    return meta.get("dim") == expected_dim and len(ids) == len(expected_ids) and sorted(ids) == sorted(expected_ids)


def run_pass(model, backbone, lm_head, proc, pack_dir, pass_name, tasks, out_dir, args):
    out_pass = Path(out_dir) / pass_name
    out_pass.mkdir(parents=True, exist_ok=True)
    hidden_dim = int(model.config.text_config.hidden_size) if hasattr(model.config, "text_config") else 2048
    shard_size = args.shard_size
    total_shards = (len(tasks) + shard_size - 1) // shard_size
    pass_t0 = time.time()
    completed_rows = 0

    for si in range(total_shards):
        chunk = tasks[si * shard_size:(si + 1) * shard_size]
        expected_ids = [c[1] for c in chunk]
        if shard_done(out_pass, si, expected_ids, hidden_dim):
            completed_rows += len(chunk)
            continue

        # 按 token 预算和最大条数组批（chunk 已按近似长度排序）
        groups = []
        cur = []
        cur_max_tok = 0
        for item in chunk:
            rec_use, prompt, _meta = item[2], item[3], item[4]
            est_tok = max(64, (approx_len(rec_use) // 3) + 32)
            # 先按近似 token 数预组批，再按真实 token 数精排
            next_max = max(cur_max_tok, est_tok)
            if cur and (len(cur) >= args.max_batch_size or next_max * (len(cur) + 1) > args.batch_tokens):
                groups.append(cur)
                cur = []
                cur_max_tok = 0
            cur.append(item)
            cur_max_tok = max(cur_max_tok, est_tok)
        if cur:
            groups.append(cur)

        all_hidden = []
        all_meta = []
        t_shard = time.time()
        for grp in groups:
            prompts = [g[3] for g in grp]
            pils = [load_pils_for(g[2], pack_dir) for g in grp]
            feats = prepare_features_parallel(proc, prompts, pils, max_workers=args.cpu_workers)
            # 用真实 input_ids 长度做一次排序分桶能减少 padding 浪费
            order = sorted(range(len(feats)), key=lambda i: int(feats[i]["input_ids"].numel()))
            feats_ord = [feats[i] for i in order]
            pad_id = int(proc.tokenizer.pad_token_id if getattr(proc.tokenizer, "pad_token_id", None) is not None else proc.tokenizer.eos_token_id)
            batch = collate_hf_features(feats_ord, pad_id, device="cuda:0")
            with torch.inference_mode():
                h = forward_last_hidden(backbone, batch)
            h_cpu = h.to(torch.bfloat16).cpu()
            all_hidden.append(h_cpu)
            for oi in order:
                all_meta.append(grp[oi][4])
            del batch, feats, h

        h_cat = torch.cat(all_hidden, dim=0).contiguous()
        # 原子写入：先写 safetensors，最后写 json 作为完成标记
        sp_tmp = out_pass / f"shard_{shard_idx:05d}.safetensors.tmp"
        sp_final = out_pass / f"shard_{shard_idx:05d}.safetensors"
        jp_tmp = out_pass / f"shard_{shard_idx:05d}.json.tmp"
        jp_final = out_pass / f"shard_{shard_idx:05d}.json"
        save_file({"h": h_cat}, str(sp_tmp))
        meta_obj = {"pass": pass_name, "dim": hidden_dim, "rows": all_meta}
        jp_tmp.write_text(json.dumps(meta_obj, ensure_ascii=False), encoding="utf-8")
        os.replace(sp_tmp, sp_final)
        os.replace(jp_tmp, jp_final)

        completed_rows += len(chunk)
        elapsed = time.time() - pass_t0
        frac = completed_rows / max(len(tasks), 1)
        eta_min = (elapsed / max(frac, 1e-9) - elapsed) / 60.0
        print(
            f"[extract:{pass_name}] shard {si+1}/{total_shards} 行={completed_rows}/{len(tasks)} "
            f"本shard={time.time()-t_shard:.1f}s 预计剩余={eta_min:.1f}min "
            f"GPU显存分配={torch.cuda.memory_allocated()/1024**3:.1f}GiB 峰值={torch.cuda.max_memory_allocated()/1024**3:.1f}GiB",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="数据集 pack 目录")
    ap.add_argument("--model-dir", required=True, help="官方 BF16 Qwen/Qwen4-35B-A3B 目录")
    ap.add_argument("--out-dir", required=True, help="hidden 缓存根目录")
    ap.add_argument("--ref-file", required=True, help="本地 niq decision --export-refs 导出的 JSONL 参考清单")
    ap.add_argument("--passes", default="canonical,choice_shuffle_0", help="逗号分隔 pass 名")
    ap.add_argument("--limit-per-split", type=int, default=0, help="每切分最多样本数（0 为全量，冒烟测试用）")
    ap.add_argument("--batch-tokens", type=int, default=12288)
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--cpu-workers", type=int, default=8)
    args = ap.parse_args()

    pack_dir = Path(args.pack).resolve()
    pack_mod = prompting.load_pack_module(pack_dir)
    ref_rows = read_jsonl(args.ref_file)
    if not ref_rows:
        raise ValueError("--ref-file 为空，无法进行 token 对齐自检")

    model, backbone, lm_head, info = load_frozen_model(args.model_dir)
    proc, tok, compat_tok = load_processor_and_tokenizer(args.model_dir)

    # 1. token 级对齐自检（必要时自动采用 tokenizer-compat）
    matched_label, matched_tok = check_niq_token_parity(proc, tok, compat_tok, ref_rows[: min(64, len(ref_rows))], pack_dir)
    if getattr(proc, "tokenizer", None) is not None:
        proc.tokenizer = matched_tok
    print(f"[extract] 采用与 niq 完全一致的分词器方案: {matched_label}", flush=True)

    # 2. lm_head 与单/批一致性自检（取文本+图像混合样本）
    pf_recs = []
    text_added = img_added = 0
    for ref in ref_rows:
        has_img = bool(ref.get("images"))
        if has_img and img_added < 3:
            img_added += 1
        elif not has_img and text_added < 3:
            text_added += 1
        else:
            continue
        pf_recs.append((ref["prompt_text"], load_pils_for({"images": ref.get("images") or []}, pack_dir)))
        if len(pf_recs) >= 6:
            break

    pad_id = int(proc.tokenizer.pad_token_id if getattr(proc.tokenizer, "pad_token_id", None) is not None else proc.tokenizer.eos_token_id)
    pf_feats = [prepare_hf_feature(proc, t, ims) for t, ims in pf_recs]
    pf_batches = []
    for f in pf_feats:
        b = collate_hf_features([f], pad_id, device="cuda:0")
        pf_batches.append(b)
    preflight_info = run_preflight_checks(model, backbone, lm_head, pf_batches, pad_id, batch_sample_count=4)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "preflight.json").write_text(json.dumps({**info, **preflight_info}, ensure_ascii=False, indent=2), encoding="utf-8")

    for pass_name in args.passes.split(","):
        pass_name = pass_name.strip()
        if not pass_name:
            continue
        t0 = time.time()
        tasks = build_tasks_for_pass(pack_dir, pack_mod, pass_name, num_slots=64, limit_per_split=args.limit_per_split)
        print(f"[extract] pass={pass_name} 总任务 {len(tasks)}", flush=True)
        run_pass(model, backbone, lm_head, proc, pack_dir, pass_name, tasks, args.out_dir, args)
        print(f"[extract] pass={pass_name} 完成，耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
