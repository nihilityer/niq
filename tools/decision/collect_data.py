#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""服务器端公开数据下载与扩容主入口（研究用途，冻结 v1 评测集）。"""
import argparse
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from collect_sources import (
    RAW_FILES, TOOLACE_URL_PATH, build_candidates, download_file,
)


def parse_criteria(rec):
    c = rec["criteria"]
    return json.loads(c) if isinstance(c, str) else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="原 v1 数据集包目录（只读，绝不修改）")
    ap.add_argument("--raw-dir", required=True, help="原始分片缓存目录（本地 SSD 数据盘）")
    ap.add_argument("--out-dir", required=True, help="扩容后完整 pack 输出目录")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--max-new", type=int, default=0, help="最多保留多少条新样本（0 为按默认上限全量）")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    pack_dir = Path(args.pack).resolve()
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_data = out_dir / "data"
    out_data.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    endpoint = args.endpoint.rstrip("/")

    for fn, repo, path in RAW_FILES:
        url = f"{endpoint}/datasets/{repo}/resolve/main/{path}"
        download_file(url, raw_dir / fn)
    download_file(f"{endpoint}/{TOOLACE_URL_PATH}", raw_dir / "toolace_data.json")

    # 加载 v1 索引与防泄漏集合
    v1_by_split = {}
    v1_state_splits = {}
    for sp in ("train", "val", "calibration", "test"):
        rows = [json.loads(l) for l in open(pack_dir / "data" / f"{sp}.jsonl", encoding="utf-8") if l.strip()]
        v1_by_split[sp] = rows
        for r in rows:
            v1_state_splits.setdefault(r["state_id"], set()).add(sp)
    nontrain_states = {sid for sid, sps in v1_state_splits.items() if sps != {"train"}}
    train_states = {sid for sid, sps in v1_state_splits.items() if sps == {"train"}}

    seen_keys = set()
    for r in v1_by_split["train"]:
        c = json.dumps(parse_criteria(r), ensure_ascii=False, sort_keys=True)
        seen_keys.add((r["state_id"], r["q_type"], str(r.get("state",""))[:200], r["instructions"][:200], c))

    rng = random.Random(args.seed)
    caps = {"boolq": 12000, "ocnli": 16000, "cmmlu": 7000, "banking77": 6000, "toolace_choice": 8000, "toolace_noul": 6000, "toolace_abstain": 4000}
    cands = build_candidates(raw_dir, rng, caps)

    new_train = []
    val_ext = []
    leak_dropped = 0
    dup_dropped = 0
    for rec in cands:
        sid = rec["state_id"]
        if sid in nontrain_states:
            leak_dropped += 1
            continue
        c = json.dumps(parse_criteria(rec), ensure_ascii=False, sort_keys=True)
        dkey = (sid, rec["q_type"], str(rec.get("state",""))[:200], rec["instructions"][:200], c)
        if dkey in seen_keys:
            dup_dropped += 1
            continue
        seen_keys.add(dkey)

        if sid in train_states:
            rec["split"] = "train"
        else:
            h = int(hashlib.md5(sid.encode("utf-8")).hexdigest(), 16) % 1000
            rec["split"] = "train" if h < 980 else "val_ext"
        if rec["split"] == "train":
            new_train.append(rec)
        else:
            val_ext.append(rec)

    if args.max_new > 0:
        rng.shuffle(new_train)
        new_train = new_train[: args.max_new]

    # 校验：任何新增 train/val_ext 与 v1 非 train state_id 无交集
    assert not ({r["state_id"] for r in new_train} & nontrain_states), "检测到与冻结评测集重叠的 state_id"
    assert not ({r["state_id"] for r in val_ext} & nontrain_states), "检测到 val_ext 与冻结评测集重叠的 state_id"
    print(f"[collect] 丢弃防泄漏样本 {leak_dropped}、重复 {dup_dropped}；新 train {len(new_train)}、val_ext {len(val_ext)}", flush=True)

    # 写出：val/calibration/test 逐字节复制 v1；train 为 v1+新增；sample_id 保证全局唯一
    for sp in ("val", "calibration", "test"):
        shutil.copyfile(pack_dir / "data" / f"{sp}.jsonl", out_data / f"{sp}.jsonl")

    all_ids = {r["sample_id"] for sp in ("val", "calibration", "test") for r in v1_by_split[sp]}
    all_ids.update(r["sample_id"] for r in v1_by_split["train"])
    ext_seq = 0

    def assign_id(r):
        nonlocal ext_seq
        while True:
            cand = f"ext_{ext_seq:07d}"
            ext_seq += 1
            if cand not in all_ids:
                all_ids.add(cand)
                r["sample_id"] = cand
                return r

    for r in new_train:
        assign_id(r)
    for r in val_ext:
        assign_id(r)

    with open(out_data / "train.jsonl", "w", encoding="utf-8") as f:
        for r in v1_by_split["train"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in new_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_data / "val_ext.jsonl", "w", encoding="utf-8") as f:
        for r in val_ext:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 自包含 pack 辅助文件与图像目录（软链避免复制 351MB 图像）
    shutil.copyfile(pack_dir / "prompts_and_labels.py", out_dir / "prompts_and_labels.py")
    from concurrent.futures import ThreadPoolExecutor
    img_dst = out_dir / "images"
    img_dst.mkdir(parents=True, exist_ok=True)
    img_files = list((pack_dir / "images").glob("*.jpg"))

    def cp_img(p):
        d = img_dst / p.name
        if not d.exists() or d.stat().st_size != p.stat().st_size:
            shutil.copyfile(p, d)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(cp_img, img_files))

    stats = {
        "source": "v1_frozen_eval_plus_public_expansion",
        "train_total": len(v1_by_split["train"]) + len(new_train),
        "train_from_v1": len(v1_by_split["train"]),
        "train_new": len(new_train),
        "val_ext": len(val_ext),
        "val": len(v1_by_split["val"]),
        "calibration": len(v1_by_split["calibration"]),
        "test": len(v1_by_split["test"]),
        "new_train_by_source": dict(Counter(r["source"] for r in new_train)),
        "source_licenses_note": {
            "ToolACE": "Apache-2.0（HF 数据集卡片标注）",
            "BoolQ": "CC BY-SA（沿用 v1 README 许可说明，研究使用）",
            "CMMLU/OCNLI/Banking77": "沿用原数据集各自许可条款；本包仅限研究验证，商用前需核对替换",
        },
    }
    (out_dir / "manifest_ext.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] 扩容完成 -> {out_dir}\n{json.dumps(stats, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
