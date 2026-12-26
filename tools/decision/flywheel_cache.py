#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把飞轮已确认/修正的样本与缓存的 hidden 向量组装成训练张量（需 numpy）。"""
import hashlib
import json
from pathlib import Path

import numpy as np

import flywheel


def load_flywheel_splits(log_dir, pack_mod, model_fp, include_auto=False):
    """读取已确认样本的 hidden 并分组为 fw_train(80%) 与 fw_val(20% 留出集)。

    返回 (fw_train_NpSplit, fw_val_NpSplit, stats_dict)，类型由调用方注入构造器。
    """
    from np_head_data import NpSplit, metas_from_record

    log_dir = Path(log_dir)
    anns = flywheel.load_annotations(log_dir)
    fw_train = NpSplit()
    fw_val = NpSplit()
    n_reviewed = 0
    n_nonfinite = 0
    n_fp_skip = 0

    for jp in sorted(log_dir.glob("seg_*.jsonl")):
        bp = jp.with_suffix(".bin")
        if not bp.is_file():
            continue
        lines = [l for l in jp.read_text(encoding="utf-8").splitlines() if l.strip()]
        raw = bp.read_bytes()
        if len(raw) != len(lines) * 8192:
            continue  # 未完成写入的段跳过
        X = np.frombuffer(raw, dtype="<f4").reshape(len(lines), 2048)
        rows = [json.loads(l) for l in lines]
        buckets = {}
        for line_idx, rec in enumerate(rows):
            sid = rec["sample_id"]
            ann = anns.get(sid)
            gold = None
            if ann:
                act = ann["action"]
                if act == "correct":
                    g = str(ann.get("gold", ""))
                    if flywheel.validate_gold(rec, g):
                        gold = g
                elif act == "accept":
                    g = str(rec.get("pred_gold", ""))
                    if flywheel.validate_gold(rec, g):
                        gold = g
            elif include_auto:
                g = str(rec.get("pred_gold", ""))
                if flywheel.validate_gold(rec, g) and float(rec.get("confidence", 0.0)) >= 0.85:
                    gold = g
            if gold is None:
                continue
            if not bool(rec.get("h_finite", True)) or not bool(np.isfinite(X[line_idx]).all()):
                n_nonfinite += 1
                continue
            rfp = str(rec.get("model_fingerprint") or "")
            if model_fp and rfp and rfp != model_fp:
                n_fp_skip += 1
                continue
            n_reviewed += 1
            h = int(hashlib.md5(str(rec["state_id"]).encode("utf-8")).hexdigest(), 16) % 10
            bucket = "train" if h < 8 else "val"
            buckets.setdefault(bucket, []).append((line_idx, rec, gold))

        for bkey, triples in buckets.items():
            idxs = [t[0] for t in triples]
            recs_mod = []
            for _, r, g in triples:
                rr = dict(r)
                rr["gold"] = g
                recs_mod.append(rr)
            metas = [metas_from_record(rr, pack_mod) for rr in recs_mod]
            if bkey == "train":
                fw_train.add_chunk(X[idxs], metas)
            else:
                fw_val.add_chunk(X[idxs], metas)

    stats = {
        "reviewed_used": n_reviewed,
        "fw_train_rows": len(fw_train),
        "fw_val_rows": len(fw_val),
        "skipped_nonfinite": n_nonfinite,
        "skipped_fingerprint_mismatch": n_fp_skip,
        "flywheel_dir": str(log_dir),
    }
    return fw_train, fw_val, stats
