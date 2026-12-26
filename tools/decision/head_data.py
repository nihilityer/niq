#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缓存数据加载与目标向量组装（供 train_head.py 使用）。"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import prompting

QT_NAMES = ("noul", "choice", "score")
QT_TO_ID = {q: i for i, q in enumerate(QT_NAMES)}


class SplitData:
    def __init__(self):
        self.h = None
        self.k_counts = None
        self.gold_pos = None
        self.qt_id = None
        self.is_abstain = None
        self.sample_ids = []
        self.sources = []
        self.soft_y = None
        self.has_teacher = None

    def add_chunk(self, h_rows, metas):
        n = h_rows.shape[0]
        if n == 0:
            return
        if len(metas) != n:
            raise ValueError("特征行数与元数据条数不一致")
        hf = h_rows.float().cpu()
        ks = torch.tensor([len(m["active_slots"]) for m in metas], dtype=torch.long)
        for m in metas:
            if list(m["active_slots"]) != list(range(len(m["active_slots"]))):
                raise ValueError(f"非连续激活槽位: {m['active_slots']}")
            gp = int(m["gold_pos"])
            if gp < 0 or gp >= len(m["active_slots"]):
                raise ValueError("gold_pos 越界")

        gp_t = torch.tensor([int(m["gold_pos"]) for m in metas], dtype=torch.long)
        qt_t = torch.tensor([QT_TO_ID[m["q_type"]] for m in metas], dtype=torch.long)
        ab_t = torch.tensor([bool(m.get("is_abstain", False)) for m in metas], dtype=torch.bool)

        for attr, val in (("h", hf), ("k_counts", ks), ("gold_pos", gp_t), ("qt_id", qt_t), ("is_abstain", ab_t)):
            cur = getattr(self, attr)
            setattr(self, attr, val if cur is None else torch.cat([cur, val], dim=0))
        self.sample_ids.extend(m["sample_id"] for m in metas)
        self.sources.extend(m["source"] for m in metas)

    def to(self, device):
        for k in ("h", "k_counts", "gold_pos", "qt_id", "is_abstain", "soft_y", "has_teacher"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v.to(device))
        return self

    def select_tensors(self, idx, num_slots):
        ks = self.k_counts[idx]
        mask = torch.arange(num_slots, device=self.h.device).unsqueeze(0) < ks.unsqueeze(1)
        hard = F.one_hot(self.gold_pos[idx], num_classes=num_slots).float() * mask.float()
        soft = self.soft_y[idx] if self.soft_y is not None else hard
        has_t = self.has_teacher[idx] if self.has_teacher is not None else torch.zeros(len(idx), dtype=torch.bool, device=self.h.device)
        return self.h[idx], mask, hard, soft, has_t


def attach_soft_targets(ds: SplitData, rec_by_id: dict, teacher_map: dict, pack_mod, num_slots: int):
    """为有教师软标签的训练样本预计算目标向量；无教师行保持与 hard 等价并由 has_teacher 标记。"""
    n = len(ds.sample_ids)
    if n == 0:
        return
    soft = torch.zeros(n, num_slots, dtype=torch.float32)
    has_t = torch.zeros(n, dtype=torch.bool)
    for i, sid in enumerate(ds.sample_ids):
        soft[i, int(ds.gold_pos[i].item())] = 1.0
        tp = teacher_map.get(sid) if teacher_map else None
        if tp is None or sid not in rec_by_id:
            continue
        rec = dict(rec_by_id[sid])
        rec["teacher_probs"] = tp
        try:
            probs, slots = pack_mod.target_distribution(rec, num_slots=num_slots)
        except Exception:
            continue
        if len(slots) != int(ds.k_counts[i].item()):
            continue
        ssum = sum(probs)
        if ssum > 0.5 and all(p >= 0 for p in probs):
            soft[i] = torch.tensor(probs, dtype=torch.float32)
            has_t[i] = True
    ds.soft_y = soft
    ds.has_teacher = has_t


def metas_from_records(recs, pack_mod):
    out = []
    for r in recs:
        slots = pack_mod.active_slots(r)
        c_obj = prompting.parse_criteria(r)
        out.append({
            "sample_id": r["sample_id"],
            "q_type": r["q_type"],
            "source": r["source"],
            "active_slots": [int(s) for s in slots],
            "gold_pos": pack_mod.gold_slot_index(r),
            "is_abstain": isinstance(c_obj, dict) and "__abstain__" in c_obj,
        })
    return out


def load_pack_records(pack_dir):
    pack_dir = Path(pack_dir)
    rec_by_id = {}
    for sp in ("train", "val", "calibration", "test", "val_ext"):
        p = pack_dir / "data" / f"{sp}.jsonl"
        if not p.is_file():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rec_by_id[r["sample_id"]] = r
    return rec_by_id


def load_server_cache(cache_root: Path, pack_mod):
    """返回 dict[str, SplitData]，键含 train/val/calibration/test（shuffle pass 并入 train）。"""
    cache_root = Path(cache_root)
    out = {k: SplitData() for k in ("train", "val", "calibration", "test")}
    pass_dirs = sorted(
        [p for p in cache_root.iterdir() if p.is_dir() and (p.name == "canonical" or p.name.startswith("choice_shuffle_"))],
        key=lambda p: p.name,
    )
    for pd in pass_dirs:
        for jp in sorted(pd.glob("shard_*.json")):
            meta = json.loads(jp.read_text(encoding="utf-8"))
            rows = meta["rows"]
            h = load_file(str(jp.with_suffix(".safetensors")))["h"]
            if len(rows) != h.shape[0]:
                raise RuntimeError(f"分片行数与 JSON 不符: {jp}")
            buckets = {}
            finite_rows = torch.isfinite(h).all(dim=1).tolist()
            for i, r in enumerate(rows):
                if not finite_rows[i]:
                    continue
                key = "train" if pd.name != "canonical" else r["split"]
                if key in out:
                    buckets.setdefault(key, []).append(i)
            for key, idxs in buckets.items():
                idx_t = torch.tensor(idxs, dtype=torch.long)
                sub_m = [rows[i] for i in idxs]
                out[key].add_chunk(h[idx_t], sub_m)
    return out


def load_niq_cache(niq_dir: Path, rec_by_id: dict, pack_mod):
    """读取 niq decision --dump-hidden 产物，按原记录 split 分组。"""
    out = {k: SplitData() for k in ("train", "val", "calibration", "test")}
    jps = []
    for part in prompting.parse_cache_dirs(niq_dir):
        d = Path(part)
        found = sorted(d.glob("shard_*.json"))
        if not found:
            raise FileNotFoundError(f"目录中没有 shard_*.json: {d}")
        jps.extend(found)
    for jp in jps:
        meta = json.loads(jp.read_text(encoding="utf-8"))
        ids = meta["sample_ids"]
        dim = int(meta["dim"])
        raw = (jp.with_suffix(".bin")).read_bytes()
        if len(raw) != len(ids) * dim * 4:
            raise RuntimeError(f"hidden 二进制大小不符: {jp}")
        h = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(len(ids), dim)
        finite_ok = torch.isfinite(h).all(dim=1).tolist()
        buckets = {}
        for i, sid in enumerate(ids):
            if not finite_ok[i]:
                continue
            r = rec_by_id.get(sid)
            if r is None:
                raise KeyError(f"niq hidden 样本 {sid} 不在 pack 中")
            buckets.setdefault(r["split"], []).append(i)
        for key, idxs in buckets.items():
            if key in out:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                recs_sub = [rec_by_id[ids[i]] for i in idxs]
                out[key].add_chunk(h[idx_t], metas_from_records(recs_sub, pack_mod))
    return out


def load_teacher_map(teacher_jsonl: Path):
    if not teacher_jsonl:
        return None
    tm = {}
    with open(teacher_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tm[r["sample_id"]] = r["teacher_probs"]
    return tm
