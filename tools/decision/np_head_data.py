#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯 numpy 数据加载与 safetensors(BF16) 读写（离线训头无需 torch）。"""
import json
import struct
from pathlib import Path

import numpy as np

QT_NAMES = ("noul", "choice", "score")
QT_TO_ID = {q: i for i, q in enumerate(QT_NAMES)}


def read_safetensors_bf16(path: Path):
    raw = Path(path).read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if v.get("dtype") != "BF16":
            raise ValueError(f"张量 {k} 非 BF16: {v.get('dtype')}")
        s0, s1 = v["data_offsets"]
        buf = raw[base + s0:base + s1]
        u16 = np.frombuffer(buf, dtype="<u2")
        arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        out[k] = arr.reshape(v["shape"]).copy()
    return out


def write_safetensors_bf16(path: Path, arrays: dict):
    import os

    hdr = {}
    blobs = []
    offset = 0
    for name, arr in arrays.items():
        arr = np.asarray(arr, dtype=np.float32)
        u = arr.view(np.uint32)
        rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        u16 = rounded.astype("<u2")
        raw = u16.tobytes()
        hdr[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hjson = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hjson += b" " * ((8 - (len(hjson) % 8)) % 8)
    target = Path(path)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, target)


class NpSplit:
    def __init__(self):
        self.X = None
        self.k = None
        self.gold = None
        self.qt = None
        self.is_abstain = None
        self.sample_ids = []
        self.sources = []
        self.soft_y = None
        self.has_teacher = None

    def add_chunk(self, X: np.ndarray, metas: list):
        n = X.shape[0]
        if n == 0:
            return
        xf = np.asarray(X, dtype=np.float32)
        ks = np.array([len(m["active_slots"]) for m in metas], dtype=np.int32)
        for m in metas:
            if list(m["active_slots"]) != list(range(len(m["active_slots"]))):
                raise ValueError(f"非连续激活槽位: {m['active_slots']}")
            gp = int(m["gold_pos"])
            if gp < 0 or gp >= len(m["active_slots"]):
                raise ValueError("gold_pos 越界")
        for attr, val in (
            ("X", xf),
            ("k", ks),
            ("gold", np.array([int(m["gold_pos"]) for m in metas], dtype=np.int32)),
            ("qt", np.array([QT_TO_ID[m["q_type"]] for m in metas], dtype=np.int32)),
            ("is_abstain", np.array([bool(m.get("is_abstain", False)) for m in metas], dtype=bool)),
        ):
            cur = getattr(self, attr)
            setattr(self, attr, val if cur is None else np.concatenate([cur, val], axis=0))
        self.sample_ids.extend(m["sample_id"] for m in metas)
        self.sources.extend(m["source"] for m in metas)

    def __len__(self):
        return len(self.sample_ids)

    def take(self, idx: np.ndarray):
        s = NpSplit()
        s.X = self.X[idx]
        s.k = self.k[idx]
        s.gold = self.gold[idx]
        s.qt = self.qt[idx]
        s.is_abstain = self.is_abstain[idx]
        s.sample_ids = [self.sample_ids[int(i)] for i in idx]
        s.sources = [self.sources[int(i)] for i in idx]
        if self.soft_y is not None:
            s.soft_y = self.soft_y[idx]
        if self.has_teacher is not None:
            s.has_teacher = self.has_teacher[idx]
        return s


    def extend_from(self, other):
        """在原地拼接另一份 NpSplit（软标签需之后统一 attach）。"""
        for attr in ("X", "k", "gold", "qt", "is_abstain"):
            v = getattr(other, attr)
            cur = getattr(self, attr)
            if v is None or (hasattr(v, "shape") and v.shape[0] == 0):
                continue
            setattr(self, attr, v if cur is None else np.concatenate([cur, v], axis=0))
        self.sample_ids.extend(other.sample_ids)
        self.sources.extend(other.sources)
        self.soft_y = None
        self.has_teacher = None

def metas_from_record(r: dict, pack_mod):
    slots = pack_mod.active_slots(r)
    c_obj = pack_mod.parse_criteria(r)
    return {
        "sample_id": r["sample_id"],
        "q_type": r["q_type"],
        "source": r["source"],
        "active_slots": [int(s) for s in slots],
        "gold_pos": pack_mod.gold_slot_index(r),
        "is_abstain": isinstance(c_obj, dict) and "__abstain__" in c_obj,
    }


def load_pack_records(pack_dir: Path):
    rec_by_id = {}
    pack_dir = Path(pack_dir)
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


def load_niq_shards(cache_dirs, rec_by_id, pack_mod):
    out = {k: NpSplit() for k in ("train", "val", "calibration", "test")}
    seen_ids = set()
    total_shards = 0
    dropped_nonfinite = []
    for d in cache_dirs:
        d = Path(str(d).strip())
        for jp in sorted(d.glob("shard_*.json")):
            bp = jp.with_suffix(".bin")
            if not bp.is_file():
                continue
            meta = json.loads(jp.read_text(encoding="utf-8"))
            raw = bp.read_bytes()
            dim = int(meta["dim"])
            if len(raw) != len(meta["sample_ids"]) * dim * 4:
                raise ValueError(f"hidden 二进制字节数不符: {bp}")
            X_all = np.frombuffer(raw, dtype="<f4").reshape(len(meta["sample_ids"]), dim)
            buckets = {}
            for row_i, sid in enumerate(meta["sample_ids"]):
                if sid in seen_ids or sid not in rec_by_id:
                    continue
                if not bool(np.isfinite(X_all[row_i]).all()):
                    dropped_nonfinite.append(sid)
                    seen_ids.add(sid)
                    continue
                r = rec_by_id[sid]
                sp = r["split"]
                if sp not in out:
                    continue
                seen_ids.add(sid)
                buckets.setdefault(sp, []).append((row_i, sid))
            for sp, pairs in buckets.items():
                idxs = [p[0] for p in pairs]
                recs_sub = [rec_by_id[p[1]] for p in pairs]
                metas = [metas_from_record(r, pack_mod) for r in recs_sub]
                out[sp].add_chunk(X_all[idxs], metas)
            total_shards += 1
    out["_meta"] = {
        "loaded_shards": total_shards,
        "unique_samples": len(seen_ids),
        "dropped_nonfinite_count": len(dropped_nonfinite),
        "dropped_nonfinite_sample_ids": dropped_nonfinite,
    }
    return out


def attach_soft_targets(ds: NpSplit, rec_by_id, teacher_map, pack_mod, num_slots):
    n = len(ds)
    hard = np.zeros((n, num_slots), dtype=np.float32)
    for i in range(n):
        hard[i, int(ds.gold[i])] = 1.0
    soft = hard.copy()
    has_t = np.zeros(n, dtype=bool)
    for i, sid in enumerate(ds.sample_ids):
        tp = teacher_map.get(sid) if teacher_map else None
        if tp is None or sid not in rec_by_id:
            continue
        rec = dict(rec_by_id[sid])
        rec["teacher_probs"] = tp
        try:
            probs, slots = pack_mod.target_distribution(rec, num_slots=num_slots)
        except Exception:
            continue
        if len(slots) == int(ds.k[i]) and sum(probs) > 0.5:
            soft[i] = np.array(probs, dtype=np.float32)
            has_t[i] = True
    ds.soft_y = soft
    ds.has_teacher = has_t


def load_teacher_map(path):
    if not path:
        return None
    tm = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tm[r["sample_id"]] = r["teacher_probs"]
    return tm
