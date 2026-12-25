#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SystemOne 决策训练公共辅助：模板加载、乱序、标签编码与纯 Python 温度拟合。

模板与标签唯一真源是数据集包内的 prompts_and_labels.py，本文件只做包装与工具函数。
"""
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path


def load_pack_module(pack_dir):
    """加载数据集包内的 prompts_and_labels.py 模块。"""
    p = Path(pack_dir).resolve() / "prompts_and_labels.py"
    if not p.is_file():
        raise FileNotFoundError(f"数据集包缺少模板文件: {p}")
    spec = importlib.util.spec_from_file_location("pack_prompts_and_labels", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_criteria(rec):
    c = rec["criteria"]
    return json.loads(c) if isinstance(c, str) else c


def shuffled_choice_record(rec, rng: random.Random):
    """按 prompts_and_labels.target_distribution 的同一规则打乱 choice 选项顺序。"""
    if rec["q_type"] != "choice":
        raise ValueError("只允许打乱 choice 记录")
    items = list(parse_criteria(rec).items())
    rng.shuffle(items)
    out = dict(rec)
    out["criteria"] = json.dumps(dict(items), ensure_ascii=False)
    return out


def record_meta_summary(rec, pack_mod):
    """提取训练样本元信息：题型、激活槽、金标槽、one-hot 目标等。"""
    num_slots = 64
    slots = pack_mod.active_slots(rec)
    gold_global = pack_mod.gold_slot_index(rec)
    # active_slots 在本数据集中均为 0..K-1 的递增序列（noul 为 [0,1]）
    if list(slots) != list(range(len(slots))):
        raise ValueError(f"非连续激活槽位不受支持: {slots}")
    gold_pos = int(gold_global)
    crit = parse_criteria(rec)
    n_opts = len(crit)
    is_abstain = (rec["q_type"] == "choice") and ("__abstain__" in crit)
    return {
        "num_slots": num_slots,
        "active_slots": [int(s) for s in slots],
        "gold_pos": gold_pos,
        "num_options": n_opts,
        "is_abstain": bool(is_abstain),
    }


def soft_target_from_teacher(rec, pack_mod, slots):
    """返回激活槽顺序上的教师归一化分布；无教师时返回 None。"""
    tp_raw = rec.get("teacher_probs")
    if not tp_raw:
        return None
    tp = json.loads(tp_raw) if isinstance(tp_raw, str) else tp_raw
    q_type = rec["q_type"]
    if q_type == "noul":
        pt = float(tp.get("true", tp.get("1", 0.5)))
        raw = [1.0 - pt, pt]
    elif q_type == "score":
        crit = parse_criteria(rec)
        raw = [float(tp.get(str(i), 0.0)) for i in range(len(crit))]
    else:
        crit = parse_criteria(rec)
        raw = [float(tp.get(k, 0.0)) for k in crit.keys()]
    s = sum(raw)
    if s <= 1e-9 or any(v < 0 or not math.isfinite(v) for v in raw):
        return None
    return [v / s for v in raw]


def label_token_groups(tokenizer, labels):
    """为每个答案标签找出所有单 token 的 token_id 候选（含前导空格变体）。"""
    groups = []
    for lab in labels:
        ids = set()
        for text in (lab, " " + lab, "\n" + lab):
            enc = tokenizer.encode(text, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(int(enc[0]))
        if not ids:
            raise ValueError(f"标签 {lab!r} 找不到单 token 编码")
        groups.append(sorted(ids))
    return groups


def logsumexp_to_probs(logit_rows):
    """把每行一组标量的 logsumexp 结果转成概率分布列表。"""
    out = []
    for lses in logit_rows:
        m = max(lses)
        exps = [math.exp(v - m) for v in lses]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def softmax_py(logits, t=1.0):
    m = max(x / t for x in logits)
    exps = [math.exp(x / t - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def cross_entropy_py(logits_list, gold_indices, t=1.0):
    tot = 0.0
    for lg, g in zip(logits_list, gold_indices):
        p = softmax_py(lg, t)
        tot -= math.log(max(p[g], 1e-12))
    return tot / max(len(logits_list), 1)


def ece_py(logits_list, gold_indices, t=1.0, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for lg, g in zip(logits_list, gold_indices):
        p = softmax_py(lg, t)
        mx = max(p)
        pred = p.index(mx)
        b = min(int(mx * n_bins), n_bins - 1)
        bins[b].append((mx, 1.0 if pred == g else 0.0))
    n = max(len(logits_list), 1)
    e = 0.0
    for b in bins:
        if not b:
            continue
        ac = sum(x[0] for x in b) / len(b)
        ap = sum(x[1] for x in b) / len(b)
        e += (len(b) / n) * abs(ac - ap)
    return e


def fit_temperatures_py(by_type_logits, by_type_gold, lo=0.05, hi=20.0):
    """按题型在 log(T) 上做黄金分割搜索最小化硬标签交叉熵。"""
    gr = (math.sqrt(5) - 1) / 2

    def search(f, a, b, tol=1e-4):
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        while abs(b - a) > tol:
            if f(c) < f(d):
                b = d
            else:
                a = c
            c = b - gr * (b - a)
            d = a + gr * (b - a)
        x = (b + a) / 2
        return math.exp(x)

    temps = {}
    stats = {}
    for qt in ("noul", "choice", "score"):
        lgs = by_type_logits.get(qt, [])
        gs = by_type_gold.get(qt, [])
        if not lgs:
            temps[qt] = 1.0
            continue
        best_t = search(lambda lt: cross_entropy_py(lgs, gs, math.exp(lt)), math.log(lo), math.log(hi))
        ce0 = cross_entropy_py(lgs, gs, 1.0)
        ce1 = cross_entropy_py(lgs, gs, best_t)
        e0 = ece_py(lgs, gs, 1.0)
        e1 = ece_py(lgs, gs, best_t)
        temps[qt] = round(best_t, 4)
        stats[qt] = {"n": len(lgs), "T": round(best_t, 6), "ce_before": ce0, "ce_after": ce1, "ece_before": e0, "ece_after": e1}
    return temps, stats


def parse_cache_dirs(raw):
    """解析缓存目录参数：支持 list/单字符串、重复 --cache 或逗号分隔（兼容路径本身含逗号）。"""
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out = []
    for it in items:
        if it is None:
            continue
        s0 = str(it).strip()
        if not s0:
            continue
        p = Path(s0)
        if p.is_dir() or "," not in s0:
            out.append(p)
        else:
            for part in s0.split(","):
                part = part.strip()
                if part:
                    out.append(Path(part))
    return out


def h16_str(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]
