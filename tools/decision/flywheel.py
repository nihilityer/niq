#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据飞轮人工确认与修正工具（纯标准库，不需要 numpy/torch）。

工作方式：
- 服务端 --decision-log-dir 只写一次原始分段 seg_XXXXXX.jsonl + .bin（不可变）；
- 人工标注只往独立的 annotations.jsonl 追加一行，同一 sample_id 以最后一条为准；
- action 取值：accept（认可模型预测标签）、correct（人工指定 gold）、reject（丢弃不进训练）。
"""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

DEFAULT_DIR = os.environ.get("NIQ_FLYWHEEL_DIR", "")


def load_annotations(log_dir: Path):
    p = Path(log_dir) / "annotations.jsonl"
    out = {}
    if not p.is_file():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                    if "sample_id" in r and "action" in r:
                        out[r["sample_id"]] = r
                except json.JSONDecodeError:
                    continue
    return out


def load_records(log_dir: Path, complete_only=True):
    """读取所有完整分段记录；返回 (records列表, 原始行号元组信息忽略)。"""
    log_dir = Path(log_dir)
    recs = []
    for jp in sorted(log_dir.glob("seg_*.jsonl")):
        bp = jp.with_suffix(".bin")
        if complete_only and not bp.is_file():
            continue
        rows = []
        with open(jp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        rows.append(None)
        valid_rows = [r for r in rows if r is not None]
        if complete_only and bp.stat().st_size != len(rows) * 8192:
            # 行数与固定步长二进制字节数不一致视为未完成段跳过
            continue
        recs.extend(valid_rows)
    return recs


def validate_gold(rec, gold):
    gold = str(gold)
    qt = rec["q_type"]
    crit = json.loads(rec["criteria"]) if isinstance(rec["criteria"], str) else rec["criteria"]
    if qt == "noul":
        return gold in ("true", "false")
    if qt == "choice":
        return isinstance(crit, dict) and gold in crit
    if qt == "score":
        return gold.isdigit() and isinstance(crit, list) and 0 <= int(gold) < len(crit)
    return False


def review_status(rec, annotations):
    sid = rec["sample_id"]
    ann = annotations.get(sid)
    if not ann:
        return "pending", None
    act = ann["action"]
    if act == "reject":
        return "rejected", None
    if act == "accept":
        g = str(rec.get("pred_gold", rec.get("gold", "")))
        if validate_gold(rec, g):
            return "accepted", g
        return "pending", None
    if act == "correct":
        g = str(ann.get("gold", ""))
        if validate_gold(rec, g):
            return "corrected", g
    return "pending", None


def reviewed_items(log_dir: Path):
    """返回 (已确认修正的 [(rec, gold)] 列表, 状态统计 Counter)。"""
    anns = load_annotations(log_dir)
    stats = Counter()
    items = []
    for rec in load_records(log_dir):
        st, gold = review_status(rec, anns)
        stats[st] += 1
        if gold is not None:
            items.append((rec, gold))
    return items, stats


def cmd_list(args):
    log_dir = Path(args.dir)
    anns = load_annotations(log_dir)
    out = []
    for rec in load_records(log_dir):
        st, gold = review_status(rec, anns)
        if args.status != "all" and st != args.status:
            continue
        if args.q_type and rec.get("q_type") != args.q_type:
            continue
        if args.max_confidence is not None and float(rec.get("confidence", 1.0)) > args.max_confidence:
            continue
        out.append((float(rec.get("confidence", 1.0)), rec, st, gold))
    out.sort(key=lambda x: x[0])
    print(f"共匹配 {len(out)} 条（最多显示 {args.limit} 条，按置信度从低到高排序）：")
    for conf, rec, st, gold in out[: args.limit]:
        instr = str(rec.get("instructions", "")).replace("\n", " ")[:45]
        state = str(rec.get("state", "")).replace("\n", " ")[:45]
        print(f"{rec['sample_id']}  {rec.get('q_type',''):6s} conf={conf:.3f} pred={rec.get('pred_gold','')!s:12s} [{st}]")
        print(f"    问题: {instr} | 状态: {state}")
        if gold is not None and st == "corrected":
            print(f"    已修正为: {gold}")


def cmd_stats(args):
    items, stats = reviewed_items(args.dir)
    print("飞轮复核统计:", json.dumps(dict(stats), ensure_ascii=False))
    by_qt = Counter()
    for rec, _g in items:
        by_qt[rec.get("q_type", "?")] += 1
    print("有效可用标注按题型:", dict(by_qt), "总可用:", len(items))


def cmd_mark(args):
    log_dir = Path(args.dir)
    index = {r["sample_id"]: r for r in load_records(log_dir)}
    anns_path = log_dir / "annotations.jsonl"
    lines = []
    for sid in args.sample_ids:
        rec = index.get(sid)
        if rec is None:
            raise SystemExit(f"找不到 sample_id={sid} 的记录，未写入任何标注")
        if args.reject:
            ann = {"sample_id": sid, "action": "reject", "gold": None}
        elif args.accept:
            g = str(rec.get("pred_gold", rec.get("gold", "")))
            if not validate_gold(rec, g):
                raise SystemExit(f"{sid} 的预测标签 {g!r} 无法通过格式校验，未写入")
            ann = {"sample_id": sid, "action": "accept", "gold": g}
        else:
            if not validate_gold(rec, args.gold):
                raise SystemExit(f"{sid} 的人工标签 {args.gold!r} 不合法（须符合该题 criteria），未写入")
            ann = {"sample_id": sid, "action": "correct", "gold": str(args.gold)}
        lines.append(json.dumps(ann, ensure_ascii=False))
    with open(anns_path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
        f.flush()
    print(f"已向 {anns_path} 追加 {len(lines)} 条人工标注")


def export_rows(log_dir: Path):
    items, stats = reviewed_items(log_dir)
    out = []
    for rec, gold in items:
        r = {k: rec.get(k) for k in (
            "sample_id", "state_id", "modality", "q_type", "source", "lang",
            "state", "images", "instructions", "criteria",
        )}
        r["source"] = "Flywheel_" + str(r.get("source") or "user")
        r["gold"] = gold
        r["teacher_probs"] = None
        r["meta"] = json.dumps({"flywheel_reviewed": True}, ensure_ascii=False)
        # 按 state_id 稳定切分，保证同一上下文的题不跨集
        import hashlib
        h = int(hashlib.md5(str(r["state_id"]).encode("utf-8")).hexdigest(), 16) % 10
        r["split"] = "train" if h < 8 else "val"
        out.append(r)
    return out, stats


def cmd_export(args):
    rows, stats = export_rows(Path(args.dir))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"已导出 {len(rows)} 条已确认/修正样本到 {out_p}（按 state_id 分组划分 train/val），状态统计 {dict(stats)}")


def main():
    ap = argparse.ArgumentParser(description="SystemOne 数据飞轮人工复核工具")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="飞轮日志目录（或设环境变量 NIQ_FLYWHEEL_DIR）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="按低置信度列出待复核样本")
    pl.add_argument("--limit", type=int, default=30)
    pl.add_argument("--q-type", default=None, choices=["noul", "choice", "score"])
    pl.add_argument("--max-confidence", type=float, default=None)
    pl.add_argument("--status", default="pending", choices=["pending", "accepted", "corrected", "rejected", "all"])

    ps = sub.add_parser("stats", help="查看复核进度统计")
    ps.set_defaults(func=cmd_stats)

    pm = sub.add_parser("mark", help="对样本执行 accept / correct(gold) / reject")
    pm.add_argument("sample_ids", nargs="+")
    grp = pm.add_mutually_exclusive_group(required=True)
    grp.add_argument("--accept", action="store_true", help="认可模型预测标签")
    grp.add_argument("--gold", default=None, help="人工指定正确标签（noul 为 true/false，choice 为选项键，score 为序号）")
    grp.add_argument("--reject", action="store_true", help="标记为不进训练的样本")

    pe = sub.add_parser("export", help="导出已确认/修正样本为标准数据集 JSONL")
    pe.add_argument("--out", required=True)

    args = ap.parse_args()
    if not args.dir:
        ap.error("请通过 --dir 或环境变量 NIQ_FLYWHEEL_DIR 指定飞轮目录")
    if args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "stats":
        cmd_stats(args)
    elif args.cmd == "mark":
        cmd_mark(args)
    elif args.cmd == "export":
        cmd_export(args)


if __name__ == "__main__":
    main()
