#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用本地官方 Qwen4-35B-A3B（Apache-2.0）为训练集生成软标签（不调用任何外部商业 API）。

教师用对话模板 + 非思考模式直接回答选项字母 / Yes|No / 数字等级，
取答案位置 next-token logits 在候选单 token 上的边缘概率。
仅对 train 切分导出软标签；val 仅做小样本准确率探针（不写入训练标签）。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompting
from model_loader import (
    collate_hf_features,
    forward_last_hidden,
    load_frozen_model,
    load_processor_and_tokenizer,
    prepare_features_parallel,
)

LETTERS = [chr(ord("A") + i) for i in range(26)]


def load_jsonl(path):
    p = Path(path)
    if not p.is_file():
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def teacher_text_for_record(pack_mod, rec):
    q_type = rec["q_type"]
    crit = prompting.parse_criteria(rec)
    state_txt = rec.get("state") or ""
    parts = []
    if state_txt:
        parts.append(f"背景/状态：\n{state_txt}")
    parts.append(f"问题：{rec['instructions']}")
    if q_type == "noul":
        desc_t = crit.get("true", "Yes")
        desc_f = crit.get("false", "No")
        parts.append(f"A（Yes / 成立）: {desc_t}\nB（No / 不成立）: {desc_f}")
        parts.append("请判断该陈述/问题是否成立。只输出 Yes 或 No，不要输出任何解释。")
        labels = ["Yes", "No"]
    elif q_type == "choice":
        opts = []
        for i, (_k, desc) in enumerate(list(crit.items())[:26]):
            d = desc if isinstance(desc, str) else json.dumps(desc, ensure_ascii=False)
            opts.append(f"{LETTERS[i]}. {d}")
        parts.append("选项：\n" + "\n".join(opts))
        parts.append("请选择最合适的选项。只输出一个选项字母（如 A），不要输出任何解释。")
        labels = LETTERS[:len(opts)]
    else:
        lv = []
        for i, desc in enumerate(crit):
            d = desc if isinstance(desc, str) else json.dumps(desc, ensure_ascii=False)
            lv.append(f"{i}. {d}")
        parts.append("等级：\n" + "\n".join(lv))
        parts.append("请为该状态选择最符合的等级编号。只输出一个数字（如 0），不要输出任何解释。")
        labels = [str(i) for i in range(len(crit))]
    return "\n\n".join(parts), labels


def render_teacher_prompt(tok, user_text, n_images):
    parts = []
    for _ in range(n_images):
        parts.append({"type": "image"})
    parts.append({"type": "text", "text": user_text})
    msgs = [{"role": "user", "content": parts}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_pils(rec, pack_dir):
    from PIL import Image
    ims = []
    for rel in rec.get("images") or []:
        p = Path(pack_dir) / rel
        with Image.open(p) as im:
            ims.append(im.convert("RGB"))
    return ims


def run_teacher_pass(model, backbone, lm_head, proc, tok, pad_id, records, pack_dir, pack_mod, args):
    labels_per = []
    prompts = []
    pils = []
    for rec in records:
        utext, labels = teacher_text_for_record(pack_mod, rec)
        rendered = render_teacher_prompt(tok, utext, len(rec.get("images") or []))
        prompts.append(rendered)
        pils.append(load_pils(rec, pack_dir))
        labels_per.append(labels)

    # 并行 CPU 预处理分块进行，GPU 逐批消费
    chunk_cpu = max(32, args.batch_size * 8)
    groups_per = [prompting.label_token_groups(tok, ls) for ls in labels_per]

    teacher_out = []
    t0 = time.time()
    done_cnt = 0
    for c0 in range(0, len(records), chunk_cpu):
        sub_prompts = prompts[c0:c0 + chunk_cpu]
        sub_pils = pils[c0:c0 + chunk_cpu]
        feats = prepare_features_parallel(proc, sub_prompts, sub_pils, max_workers=args.cpu_workers)
        for b0 in range(0, len(feats), args.batch_size):
            bf = feats[b0:b0 + args.batch_size]
            batch = collate_hf_features(bf, pad_id, device="cuda:0")
            with torch.inference_mode():
                h_last = forward_last_hidden(backbone, batch)
                lg = lm_head(h_last.to(next(lm_head.parameters()).dtype)).float()

            # 抽一条贪心首 token 用于日志核查
            if done_cnt == 0:
                next_ids = lg[0].argmax().item()
                print(f"[self_distill] 首样本贪心首 token={next_ids} repr={tok.decode([next_ids])!r}", flush=True)

            for j in range(len(bf)):
                rec = records[c0 + b0 + j]
                groups = groups_per[c0 + b0 + j]
                opt_lse = []
                for ids in groups:
                    vals = lg[j, ids]
                    opt_lse.append(float(torch.logsumexp(vals, dim=-1).item()))
                lse_t = [v / args.t_teacher for v in opt_lse]
                m = max(lse_t)
                exps = [math.exp(v - m) for v in lse_t]
                ssum = sum(exps)
                probs = [e / ssum for e in exps]
                teacher_out.append((rec, probs, labels_per[c0 + b0 + j]))
            done_cnt += len(bf)
            if done_cnt % 256 < args.batch_size or done_cnt == len(records):
                dt = max(time.time() - t0, 1e-6)
                print(f"[self_distill] 进度 {done_cnt}/{len(records)} 速度={done_cnt/dt:.1f} 条/s", flush=True)
    return teacher_out


def probs_to_teacher_probs_json(rec, probs, labels):
    qt = rec["q_type"]
    if qt == "noul":
        # labels 为 Yes/No -> {"true": p_yes, "false": p_no}
        tp = {"true": probs[0], "false": probs[1]}
    elif qt == "choice":
        crit = prompting.parse_criteria(rec)
        keys = list(crit.keys())
        if len(keys) != len(probs):
            # >26 选项截断了候选，不生成软标签
            return None
        tp = {k: round(p, 6) for k, p in zip(keys, probs)}
    else:
        tp = {str(i): round(p, 6) for i, p in enumerate(probs)}
    # 归一化并消除四舍五入误差
    s = sum(tp.values())
    tp = {k: v / s for k, v in tp.items()}
    return json.dumps(tp, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True, help="教师标签 JSONL 输出路径（仅 train）")
    ap.add_argument("--max-samples", type=int, default=0, help="0 表示全部 train")
    ap.add_argument("--val-probe", type=int, default=600, help="在 val 上抽样评估教师准确率的条数（不写标签）")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--t-teacher", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pack_dir = Path(args.pack).resolve()
    pack_mod = prompting.load_pack_module(pack_dir)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in open(pack_dir / "data" / "train.jsonl", encoding="utf-8") if l.strip()]
    import random
    rng = random.Random(args.seed)
    # 跳过选项数 > 26 的样本（字母标签候选仅 26 个）
    train_rows = [r for r in train_rows if not (r["q_type"] == "choice" and len(prompting.parse_criteria(r)) > 26)]
    rng.shuffle(train_rows)
    if args.max_samples > 0:
        train_rows = train_rows[: args.max_samples]

    done_ids = {r["sample_id"] for r in load_jsonl(out_path)}
    todo = [r for r in train_rows if r["sample_id"] not in done_ids]
    print(f"[self_distill] train 目标 {len(train_rows)}，已完成 {len(done_ids & {r['sample_id'] for r in train_rows})}，本次待跑 {len(todo)}", flush=True)

    model, backbone, lm_head, info = load_frozen_model(args.model_dir)
    proc, tok, compat_tok = load_processor_and_tokenizer(args.model_dir)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    pad_id = int(pad_id)

    # 先做 val 探针评估教师质量
    if args.val_probe > 0:
        val_rows = [json.loads(l) for l in open(pack_dir / "data" / "val.jsonl", encoding="utf-8") if l.strip()]
        val_rows = [r for r in val_rows if not (r["q_type"] == "choice" and len(prompting.parse_criteria(r)) > 26)]
        rng.shuffle(val_rows)
        probe = val_rows[: args.val_probe]
        p_out = run_teacher_pass(model, backbone, lm_head, proc, tok, pad_id, probe, pack_dir, pack_mod, args)
        hit = 0
        n_v = 0
        by_qt = {}
        for r, probs, _ls in p_out:
            gi = pack_mod.gold_slot_index(r)
            pred = max(range(len(probs)), key=lambda i: probs[i])
            ok = 1 if pred == gi else 0
            hit += ok
            n_v += 1
            st = by_qt.setdefault(r["q_type"], [0, 0])
            st[0] += ok
            st[1] += 1
        acc = hit / max(n_v, 1)
        print(f"[self_distill] val 教师探针准确率: {acc:.4f} ({hit}/{n_v}) 分题型={ {k: round(v[0]/v[1],4) for k,v in by_qt.items()} }", flush=True)

    written = 0
    with open(out_path, "a", encoding="utf-8") as wf:
        for b0 in range(0, len(todo), args.batch_size * 4):
            sub = todo[b0:b0 + args.batch_size * 4]
            out_rows = run_teacher_pass(model, backbone, lm_head, proc, tok, pad_id, sub, pack_dir, pack_mod, args)
            for r, probs, labels in out_rows:
                tpj = probs_to_teacher_probs_json(r, probs, labels)
                if tpj is None:
                    continue
                line = json.dumps({"sample_id": r["sample_id"], "teacher_probs": tpj}, ensure_ascii=False)
                wf.write(line + "\n")
                written += 1
            wf.flush()
    print(f"[self_distill] 本次新增写出软标签 {written} 条 -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
