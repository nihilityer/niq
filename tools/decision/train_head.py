#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练/微调线性决策头，拟合温度并在冻结 test 集上评估；也支持已有头纯迁移评估。"""
import argparse
import json
import os
import time
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompting
from head_data import (
    QT_NAMES, attach_soft_targets, load_niq_cache, load_pack_records,
    load_server_cache, load_teacher_map,
)


def build_model(hidden_dim, num_slots, device):
    m = nn.Linear(hidden_dim, num_slots, device=device)
    with torch.no_grad():
        nn.init.normal_(m.weight, mean=0.0, std=0.01)
        m.bias.zero_()
    return m


@torch.inference_mode()
def compute_raw_logits(model, ds, num_slots, batch_size=4096):
    model.eval()
    outs = []
    n = ds.h.shape[0]
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        ks = ds.k_counts[sl]
        mask = torch.arange(num_slots, device=ds.h.device).unsqueeze(0) < ks.unsqueeze(1)
        z = model(ds.h[sl]).masked_fill(~mask, -1e4)
        outs.append(z.float().cpu())
    return torch.cat(outs, dim=0)


def hard_ce_by_type(z_cpu, ds):
    losses = {}
    for qt_id, qt in enumerate(QT_NAMES):
        sel = torch.nonzero(ds.qt_id.cpu() == qt_id, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        zp = z_cpu[sel]
        gp = ds.gold_pos.cpu()[sel]
        lp = F.log_softmax(zp, dim=-1)
        nll = -lp[torch.arange(sel.numel()), gp]
        losses[qt] = float(nll.mean().item())
    return losses


@torch.inference_mode()
def val_macro_ce(model, val_ds, num_slots):
    losses = hard_ce_by_type(compute_raw_logits(model, val_ds, num_slots), val_ds)
    if not losses:
        return 1e9
    return sum(losses.values()) / len(losses)


def train_one_config(train_ds, val_ds, num_slots, args, lam, lr, wd, w_rps, device):
    hidden_dim = train_ds.h.shape[1]
    model = build_model(hidden_dim, num_slots, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    n_train = train_ds.h.shape[0]
    best_metric = float("inf")
    best_state = None
    best_epoch = -1
    bad_epochs = 0

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for b0 in range(0, n_train, args.batch_size):
            idx = perm[b0:b0 + args.batch_size]
            x, mask, yh, ys, has_t = train_ds.select_tensors(idx, num_slots)
            y = torch.where(has_t.unsqueeze(1), lam * ys + (1.0 - lam) * yh, yh)
            y = y * mask.float()
            y = y / y.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            z = model(x).masked_fill(~mask, -1e4)
            logp = F.log_softmax(z, dim=-1)
            loss = -(y * logp).sum(dim=-1).mean()

            if w_rps > 0:
                sc_mask = (train_ds.qt_id[idx] == 2)
                if bool(sc_mask.any().item()):
                    p = logp.exp()
                    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    rps = ((p.cumsum(-1) - y.cumsum(-1)) ** 2).sum(dim=-1)
                    loss = loss + w_rps * rps[sc_mask].mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        vm = val_macro_ce(model, val_ds, num_slots)
        if vm < best_metric - 1e-5:
            best_metric = vm
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"val_macro_hard_ce": best_metric, "best_epoch": best_epoch}


def fit_temperatures_from_logits(z_cpu, ds):
    by_type_logits = {q: [] for q in QT_NAMES}
    by_type_gold = {q: [] for q in QT_NAMES}
    qt_cpu = ds.qt_id.cpu()
    gp_cpu = ds.gold_pos.cpu()
    for i in range(z_cpu.shape[0]):
        q = QT_NAMES[int(qt_cpu[i].item())]
        k = int(ds.k_counts[i].item())
        by_type_logits[q].append([float(v) for v in z_cpu[i, :k].tolist()])
        by_type_gold[q].append(int(gp_cpu[i].item()))
    return prompting.fit_temperatures_py(by_type_logits, by_type_gold)


@torch.inference_mode()
def eval_ds(model, ds, num_slots, temps, batch_size=4096):
    model.eval()
    n = ds.h.shape[0]

    all_p_raw = []
    all_p_cal = []
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        ks = ds.k_counts[sl]
        mask = torch.arange(num_slots, device=ds.h.device).unsqueeze(0) < ks.unsqueeze(1)
        z = model(ds.h[sl]).float().masked_fill(~mask, -1e4)
        t_row = torch.tensor([temps[q] for q in QT_NAMES], device=ds.h.device).float()[ds.qt_id[sl]].unsqueeze(1)
        p_raw = F.softmax(z, dim=-1)
        p_cal = F.softmax(z / t_row, dim=-1)
        all_p_raw.append(p_raw.cpu())
        all_p_cal.append(p_cal.cpu())
    p_raw = torch.cat(all_p_raw, dim=0)
    p_cal = torch.cat(all_p_cal, dim=0)

    gp = ds.gold_pos.cpu()
    qt = ds.qt_id.cpu()
    ab = ds.is_abstain.cpu()
    rows = torch.arange(n)
    top_raw = p_raw.argmax(dim=-1)
    top_cal = p_cal.argmax(dim=-1)

    def ece(probs):
        conf, _ = probs.max(dim=-1)
        correct = (probs.argmax(dim=-1) == gp).float()
        tot = 0.0
        for b in range(10):
            lo = b / 10.0
            hi = (b + 1) / 10.0
            sel = ((conf >= lo) & (conf < hi)) if b < 9 else ((conf >= lo) & (conf <= hi))
            cnt = int(sel.sum().item())
            if cnt > 0:
                tot += (cnt / n) * abs(float(conf[sel].mean()) - float(correct[sel].mean()))
        return tot

    nll_r = -torch.log(p_raw[rows, gp].clamp_min(1e-12))
    nll_c = -torch.log(p_cal[rows, gp].clamp_min(1e-12))

    out = {
        "n": n,
        "top1_acc_raw": float((top_raw == gp).float().mean().item()),
        "top1_acc_cal": float((top_cal == gp).float().mean().item()),
        "gold_ce_raw": float(nll_r.mean().item()),
        "gold_ce_cal": float(nll_c.mean().item()),
        "ece_raw": ece(p_raw),
        "ece_cal": ece(p_cal),
        "abstain_rows": int(ab.sum().item()),
        "abstain_hit_rate": float((top_cal[ab] == gp[ab]).float().mean().item()) if bool(ab.any()) else None,
    }
    by_type = {}
    for qid, q in enumerate(QT_NAMES):
        sel = qt == qid
        if not bool(sel.any()):
            continue
        d = {
            "n": int(sel.sum().item()),
            "top1_acc_cal": float((top_cal[sel] == gp[sel]).float().mean().item()),
            "gold_ce_cal": float(nll_c[sel].mean().item()),
        }
        if q == "score":
            exp_pos = (p_cal[sel] * torch.arange(num_slots).float().unsqueeze(0)).sum(dim=-1)
            d["score_mae_cal"] = float((exp_pos - gp[sel].float()).abs().mean().item())
        by_type[q] = d
    out["by_type"] = by_type

    per_source = {}
    sources = sorted(set(ds.sources))
    for s in sources:
        idxs = [i for i, v in enumerate(ds.sources) if v == s]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        per_source[s] = {
            "n": len(idxs),
            "top1_acc_cal": float((top_cal[idx_t] == gp[idx_t]).float().mean().item()),
            "gold_ce_cal": float(nll_c[idx_t].mean().item()),
        }
    out["by_source"] = per_source
    return out


def export_head(out_head: Path, model, temps, args, num_slots, hidden_dim):
    out_head.mkdir(parents=True, exist_ok=True)
    w = model.weight.detach().cpu().to(torch.bfloat16).contiguous()
    b = model.bias.detach().cpu().to(torch.bfloat16).contiguous()
    save_file({"weight": w, "bias": b}, str(out_head / "head.safetensors"))
    cfg = {
        "format_version": 1,
        "num_slots": num_slots,
        "hidden_size": hidden_dim,
        "temperatures": {
            "noul": float(temps["noul"]),
            "choice": float(temps["choice"]),
            "score": float(temps["score"]),
        },
        "model_fingerprint": args.model_fingerprint,
        "base_model": args.base_model,
    }
    tmp = out_head / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_head / "config.json")


def load_existing_head(head_dir: Path, device):
    head_dir = Path(head_dir)
    cfg = json.loads((head_dir / "config.json").read_text(encoding="utf-8"))
    st = load_file(str(head_dir / "head.safetensors"))
    w = st["weight"].float()
    b = st["bias"].float()
    num_slots, hidden_dim = int(w.shape[0]), int(w.shape[1])
    m = nn.Linear(hidden_dim, num_slots, device=device)
    with torch.no_grad():
        m.weight.copy_(w.to(device))
        m.bias.copy_(b.to(device))
    return m, cfg["temperatures"], num_slots, hidden_dim


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache-root", help="服务器 safetensors 缓存根目录")
    src.add_argument("--niq-cache", help="本机 niq decision --dump-hidden 输出目录")
    ap.add_argument("--pack", required=True, help="数据集 pack 目录（提供标签与记录）")
    ap.add_argument("--teacher-jsonl", default=None, help="self_distill.py 产出的 train 教师标签 JSONL")
    ap.add_argument("--out-head", default=None, help="训练后导出的头目录")
    ap.add_argument("--eval-only-head", default=None, help="只评估已有头目录（跳过训练与温度拟合）")
    ap.add_argument("--num-slots", type=int, default=64)
    ap.add_argument("--model-fingerprint", default="", help="绑定 niq 模型指纹（空字符串表示不绑定）")
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lrs", default="0.003,0.01")
    ap.add_argument("--wds", default="0.01")
    ap.add_argument("--lambdas", default="0.0,0.3,0.5,0.7")
    ap.add_argument("--w-rps", default="0.0,0.5")
    ap.add_argument("--report-dir", default=None)
    args = ap.parse_args()

    if not args.eval_only_head and not args.out_head:
        raise SystemExit("训练模式必须指定 --out-head")

    pack_mod = prompting.load_pack_module(args.pack)
    rec_by_id = load_pack_records(args.pack)
    if args.cache_root:
        sets = load_server_cache(Path(args.cache_root), pack_mod)
    else:
        sets = load_niq_cache(Path(args.niq_cache), rec_by_id, pack_mod)

    tm = load_teacher_map(Path(args.teacher_jsonl)) if args.teacher_jsonl else None
    train_ds = sets["train"]
    attach_soft_targets(train_ds, rec_by_id, tm, pack_mod, args.num_slots)
    print(
        f"[train_head] 样本数 train={len(train_ds.sample_ids)}（含教师标签 {int(train_ds.has_teacher.sum().item()) if train_ds.has_teacher is not None else 0}）"
        f" val={len(sets['val'].sample_ids)} cal={len(sets['calibration'].sample_ids)} test={len(sets['test'].sample_ids)}",
        flush=True,
    )

    device = torch.device(args.device)
    for ds in sets.values():
        if len(ds.sample_ids) > 0:
            ds.to(device)

    num_slots = args.num_slots
    report = {"args": {k: str(v) for k, v in vars(args).items()}}

    if args.eval_only_head:
        model, temps, ns_loaded, hid_loaded = load_existing_head(Path(args.eval_only_head), device)
        num_slots = ns_loaded
        report["eval_only_head"] = args.eval_only_head
        report["temperatures"] = temps
    else:
        lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
        wds = [float(x) for x in args.wds.split(",") if x.strip()]
        lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
        if train_ds.has_teacher is None or not bool(train_ds.has_teacher.any().item()):
            lambdas = [0.0]
        w_rps_list = [float(x) for x in args.w_rps.split(",") if x.strip()]

        val_ds = sets["val"] if len(sets["val"].sample_ids) > 0 else sets["calibration"]
        grid_results = []
        best_overall = None
        best_cfg = None
        best_model = None
        for lam in lambdas:
            for lr in lrs:
                for wd in wds:
                    for w_rps in w_rps_list:
                        t0 = time.time()
                        model, info = train_one_config(train_ds, val_ds, num_slots, args, lam, lr, wd, w_rps, device)
                        entry = {"lambda": lam, "lr": lr, "weight_decay": wd, "w_rps": w_rps, **info}
                        grid_results.append(entry)
                        entry["seconds"] = round(time.time() - t0, 2)
                        print(f"[train_head] 网格结果 {entry}", flush=True)
                        if best_overall is None or info["val_macro_hard_ce"] < best_overall:
                            best_overall = info["val_macro_hard_ce"]
                            best_cfg = entry
                            best_model = model

        model = best_model
        report["best_config"] = best_cfg
        report["grid_results"] = grid_results

        cal_ds = sets["calibration"] if len(sets["calibration"].sample_ids) > 0 else val_ds
        cal_logits = compute_raw_logits(model, cal_ds, num_slots)
        temps, fit_stats = fit_temperatures_from_logits(cal_logits, cal_ds)
        report["temperature_fit"] = fit_stats
        report["temperatures"] = temps
        hidden_dim = model.weight.shape[1]
        export_head(Path(args.out_head), model, temps, args, num_slots, hidden_dim)

    # 冻结 test 盲测评估（eval-only 模式同时报告 cal/val 诊断）
    for split_name in ("calibration", "test"):
        ds = sets.get(split_name)
        if ds is not None and len(ds.sample_ids) > 0:
            report[f"metrics_{split_name}"] = eval_ds(model, ds, num_slots, temps)
    val_ds = sets["val"]
    if len(val_ds.sample_ids) > 0:
        report["metrics_val"] = eval_ds(model, val_ds, num_slots, temps)

    out_head = Path(args.out_head) if args.out_head else Path(args.eval_only_head)
    rep_dir = Path(args.report_dir) if args.report_dir else out_head.parent
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_name = "report.json" if not args.eval_only_head else f"eval_only_{out_head.name}_report.json"
    (rep_dir / rep_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (rep_dir / "temperatures.json").write_text(json.dumps(report["temperatures"], indent=2), encoding="utf-8")

    brief = {
        "temperatures": report["temperatures"],
        "test": {k: v for k, v in report.get("metrics_test", {}).items() if k not in ("by_source",)},
    }
    print("[train_head] 完成摘要:\n" + json.dumps(brief, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
