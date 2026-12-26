#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯 numpy 离线线性决策头训练（CPU BLAS 即可，无需 torch）。

训练 64 槽线性头：masked CE/KL（可混教师软标签）+ score RPS 序数损失，AdamW + 余弦学习率，
按 val 选超参与早停，在 calibration 上拟合三题型温度 T，最后在冻结 test 上做一次盲测评估。
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompting
from np_head_data import (
    QT_NAMES, attach_soft_targets, load_niq_shards, load_pack_records,
    load_teacher_map, read_safetensors_bf16, write_safetensors_bf16,
)


def softmax_masked(Z: np.ndarray, mask: np.ndarray, temps: np.ndarray | None = None) -> np.ndarray:
    Zm = Z / temps[:, None] if temps is not None else Z
    Zm = np.where(mask, Zm, -1e4).astype(np.float64)
    m = Zm.max(axis=1, keepdims=True)
    e = np.exp(Zm - m)
    return e / e.sum(axis=1, keepdims=True)


def make_mask(ks: np.ndarray, num_slots: int) -> np.ndarray:
    return np.arange(num_slots)[None, :] < ks[:, None]


def loss_and_grad(W, b, X, mask, Y, is_score, w_rps):
    """返回 (loss, dW, db)，已按批大小取均值。"""
    B = X.shape[0]
    Z = X @ W.T + b
    P = softmax_masked(Z, mask).astype(np.float64)
    Yd = Y.astype(np.float64)
    logp = np.log(np.maximum(P, 1e-12))
    ce = float(-np.sum(Yd * logp, axis=1).mean())

    Gz = (P - Yd) * mask.astype(np.float64) / float(B)
    total = ce

    sc_rows = is_score
    n_sc = int(sc_rows.sum())
    if w_rps > 0.0 and n_sc > 0:
        cdf_p = np.cumsum(P, axis=1)
        cdf_y = np.cumsum(Yd, axis=1)
        diff = cdf_p - cdf_y
        rps = np.sum(diff * diff, axis=1)
        total += float(w_rps * rps[sc_rows].mean())
        gp = np.zeros_like(P)
        rev = np.cumsum(diff[sc_rows][:, ::-1], axis=1)[:, ::-1]
        gp[sc_rows] = (2.0 * w_rps / float(n_sc)) * rev
        dz_rps = P * (gp - np.sum(P * gp, axis=1, keepdims=True))
        Gz = Gz + dz_rps * mask.astype(np.float64)

    Gz *= mask.astype(np.float64)
    dW = (Gz.T @ X).astype(W.dtype)
    db = Gz.sum(axis=0).astype(b.dtype)
    return total, dW, db


def predict_logits(W, b, X, ks, num_slots, batch_size=4096):
    outs = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i:i + batch_size]
        kb = ks[i:i + batch_size]
        mask = make_mask(kb, num_slots)
        z = xb @ W.T + b
        z = np.where(mask, z, -1e4)
        outs.append(z)
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, num_slots), dtype=np.float32)


def val_macro_hard_ce(W, b, val_ds, num_slots):
    if len(val_ds) == 0:
        return 1e9
    z = predict_logits(W, b, val_ds.X, val_ds.k, num_slots)
    losses = []
    for qid in range(3):
        sel = val_ds.qt == qid
        if not np.any(sel):
            continue
        zsub = z[sel]
        gsub = val_ds.gold[sel]
        m = zsub.max(axis=1, keepdims=True)
        logz = zsub - m - np.log(np.sum(np.exp(zsub - m), axis=1, keepdims=True))
        losses.append(float(-logz[np.arange(len(gsub)), gsub].mean()))
    return sum(losses) / len(losses)


def train_one_config(train_ds, val_ds, num_slots, lr, wd, lam, w_rps, epochs, patience, batch_size, seed):
    rng = np.random.default_rng(seed)
    D = train_ds.X.shape[1]
    W = (rng.standard_normal((num_slots, D)) * 0.01).astype(np.float32)
    b = np.zeros(num_slots, dtype=np.float32)
    mw = np.zeros_like(W)
    vw = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t_step = 0

    n = len(train_ds)
    best_metric = float("inf")
    best_W, best_b = W.copy(), b.copy()
    best_epoch = 0
    bad = 0

    for ep in range(epochs):
        lr_ep = lr * 0.5 * (1.0 + math.cos(math.pi * float(ep) / float(max(epochs, 1))))
        order = rng.permutation(n)
        for b0 in range(0, n, batch_size):
            idx = order[b0:b0 + batch_size]
            xb = train_ds.X[idx]
            mask = make_mask(train_ds.k[idx], num_slots)
            hard = np.eye(num_slots, dtype=np.float32)[train_ds.gold[idx]]
            ys = train_ds.soft_y[idx]
            ht = train_ds.has_teacher[idx][:, None]
            y = np.where(ht, lam * ys + (1.0 - lam) * hard, hard) * mask.astype(np.float32)
            y = y / np.maximum(y.sum(axis=1, keepdims=True), 1e-12)
            is_sc = train_ds.qt[idx] == 2

            _, dw, db = loss_and_grad(W, b, xb, mask, y, is_sc, w_rps)
            t_step += 1
            mw = b1 * mw + (1 - b1) * dw
            vw = b2 * vw + (1 - b2) * (dw * dw)
            mb = b1 * mb + (1 - b1) * db
            vb = b2 * vb + (1 - b2) * (db * db)
            mwh = mw / (1 - b1 ** t_step)
            vwh = vw / (1 - b2 ** t_step)
            mbh = mb / (1 - b1 ** t_step)
            vbh = vb / (1 - b2 ** t_step)
            W = W * (1.0 - lr_ep * wd) - lr_ep * (mwh / (np.sqrt(vwh) + eps))
            b = b - lr_ep * (mbh / (np.sqrt(vbh) + eps))

        vm = val_macro_hard_ce(W, b, val_ds, num_slots)
        if vm < best_metric - 1e-5:
            best_metric = vm
            best_W, best_b = W.copy(), b.copy()
            best_epoch = ep
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    return best_W, best_b, {"val_macro_hard_ce": best_metric, "best_epoch": best_epoch}


def fit_temperatures_numpy(W, b, cal_ds, num_slots):
    z = predict_logits(W, b, cal_ds.X, cal_ds.k, num_slots)
    by_lg = {q: [] for q in QT_NAMES}
    by_g = {q: [] for q in QT_NAMES}
    for i in range(z.shape[0]):
        q = QT_NAMES[int(cal_ds.qt[i])]
        k = int(cal_ds.k[i])
        by_lg[q].append([float(v) for v in z[i, :k]])
        by_g[q].append(int(cal_ds.gold[i]))
    return prompting.fit_temperatures_py(by_lg, by_g)


def ece10(conf: np.ndarray, correct: np.ndarray) -> float:
    n = len(conf)
    if n == 0:
        return 0.0
    bins = np.minimum((conf * 10).astype(np.int64), 9)
    e = 0.0
    for b in range(10):
        sel = bins == b
        c = int(sel.sum())
        if c > 0:
            e += (c / n) * abs(float(conf[sel].mean()) - float(correct[sel].mean()))
    return e


def eval_numpy(W, b, ds, num_slots, temps):
    n = len(ds)
    if n == 0:
        return None
    z = predict_logits(W, b, ds.X, ds.k, num_slots)
    mask = make_mask(ds.k, num_slots)
    t_vec = np.array([temps[q] for q in QT_NAMES], dtype=np.float64)[ds.qt]
    p_raw = softmax_masked(z, mask).astype(np.float64)
    p_cal = softmax_masked(z, mask, t_vec).astype(np.float64)
    p_raw /= np.maximum(p_raw.sum(axis=1, keepdims=True), 1e-12)
    p_cal /= np.maximum(p_cal.sum(axis=1, keepdims=True), 1e-12)

    rows = np.arange(n)
    gp = ds.gold
    top_r = p_raw.argmax(axis=1)
    top_c = p_cal.argmax(axis=1)
    ce_r = -np.log(np.maximum(p_raw[rows, gp], 1e-12))
    ce_c = -np.log(np.maximum(p_cal[rows, gp], 1e-12))

    out = {
        "n": n,
        "top1_acc_raw": float(np.mean(top_r == gp)),
        "top1_acc_cal": float(np.mean(top_c == gp)),
        "gold_ce_raw": float(np.mean(ce_r)),
        "gold_ce_cal": float(np.mean(ce_c)),
        "ece_raw": ece10(p_raw.max(axis=1), (top_r == gp).astype(np.float64)),
        "ece_cal": ece10(p_cal.max(axis=1), (top_c == gp).astype(np.float64)),
        "choice_first_slot_rate": float(np.mean(top_c[ds.qt == 1] == 0)) if np.any(ds.qt == 1) else None,
        "abstain_rows": int(ds.is_abstain.sum()),
        "abstain_hit_rate": float(np.mean(top_c[ds.is_abstain] == gp[ds.is_abstain])) if np.any(ds.is_abstain) else None,
        "by_type": {},
    }
    for qid, q in enumerate(QT_NAMES):
        sel = ds.qt == qid
        if not np.any(sel):
            continue
        d = {
            "n": int(sel.sum()),
            "top1_acc_cal": float(np.mean(top_c[sel] == gp[sel])),
            "gold_ce_cal": float(np.mean(ce_c[sel])),
        }
        if q == "score":
            exp_s = p_cal[sel] @ np.arange(num_slots, dtype=np.float64)
            d["score_mae_cal"] = float(np.mean(np.abs(exp_s - gp[sel].astype(np.float64))))
        out["by_type"][q] = d

    per_src = {}
    for s in sorted(set(ds.sources)):
        idxs = np.array([i for i, v in enumerate(ds.sources) if v == s], dtype=np.int64)
        per_src[s] = {
            "n": len(idxs),
            "top1_acc_cal": float(np.mean(top_c[idxs] == gp[idxs])),
            "gold_ce_cal": float(np.mean(ce_c[idxs])),
        }
    out["by_source"] = per_src
    return out


def export_head(out_dir: Path, W, b, temps, num_slots, model_fp, base_model):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors_bf16(out_dir / "head.safetensors", {
        "weight": W.astype(np.float32),
        "bias": b.astype(np.float32),
    })
    cfg = {
        "format_version": 1,
        "num_slots": num_slots,
        "hidden_size": int(W.shape[1]),
        "temperatures": {q: float(temps[q]) for q in QT_NAMES},
        "model_fingerprint": model_fp,
        "base_model": base_model,
    }
    tmp = out_dir / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "config.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="append", required=True, help="niq dump-hidden 分片目录（可重复传入多个 --cache）")
    ap.add_argument("--pack", required=True, help="数据集 pack 目录")
    ap.add_argument("--teacher-jsonl", default=None)
    ap.add_argument("--out-head", default=None, help="导出头的目录（如 NAS 上 heads/<头名>）")
    ap.add_argument("--eval-only-head", default=None, help="只评估已有头目录，不训练")
    ap.add_argument("--num-slots", type=int, default=64)
    ap.add_argument("--model-fingerprint", default="")
    ap.add_argument("--base-model", default="niq-qwen4-35b-a3b-int6")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lrs", default="0.003,0.01")
    ap.add_argument("--wds", default="0.01")
    ap.add_argument("--lambdas", default="0.0,0.3")
    ap.add_argument("--w-rps", default="0.0,0.5")
    ap.add_argument("--report-dir", default=None)
    ap.add_argument("--flywheel-dir", default=None, help="飞轮记录目录（只合入已确认/修正样本）")
    ap.add_argument("--flywheel-include-auto", action="store_true", help="也把高置信未审样本作为伪标签混入")
    ap.add_argument("--deploy-dir", default=None, help="训练后原子部署头到本机目录")
    ap.add_argument("--reload-url", default=None, help="训练部署后调用热重载接口 URL")
    ap.add_argument("--api-key-env", default="NIQ_API_KEY", help="热重载鉴权读取的环境变量名")
    args = ap.parse_args()

    if not args.eval_only_head and not args.out_head:
        raise SystemExit("训练模式必须指定 --out-head")

    pack_mod = prompting.load_pack_module(args.pack)
    rec_by_id = load_pack_records(args.pack)
    cache_dirs = prompting.parse_cache_dirs(args.cache)
    sets = load_niq_shards(cache_dirs, rec_by_id, pack_mod)
    tm = load_teacher_map(Path(args.teacher_jsonl)) if args.teacher_jsonl else None
    attach_soft_targets(sets["train"], rec_by_id, tm, pack_mod, args.num_slots)

    train_ds = sets["train"]
    if len(train_ds) == 0 and not args.eval_only_head:
        raise SystemExit("没有加载到 train 分片特征，请检查 --cache 目录路径")
    val_ds = sets["val"] if len(sets["val"]) > 0 else sets["calibration"]
    cal_ds = sets["calibration"] if len(sets["calibration"]) > 0 else val_ds
    print(
        f"[np_train] 加载分片 {sets['_meta']['loaded_shards']}，样本 train={len(train_ds)} "
        f"val={len(sets['val'])} cal={len(sets['calibration'])} test={len(sets['test'])} "
        f"teacher_rows={int(train_ds.has_teacher.sum()) if train_ds.has_teacher is not None else 0} "
        f"dropped_nonfinite={sets['_meta'].get('dropped_nonfinite_count', 0)}",
        flush=True,
    )

    num_slots = args.num_slots
    if not args.model_fingerprint:
        for cand in (
            Path(args.deploy_dir) / "config.json" if args.deploy_dir else None,
            Path(args.out_head) / "config.json" if args.out_head else None,
        ):
            if cand is not None and cand.is_file():
                old_fp = str(json.loads(cand.read_text(encoding="utf-8")).get("model_fingerprint", ""))
                if old_fp:
                    args.model_fingerprint = old_fp
                    break
        if not args.model_fingerprint:
            raise SystemExit("缺少 --model-fingerprint 且无法从已有头配置推断，请显式传入模型指纹")
    flywheel_stats = None
    flywheel_val_ds = None
    if args.flywheel_dir:
        import flywheel_cache
        fw_train, fw_val, flywheel_stats = flywheel_cache.load_flywheel_splits(
            args.flywheel_dir, pack_mod, args.model_fingerprint, args.flywheel_include_auto,
        )
        if len(fw_train) > 0:
            sets["train"].extend_from(fw_train)
        train_ds = sets["train"]
        attach_soft_targets(train_ds, rec_by_id, tm, pack_mod, args.num_slots)
        flywheel_val_ds = fw_val
        print(f"[np_train] 飞轮样本合入后 train={len(train_ds)} fw_val={len(fw_val)} stats={flywheel_stats}", flush=True)

    report = {"args": {k: str(v) for k, v in vars(args).items()}, "cache_meta": sets["_meta"]}
    if flywheel_stats is not None:
        report["flywheel_stats"] = flywheel_stats

    if args.eval_only_head:
        d = Path(args.eval_only_head)
        st = read_safetensors_bf16(d / "head.safetensors")
        W, b = st["weight"], st["bias"]
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        temps = cfg["temperatures"]
        report["temperatures"] = temps
        report["eval_only_head"] = str(d)
    else:
        lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
        wds = [float(x) for x in args.wds.split(",") if x.strip()]
        lams = [float(x) for x in args.lambdas.split(",") if x.strip()]
        if train_ds.has_teacher is None or not np.any(train_ds.has_teacher):
            lams = [0.0]
        w_rps_list = [float(x) for x in args.w_rps.split(",") if x.strip()]

        best_score = float("inf")
        best_pair = None
        best_cfg = None
        grid = []
        seed = 0
        for lam in lams:
            for lr in lrs:
                for wd in wds:
                    for wrps in w_rps_list:
                        t0 = time.time()
                        seed += 1
                        W, b, info = train_one_config(
                            train_ds, val_ds, args.num_slots, lr, wd, lam, wrps,
                            args.epochs, args.patience, args.batch_size, seed,
                        )
                        entry = {"lambda": lam, "lr": lr, "wd": wd, "w_rps": wrps, **info, "sec": round(time.time() - t0, 2)}
                        grid.append(entry)
                        print(f"[np_train] 配置 {entry}", flush=True)
                        if info["val_macro_hard_ce"] < best_score:
                            best_score = info["val_macro_hard_ce"]
                            best_pair = (W, b)
                            best_cfg = entry

        W, b = best_pair
        report["best_config"] = best_cfg
        report["grid_results"] = grid
        temps, fit_stats = fit_temperatures_numpy(W, b, cal_ds, args.num_slots)
        report["temperature_fit"] = fit_stats
        report["temperatures"] = temps
        export_head(Path(args.out_head), W, b, temps, args.num_slots, args.model_fingerprint, args.base_model)

    if flywheel_val_ds is not None and len(flywheel_val_ds) > 0:
        report["metrics_flywheel_val"] = eval_numpy(W, b, flywheel_val_ds, num_slots, temps)

    for name, ds in (("calibration", cal_ds), ("val", sets["val"]), ("test", sets["test"])):
        m = eval_numpy(W, b, ds, num_slots, temps)
        if m is not None:
            report[f"metrics_{name}"] = m

    out_dir = Path(args.out_head) if args.out_head else Path(args.eval_only_head)
    rep_dir = Path(args.report_dir) if args.report_dir else out_dir.parent
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_file = rep_dir / ("report.json" if not args.eval_only_head else f"eval_{out_dir.name}_report.json")
    tmp = rep_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, rep_file)
    (rep_dir / "temperatures.json").write_text(json.dumps(report["temperatures"], indent=2), encoding="utf-8")

    brief = {
        "temperatures": report["temperatures"],
        "test_summary": {k: v for k, v in (report.get("metrics_test") or {}).items() if k not in ("by_source", "by_type")},
        "test_by_type": (report.get("metrics_test") or {}).get("by_type"),
        "report_path": str(rep_file),
    }
    if args.deploy_dir and not args.eval_only_head:
        deploy_dir = Path(args.deploy_dir)
        deploy_dir.mkdir(parents=True, exist_ok=True)
        src_files = Path(args.out_head)
        import shutil
        shutil.copyfile(src_files / "head.safetensors", deploy_dir / "head.safetensors.tmp")
        os.replace(deploy_dir / "head.safetensors.tmp", deploy_dir / "head.safetensors")
        shutil.copyfile(src_files / "config.json", deploy_dir / "config.json.tmp")
        os.replace(deploy_dir / "config.json.tmp", deploy_dir / "config.json")
        brief["deployed_dir"] = str(deploy_dir)

    if args.reload_url:
        import urllib.request
        key = os.environ.get(args.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(args.reload_url, data=b"{}", headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8")
                brief["hot_reload_status"] = resp.status
                brief["hot_reload_response"] = json.loads(body) if body else {}
        except Exception as e:
            raise SystemExit(f"热重载接口调用失败（训练与部署文件已完成，但在线重载未生效）: {e}")

    print("[np_train] 结果:\n" + json.dumps(brief, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
