#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公开数据候选构建与下载辅助（供 collect_data.py 调用）。"""
import csv
import hashlib
import json
import os
import re
import time
import zipfile
from pathlib import Path

import requests

# 与数据集包 scripts/collect_public_data.py 完全一致的原始分片清单
RAW_FILES = [
    ("boolq_train.parquet", "google/boolq", "data/train-00000-of-00001.parquet"),
    ("boolq_val.parquet", "google/boolq", "data/validation-00000-of-00001.parquet"),
    ("cmmlu.zip", "lmlmcat/cmmlu", "cmmlu_v1_0_1.zip"),
    ("ocnli.json", "dirtycomputer/OCNLI", "train.50k.json"),
    ("banking_train.parquet", "PolyAI/banking77", "data/train-00000-of-00001.parquet"),
]

TOOLACE_URL_PATH = "datasets/Team-ACE/ToolACE/resolve/main/data.json"
ABSTAIN_DESC = "None of the listed options is appropriate / 以上选项均不成立"
NLI_CRIT = {
    "entailment": "假设一定由陈述推出（蕴含/支持）",
    "contradiction": "假设与陈述互相矛盾（不可能同时成立）",
    "neutral": "假设与陈述既非必然推出也非矛盾（中立/无法确定）",
}


def h16_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()[:16]


def norm_txt(s):
    return re.sub(r"\s+", " ", (s or "").strip())


def download_file(url, out_path, retries=5):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file() and out_path.stat().st_size > 0:
        print(f"[collect] 已存在跳过下载: {out_path.name}", flush=True)
        return
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    for attempt in range(retries):
        try:
            with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=(15, 180), stream=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as wf:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            wf.write(chunk)
            os.replace(tmp, out_path)
            print(f"[collect] 下载完成: {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
            return
        except Exception as e:
            print(f"[collect] 下载失败({attempt+1}/{retries}) {url}: {e}", flush=True)
            time.sleep(2 ** attempt + 1)
    raise RuntimeError(f"下载最终失败: {url}")


def parse_criteria(rec):
    c = rec["criteria"]
    return json.loads(c) if isinstance(c, str) else c


def make_rec(q_type, source, lang, state, instructions, criteria_obj, gold, state_id, meta=None):
    if q_type == "choice":
        if not (2 <= len(criteria_obj) <= 64) or gold not in criteria_obj:
            return None
    elif q_type == "noul":
        if gold not in ("true", "false"):
            return None
    elif q_type == "score":
        if not (2 <= len(criteria_obj) <= 10) or gold not in {str(i) for i in range(len(criteria_obj))}:
            return None
    return {
        "sample_id": "",
        "state_id": state_id,
        "split": "",
        "modality": "text",
        "q_type": q_type,
        "source": source,
        "lang": lang,
        "state": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
        "images": [],
        "instructions": instructions.strip(),
        "criteria": json.dumps(criteria_obj, ensure_ascii=False),
        "gold": str(gold),
        "teacher_probs": None,
        "meta": json.dumps(meta or {}, ensure_ascii=False),
    }


def extract_tool_schemas(system_text):
    marker = "Here is a list of functions in JSON format that you can invoke:"
    idx = system_text.find(marker)
    if idx < 0:
        return None
    sub = system_text[idx + len(marker):].lstrip()
    if not sub.startswith("["):
        p = sub.find("[")
        if p < 0:
            return None
        sub = sub[p:]
    try:
        obj, _ = json.JSONDecoder().raw_decode(sub)
    except json.JSONDecodeError:
        return None
    tools = {}
    if isinstance(obj, list):
        for t in obj:
            if isinstance(t, dict) and isinstance(t.get("name"), str) and t["name"].strip():
                name = t["name"].strip()
                desc = t.get("description") or name
                desc = desc if isinstance(desc, str) else json.dumps(desc, ensure_ascii=False)
                if name not in tools:
                    tools[name] = norm_txt(desc)[:600]
    return tools or None


def build_candidates(raw_dir, rng, caps):
    import pyarrow.parquet as pq

    cands = []

    # BoolQ 剩余池
    b_rows = []
    for fn in ("boolq_train.parquet", "boolq_val.parquet"):
        for batch in pq.ParquetFile(raw_dir / fn).iter_batches(batch_size=1000):
            for r in batch.to_pylist():
                pas = norm_txt(r.get("passage"))
                q = norm_txt(r.get("question"))
                if pas and q:
                    b_rows.append((pas, q, bool(r.get("answer"))))
    rng.shuffle(b_rows)
    n = 0
    for pas, q, ans in b_rows:
        if n >= caps["boolq"]:
            break
        rec = make_rec(
            "noul", "BoolQ_Ext", "en", pas, q,
            {"true": "Yes", "false": "No"}, "true" if ans else "false",
            "txt_" + h16_bytes(pas.encode("utf-8")),
        )
        if rec:
            cands.append(rec)
            n += 1
    print(f"[collect] BoolQ 候选 {n}", flush=True)

    # OCNLI 剩余池
    oc_rows = []
    with open(raw_dir / "ocnli.json", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("label") not in NLI_CRIT:
                continue
            s1, s2 = norm_txt(r.get("sentence1")), norm_txt(r.get("sentence2"))
            if s1 and s2:
                oc_rows.append((s1, s2, r["label"], r.get("genre", "")))
    rng.shuffle(oc_rows)
    n = 0
    for s1, s2, lab, genre in oc_rows:
        if n >= caps["ocnli"]:
            break
        rec = make_rec(
            "choice", "OCNLI_Ext", "zh", s1,
            f"给定陈述（state）为上述中文句子，判断假设「{s2}」与陈述的逻辑关系。",
            NLI_CRIT, lab, "txt_" + h16_bytes(s1.encode("utf-8")),
            {"genre": genre},
        )
        if rec:
            cands.append(rec)
            n += 1
    print(f"[collect] OCNLI 候选 {n}", flush=True)

    # CMMLU 剩余池
    cm_rows = []
    with zipfile.ZipFile(raw_dir / "cmmlu.zip") as z:
        for name in z.namelist():
            if name.startswith("test/") and name.endswith(".csv"):
                subj = os.path.basename(name)[:-4]
                raw = z.read(name).decode("utf-8", errors="replace")
                rdr = csv.reader(raw.splitlines())
                next(rdr, None)
                for row in rdr:
                    if len(row) < 7:
                        continue
                    q, a, b, c, d, ans = row[1], row[2], row[3], row[4], row[5], row[6].strip().upper()
                    if ans in ("A", "B", "C", "D") and q.strip():
                        cm_rows.append((subj, q.strip(), {"A": a.strip(), "B": b.strip(), "C": c.strip(), "D": d.strip()}, ans))
    rng.shuffle(cm_rows)
    n = 0
    for subj, q, crit, ans in cm_rows:
        if n >= caps["cmmlu"]:
            break
        rec = make_rec(
            "choice", "CMMLU_Ext", "zh", "", q, crit, ans,
            "txt_" + h16_bytes(q.encode("utf-8")), {"subject": subj},
        )
        if rec:
            cands.append(rec)
            n += 1
    print(f"[collect] CMMLU 候选 {n}", flush=True)

    # Banking77 更大候选集（含最多 24 选项以训练 >12 槽位路由）
    bp = pq.ParquetFile(raw_dir / "banking_train.parquet")
    hf_meta = json.loads(bp.schema_arrow.metadata[b"huggingface"].decode())
    feat = hf_meta.get("features") or hf_meta.get("info", {}).get("features", {})
    names77 = feat["label"]["names"]
    bank_rows = []
    for batch in bp.iter_batches(batch_size=2000):
        for r in batch.to_pylist():
            bank_rows.append((norm_txt(r["text"]), names77[int(r["label"])]))
    rng.shuffle(bank_rows)
    n = 0
    for txt, lab in bank_rows:
        if n >= caps["banking77"]:
            break
        k = rng.choice([4, 6, 8, 12, 16, 24])
        distractors = [x for x in names77 if x != lab]
        chosen = rng.sample(distractors, k - 1) + [lab]
        rng.shuffle(chosen)
        crit = {c: c.replace("_", " ") for c in chosen}
        rec = make_rec(
            "choice", "Banking77_Ext", "en", txt,
            "Which banking customer intent best matches this message?",
            crit, lab, "txt_" + h16_bytes(txt.encode("utf-8")), {"num_options": k},
        )
        if rec:
            cands.append(rec)
            n += 1
    print(f"[collect] Banking77 候选 {n}", flush=True)

    # ToolACE 工具路由 choice / noul / 天然弃权
    ta_raw = raw_dir / "toolace_data.json"
    ta_list = json.loads(ta_raw.read_text(encoding="utf-8"))
    rng.shuffle(ta_list)
    tc_n, tn_n, ta_ab_n = 0, 0, 0
    all_tool_names = set()
    parsed_cache = []
    for row in ta_list:
        tools = extract_tool_schemas(row.get("system", ""))
        if not tools:
            continue
        conv = row.get("conversations") or []
        user_q = next((c.get("value", "") for c in conv if c.get("from") == "user"), "")
        asst_a = next((c.get("value", "") for c in conv if c.get("from") == "assistant"), "")
        user_q = norm_txt(user_q)
        if not user_q:
            continue
        all_tool_names.update(tools.keys())
        parsed_cache.append((user_q, tools, str(asst_a or "").strip()))

    pool_names = sorted(all_tool_names)
    desc_by_name = {}
    for _uq, tools, _a in parsed_cache:
        for k, v in tools.items():
            desc_by_name.setdefault(k, v)

    for user_q, tools, asst in parsed_cache:
        sid = "txt_" + h16_bytes(user_q.encode("utf-8"))
        m = re.match(r"^\s*\[\s*([^\(\]\[]+?)\s*\(", asst)
        called = m.group(1).strip() if m else None
        local_names = list(tools.keys())

        if called is not None and called in tools:
            # choice: 工具选择路由
            if tc_n < caps["toolace_choice"] and len(local_names) >= 2:
                k = rng.choice([4, 6, 8, 12, 16])
                k = min(k, 32)
                others = [x for x in local_names if x != called]
                extra_pool = [x for x in pool_names if x not in others and x != called]
                rng.shuffle(others)
                chosen_others = others[: max(0, k - 1)]
                if len(chosen_others) < k - 1:
                    rng.shuffle(extra_pool)
                    chosen_others += [x for x in extra_pool if x not in chosen_others][: k - 1 - len(chosen_others)]
                opts = chosen_others + [called]
                if len(opts) >= 2:
                    rng.shuffle(opts)
                    crit = {x: desc_by_name.get(x, x) for x in opts}
                    rec = make_rec(
                        "choice", "ToolACE_Route", "en", user_q,
                        "Which tool/function should the assistant call next to best respond to the user's request?",
                        crit, called, sid, {"num_options": len(crit)},
                    )
                    if rec:
                        cands.append(rec)
                        tc_n += 1

            # noul: 指定工具是否合适（50% 正例 50% 干扰反例）
            if tn_n < caps["toolace_noul"]:
                positive = (tn_n % 2 == 0)
                if positive:
                    target_tool = called
                    gold = "true"
                else:
                    neg_choices = [x for x in local_names if x != called] or [x for x in pool_names if x != called]
                    target_tool = rng.choice(neg_choices)
                    gold = "false"
                crit = {
                    "true": "Yes, this is the most appropriate tool to call next",
                    "false": "No, a different tool or no tool call is more appropriate",
                }
                rec = make_rec(
                    "noul", "ToolACE_ToolNoul", "en",
                    json.dumps({"user_request": user_q, "candidate_tool": target_tool, "tool_description": desc_by_name.get(target_tool, target_tool)}, ensure_ascii=False),
                    "Should the assistant call this candidate tool next for the user's request?",
                    crit, gold, sid, {"candidate_tool": target_tool},
                )
                if rec:
                    cands.append(rec)
                    tn_n += 1
        else:
            # 无匹配函数调用：构造天然弃权样本（正确选项 __abstain__）
            if ta_ab_n < caps["toolace_abstain"]:
                others = [x for x in local_names][:8]
                if len(others) < 2:
                    others = rng.sample(pool_names, min(6, len(pool_names)))
                rng.shuffle(others)
                crit = {x: desc_by_name.get(x, x) for x in others}
                crit["__abstain__"] = "No listed tool can fulfill the request (or required parameters are missing) / 以上工具均不适用"
                rec = make_rec(
                    "choice", "ToolACE_Abstain", "en", user_q,
                    "Which tool/function should the assistant call next to best respond to the user's request?",
                    crit, "__abstain__", sid, {"is_abstain": True},
                )
                if rec:
                    cands.append(rec)
                    ta_ab_n += 1

    print(f"[collect] ToolACE choice={tc_n} noul={tn_n} abstain={ta_ab_n}", flush=True)

    # 对新增文本 choice 追加少量弃权增强（与原包 ~8% 比例一致）
    choice_cands = [r for r in cands if r["q_type"] == "choice" and not r["source"].endswith("_Abstain") and "Abstain" not in r["source"] and r["source"] != "ToolACE_Route"]
    rng.shuffle(choice_cands)
    n_ab = 0
    max_ab = int(len(cands) * 0.08)
    for src in choice_cands:
        if n_ab >= max_ab:
            break
        crit = parse_criteria(src)
        if len(crit) < 3 or src["gold"] not in crit:
            continue
        del crit[src["gold"]]
        crit = dict(list(crit.items())[:6])
        if len(crit) < 2:
            continue
        crit["__abstain__"] = ABSTAIN_DESC
        ab = dict(src)
        ab["source"] = src["source"].split("_")[0] + "_Abstain_Ext"
        ab["criteria"] = json.dumps(crit, ensure_ascii=False)
        ab["gold"] = "__abstain__"
        ab["meta"] = json.dumps({"is_abstain": True}, ensure_ascii=False)
        cands.append(ab)
        n_ab += 1
    print(f"[collect] 追加弃权增强 {n_ab} 条，总候选 {len(cands)}", flush=True)
    return cands


