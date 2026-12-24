#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在服务器 GPU 上加载冻结的官方 Qwen4-35B-A3B BF16 权重并执行纯 prefill 特征提取。

非 n-gram 主干（约 68.7GB BF16，不含 MTP）放 GPU 显存；
40.96GB 的 n-gram 嵌入表分片放 CPU 内存，由 accelerate 模块钩子搬运 gather 索引与结果。
"""
from pathlib import Path

import torch
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from torch.nn.utils.rnn import pad_sequence


def _load_config_and_class():
    from transformers import AutoConfig, AutoModelForImageTextToText
    try:
        from transformers import Qwen4MoeForConditionalGeneration as cls
    except ImportError:
        cls = AutoModelForImageTextToText
    return AutoConfig, cls


def _discover_placement(model_dir, cfg, cls):
    """在 meta 设备上实例化模型骨架，定位 n-gram 分片子模块与 MTP 模块路径。"""
    with init_empty_weights(include_buffers=True):
        m = cls(cfg)
    ngram_prefix = None
    mtp_names = []
    for name, _ in m.named_modules():
        if ngram_prefix is None and name.endswith("ple_embedding.ngram_embedding"):
            ngram_prefix = name
        parts = name.split(".")
        if name and any(p == "mtp" or p.startswith("mtp_") for p in parts):
            mtp_names.append(name)

    mtp_roots = []
    for p in sorted(mtp_names, key=len):
        if not any(p.startswith(r + ".") for r in mtp_roots):
            mtp_roots.append(p)

    shard_leaves = []
    if ngram_prefix is not None:
        for name, _ in m.named_modules():
            if name.startswith(ngram_prefix + ".shard_"):
                shard_leaves.append(name)
        # 仅保留最深层的叶子分片模块，避免父子模块同时出现在 device_map
        shard_leaves = [
            s for s in shard_leaves
            if not any(other != s and other.startswith(s + ".") for other in shard_leaves)
        ]

    leaf_modules = [
        name for name, mod in m.named_modules()
        if name and not any(True for _ in mod.children())
    ]
    del m
    if ngram_prefix is None:
        raise RuntimeError("未在模型结构中定位到 ple_embedding.ngram_embedding 模块")
    return ngram_prefix, shard_leaves, mtp_roots, leaf_modules


def _count_device_params(model):
    gpu_bytes = 0
    cpu_bytes = 0
    seen = set()
    for _, p in model.named_parameters():
        key = id(p)
        if key in seen:
            continue
        seen.add(key)
        nbytes = p.numel() * p.element_size()
        if str(p.device).startswith("cuda"):
            gpu_bytes += nbytes
        else:
            cpu_bytes += nbytes
    return gpu_bytes, cpu_bytes


def load_frozen_model(model_dir):
    """加载冻结 BF16 模型并返回 (model, backbone, lm_head, info)。"""
    from transformers import AutoConfig

    model_dir = str(model_dir)
    auto_cfg_cls, cls = _load_config_and_class()
    cfg = auto_cfg_cls.from_pretrained(model_dir, trust_remote_code=True)
    ngram_prefix, shard_leaves, mtp_roots, leaf_modules = _discover_placement(model_dir, cfg, cls)

    device_map = {}
    for leaf in leaf_modules:
        on_cpu = leaf.startswith(ngram_prefix) or any(leaf.startswith(m) for m in mtp_roots)
        device_map[leaf] = "cpu" if on_cpu else 0

    print(
        f"[model_loader] 类={cls.__name__} ngram={ngram_prefix} "
        f"cpu分片数={sum(1 for v in device_map.values() if v == 'cpu')} "
        f"mtp模块={mtp_roots}",
        flush=True,
    )
    with init_empty_weights(include_buffers=True):
        skeleton = cls(cfg)
    model = load_checkpoint_and_dispatch(
        skeleton,
        checkpoint=model_dir,
        device_map=device_map,
        dtype=torch.bfloat16,
        no_split_module_classes=[],
    )
    model.eval()
    model.requires_grad_(False)

    backbone = resolve_backbone(model)
    lm_head = find_lm_head(model)
    gpu_b, cpu_b = _count_device_params(model)
    info = {
        "class_name": cls.__name__,
        "backbone_type": type(backbone).__name__,
        "gpu_param_gib": round(gpu_b / (1024 ** 3), 2),
        "cpu_param_gib": round(cpu_b / (1024 ** 3), 2),
    }
    print(
        f"[model_loader] 参数驻留: GPU={info['gpu_param_gib']} GiB, CPU={info['cpu_param_gib']} GiB",
        flush=True,
    )
    if not (58.0 <= info["gpu_param_gib"] <= 76.0):
        raise RuntimeError(f"GPU 参数驻留体积异常: {info['gpu_param_gib']} GiB（预期约 64–69 GiB）")
    return model, backbone, lm_head, info


def resolve_backbone(model):
    """定位执行视觉+语言前向但不执行 lm_head 的主干模块。"""
    for cand in ("model", "language_model"):
        sub = getattr(model, cand, None)
        if sub is not None and callable(sub):
            return sub
    base = model.get_base_model() if hasattr(model, "get_base_model") else None
    if base is not None and base is not model and callable(base):
        return base
    raise RuntimeError("无法定位不经过 lm_head 的模型主干 forward 入口")


def find_lm_head(model):
    lm = getattr(model, "lm_head", None)
    if lm is None or not callable(lm):
        raise RuntimeError("模型缺少 lm_head 模块")
    return lm


def _extract_hidden_3d(out):
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]) and out[0].dim() == 3:
        return out[0]
    if hasattr(out, "hidden_states") and out.hidden_states:
        return out.hidden_states[-1]
    raise RuntimeError(f"主干输出不含三维 hidden_state: {type(out)}")


@torch.inference_mode()
def forward_last_hidden(backbone, batch):
    """执行主干 prefill，返回 [B, H] 最后有效 token 的 FP32 hidden。"""
    out = backbone(**batch, output_hidden_states=False, return_dict=True, use_cache=False)
    hs = _extract_hidden_3d(out)
    mask = batch.get("attention_mask")
    if mask is None:
        return hs[:, -1, :].float()
    seq_len = mask.shape[1]
    last_indices = torch.where(
        mask[:, -1] != 0,
        torch.full((mask.shape[0],), seq_len - 1, device=mask.device, dtype=torch.long),
        (mask.long().sum(dim=1) - 1).clamp(min=0),
    )
    b_idx = torch.arange(hs.shape[0], device=hs.device)
    return hs[b_idx, last_indices, :].float()


def collate_hf_features(features, pad_token_id, device="cuda:0"):
    """把单样本 processor 输出字典按 left padding 合并成一个 batch（像素/网格沿 0 维拼接）。"""
    input_seqs = []
    mask_seqs = []
    extra = {}
    for f in features:
        ids = f["input_ids"]
        if isinstance(ids, (list, tuple)):
            ids = torch.tensor(ids, dtype=torch.long)
        ids = ids.view(-1)
        am = f.get("attention_mask")
        if am is None:
            am = torch.ones_like(ids)
        elif not torch.is_tensor(am):
            am = torch.tensor(am, dtype=torch.long)
        am = am.view(-1).to(torch.long)
        input_seqs.append(ids.to(torch.long))
        mask_seqs.append(am)

    padded_ids = pad_sequence(input_seqs, batch_first=True, padding_value=pad_token_id)
    padded_mask = pad_sequence(mask_seqs, batch_first=True, padding_value=0)
    # left padding：把序列靠右对齐
    max_s = padded_ids.shape[1]
    left_ids = torch.full_like(padded_ids, pad_token_id)
    left_mask = torch.zeros_like(padded_mask)
    for i, s in enumerate(input_seqs):
        n = s.numel()
        left_ids[i, max_s - n:] = s
        left_mask[i, max_s - n:] = mask_seqs[i]
    out = {"input_ids": left_ids.to(device), "attention_mask": left_mask.to(device)}

    for k in features[0]:
        if k in ("input_ids", "attention_mask"):
            continue
        vals = [f[k] for f in features if k in f and f[k] is not None]
        if len(vals) != len(features):
            continue
        v0 = vals[0]
        if not torch.is_tensor(v0):
            continue
        if k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
            out[k] = torch.cat(vals, dim=0).to(device)
    return out


@torch.inference_mode()
def run_preflight_checks(model, backbone, lm_head, single_batches, pad_token_id, batch_sample_count=4):
    """自检 lm_head(h_last) 与模型完整 logits 一致，以及单样本与批量 hidden 一致。"""
    if len(single_batches) < batch_sample_count:
        raise ValueError("preflight 样本数不足")
    cos_list = []
    h_singles = []
    for b in single_batches[:batch_sample_count]:
        b_dev = {
            k: (v.to("cuda:0") if torch.is_tensor(v) else v)
            for k, v in b.items()
        }
        h = forward_last_hidden(backbone, b_dev)
        h_singles.append(h)
        full_out = model(**b_dev, use_cache=False, return_dict=True)
        logits = full_out.logits
        pos = logits.shape[1] - 1
        ref_logits = logits[0, pos]
        h_logits = lm_head(h[0].to(dtype=h.dtype))
        top1_ok = int(ref_logits.argmax().item()) == int(h_logits.argmax().item())
        cos = float(torch.nn.functional.cosine_similarity(ref_logits.float(), h_logits.float(), dim=0).item())
        cos_list.append((top1_ok, round(cos, 6)))

    if not all(x[0] and x[1] >= 0.999 for x in cos_list):
        raise RuntimeError(f"lm_head(h_last) 一致性自检未通过: {cos_list}")

    collated = _pad_existing_batches(single_batches[:batch_sample_count], pad_token_id)
    h_batch = forward_last_hidden(backbone, collated)
    bcos = []
    for i, hs in enumerate(h_singles):
        c = float(torch.nn.functional.cosine_similarity(h_batch[i], hs[0], dim=0).item())
        bcos.append(round(c, 6))
    min_bcos = min(bcos)
    print(f"[preflight] lm_head 一致性={cos_list} 单样本vs批量余弦={bcos}", flush=True)
    if min_bcos < 0.995:
        raise RuntimeError(f"批量 prefill 与单样本 hidden 偏差过大: {bcos}")
    return {"lm_head_checks": cos_list, "single_vs_batch_cos": bcos}


def _pad_existing_batches(batches, pad_id):
    """合并已位于 GPU 的多个单样本 batch（left padding）。"""
    feats = [{k: v.cpu() for k, v in b.items() if torch.is_tensor(v)} for b in batches]
    out = collate_hf_features(feats, pad_id, device="cuda:0")
    # 非 pad 特征原样保留（collate_hf_features 已拼接 pixel_values 等）
    return out


def load_processor_and_tokenizer(model_dir):
    """加载官方 AutoProcessor（含图像处理与分词器）。"""
    from transformers import AutoProcessor, AutoTokenizer

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None)
    compat_dir = Path(model_dir) / "tokenizer-compat"
    compat_tok = None
    if compat_dir.is_dir():
        compat_tok = AutoTokenizer.from_pretrained(str(compat_dir))
    elif tok is None:
        tok = AutoTokenizer.from_pretrained(model_dir)
    return proc, tok, compat_tok


def prepare_hf_feature(proc, prompt_text, pil_images):
    """对单条样本调用 HF processor，返回 CPU 特征字典。"""
    imgs = [im for im in pil_images]
    kwargs = {"return_tensors": "pt"}
    if imgs:
        f = proc(text=[prompt_text], images=imgs, **kwargs)
    else:
        # 纯文本时不传 images（部分 processor 对 images=None 与缺省行为一致）
        f = proc(text=[prompt_text], images=None, **kwargs)
    out = {}
    for k, v in f.items():
        out[k] = v.detach().cpu() if torch.is_tensor(v) else v
    return out


def prepare_features_parallel(proc, prompt_texts, pil_images_list, max_workers=8):
    """并行预处理一批样本（CPU 图像解码/缩放），保持输入顺序。"""
    from concurrent.futures import ThreadPoolExecutor

    def one(args):
        t, ims = args
        return prepare_hf_feature(proc, t, ims)

    pairs = list(zip(prompt_texts, pil_images_list))
    if max_workers <= 1 or len(pairs) <= 2:
        return [one(p) for p in pairs]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(one, pairs))
