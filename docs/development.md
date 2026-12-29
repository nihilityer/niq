# 开发与内核重导出

## 常规 Rust 构建

仓库内嵌的 `crates/kernels/assets/qwen4/kernels.bin` 已包含预编译的 DG2 `.zebin` 原生内核，日常 Rust 构建不需要 oneAPI、icpx 或本机 GPU：

```bash
cargo build --release --workspace --locked
```

## 重新导出 DG2 原生内核

仅在修改 `tools/ze_kernels/` 下内核源码、需要重新生成 `kernels.bin` 时执行。需要 oneAPI DPC++ 编译器、Aurex 源码与本机 DG2 GPU：

```bash
export ONEAPI_ROOT=/path/to/oneapi-root
export AUREX_DIR=/path/to/Aurex
export AUREX_BUILD=/path/to/aurex-aot-build   # 含 dg2 AOT 的 libaurex.a
export WORK=/path/to/work-dir
bash tools/ze_kernels/build_and_capture.sh
python3 tools/ze_kernels/pack_kernels.py
```

`pack_kernels.py` 会将打包后的内核写入 `crates/kernels/assets/qwen4/` 并生成 `manifest.json`，下次 `cargo build` 会自动内嵌。

- 内嵌 59 个 DG2 内核。分页 QSA 内核源码在 `tools/ze_kernels/niq_paged_kernels.hpp`（SYCL：分页块搬运 `NiqKvPageXfer` 等）与 `tools/ze_kernels/niq_paged_esimd.hpp`（ESIMD：分页压缩 K 打分与分页 prefill SDPA）。`niq_qsa_pre_prep` 与 `niq_qsa_idx_pre` 同时服务 prefill 与逐行 decode（读取 `ctrl` 逻辑位置并查 `ptable` 页表）。批解码并集 INT6 MoE GEMV 内核 `NiqMoeBatchGuInt6` / `NiqMoeBatchDownInt6` 与两阶段贪心 argmax 内核 `NiqArgmaxBf16Block` / `NiqArgmaxBf16Reduce` 位于 `tools/ze_kernels/niq_decode_kernels.hpp`；视觉塔自定义内核与其余 `niq` 内核位于 `tools/ze_kernels/niq_kernels.hpp`。
- 重导出路径要求：`ONEAPI_ROOT` 含 `opt/intel/oneapi/compiler/latest` 与 `l0dev`，`AUREX_BUILD` 指向含 `libaurex.a`（dg2 AOT）的构建目录；`WORK` 建议设为 `target/ze_kernels`（已 git 忽略）。
- `pack_kernels.py` 通过 `zeKernelGetProperties` 校验每个内核的 L0 参数个数与 `args` 长度一致；若某结构体字段未在内核体引用而被 IGC 死参数消除，需删除该字段或在核函数中引用，保持 ABI 与清单一致。

## 提交前检查

按 `AGENTS.md` 约定，提交前运行并通过以下命令（0 错误、0 clippy 告警、`cargo doc` 0 告警）：

```bash
cargo build --workspace --all-targets
cargo clippy --workspace --all-targets
cargo fmt --all --check
cargo doc --workspace --no-deps
```

## SystemOne 决策头训练与部署闭环

训练与数据收集脚本位于 `tools/decision/`（正式 Python 工具，非临时脚本）：

| 脚本 | 作用 |
|---|---|
| `prompting.py` | 直接加载数据集包 `prompts_and_labels.py` 作为模板/标签唯一真源；选项乱序与纯 Python 温度拟合 |
| `collect_data.py` / `collect_sources.py` | 下载公开原始分片并扩容；严格冻结 v1 `val/calibration/test`，新样本与 v1 非训练集 `state_id` 零重叠 |
| `model_loader.py` | 在 H20 96G 上用 meta 初始化 + `load_checkpoint_and_dispatch` 将非 n-gram BF16 主干（约 68.7GB）放 GPU，40.96GB n-gram 分片与 MTP 放 CPU；跳过 `lm_head` 取 `last_hidden_state`；含启动自检与 left-padding collate |
| `self_distill.py` | 用本地官方 BF16 Qwen4-35B-A3B（Apache-2.0）在 chat 非思考模板下输出候选标签 token 边缘概率作为软标签；只对 `train` 导出，`val` 仅算准确率探针 |
| `extract_hidden.py` | 批量 prefill 缓存 `last_hidden`（bf16 safetensors 分片 + JSON 提交标记，原子替换，断点续传）；支持 `canonical` 与 `choice_shuffle_N` 乱序 pass；启动强制比对 niq 参考 token IDs |
| `train_head.py` / `head_data.py` | 训练 `Linear(2048, 64)`（masked CE/KL + 可配 teacher 混合 `λ` + `score` RPS 序数损失），val 选题选超参，`calibration` 硬标签拟合 3 个温度，`test` 只跑一次盲测；支持服务器缓存与本机 `--niq-cache`（可逗号分隔多目录）及 `--eval-only-head` 纯迁移评估 |

### 合规红线

- 数据包附带的 `scripts/distill_jev.py` **不可用于训练或评测对比**：TypeSafe《Master Customer Agreement》§3.3(b) 明确禁止使用 API 或其输出做模型蒸馏、训练模仿模型或开发相似/竞争产品，且 §13.3 使违反 §3.3 的责任不受上限保护、§7 允许立即封号。软标签只使用本地自蒸馏。
- 数据包中 ScienceQA、AI2D（CC BY-NC）、MMBench（学术）、BoolQ（CC BY-SA）等仅用于研究验证；商用部署须替换为自有或可商用授权数据。

### 服务器与本地完整命令顺序

1. 本机导出 niq 参考 token 与图像展开清单（保证服务器 HF processor 输入与 niq 完全一致）：
   ```bash
   niq decision --split train --limit 512 --export-refs /tmp/niq_refs.jsonl
   ```
2. 服务器（AutoDL H20 96G，≥128GB 内存，`/root/autodl-tmp` 数据盘 ≥300GB）环境：
   - 解压数据包 ZIP 到 `/root/autodl-tmp`（得到 `/root/autodl-tmp/systemone_multimodal_v1`），上传 `tools/decision` 与 `/tmp/niq_refs.jsonl`。
   - `export HF_HOME=/root/autodl-tmp/hf_home MODELSCOPE_CACHE=/root/autodl-tmp/ms_cache TMPDIR=/root/autodl-tmp/tmp`，全部缓存指向数据盘。
   - 用 ModelScope 下载官方 BF16 权重到 `/root/autodl-tmp/models/Qwen4-35B-A3B`（约 113.65GB safetensors，校验 `model.safetensors.index.json` 中 `metadata.total_size`）。
   - 创建 `--system-site-packages` 虚拟环境（复用镜像 CUDA torch），`pip install -r requirements.txt`（不含 torch），确认 `transformers >= 5.26` 且能导入 `Qwen4MoeForConditionalGeneration`。
3. 扩容数据（可选但推荐）：
   ```bash
   python3 tools/decision/collect_data.py \
     --pack /root/autodl-tmp/systemone_multimodal_v1 \
     --raw-dir /root/autodl-tmp/data_dl \
     --out-dir /root/autodl-tmp/systemone_expanded
   ```
4. 小样本冒烟测试（必做，正式长跑前先验证 token 对齐、模型结构 hook 与训练导出链路）：
   ```bash
   python3 tools/decision/extract_hidden.py \
     --pack /root/autodl-tmp/systemone_expanded \
     --model-dir /root/autodl-tmp/models/Qwen4-35B-A3B \
     --out-dir /root/autodl-tmp/h_smoke \
     --ref-file /root/autodl-tmp/niq_refs.jsonl \
     --limit-per-split 128
   python3 tools/decision/train_head.py \
     --cache-root /root/autodl-tmp/h_smoke \
     --pack /root/autodl-tmp/systemone_expanded \
     --out-head /root/autodl-tmp/smoke_heads/smoke-general
   ```
   把冒烟产出的 `smoke-general` 头目录下载回本机后用 `niq decision --check-head --decision-head-dir <父目录>` 验证 Rust 端能正常加载计算。冒烟通过后删除 `h_smoke` 与冒烟头目录释放空间。
5. 正式自蒸馏（可选软标签，后台 `tmux` 运行）：
   ```bash
   python3 tools/decision/self_distill.py \
     --pack /root/autodl-tmp/systemone_expanded \
     --model-dir /root/autodl-tmp/models/Qwen4-35B-A3B \
     --out /root/autodl-tmp/teacher_train.jsonl \
     --val-probe 600
   ```
6. 正式 hidden 缓存（canonical 全 4 切分 + train choice 乱序增强 1 遍）：
   ```bash
   python3 tools/decision/extract_hidden.py \
     --pack /root/autodl-tmp/systemone_expanded \
     --model-dir /root/autodl-tmp/models/Qwen4-35B-A3B \
     --out-dir /root/autodl-tmp/h_cache \
     --ref-file /root/autodl-tmp/niq_refs.jsonl \
     --passes canonical,choice_shuffle_0
   ```
7. 训练 BF16 决策头：
   ```bash
   python3 tools/decision/train_head.py \
     --cache-root /root/autodl-tmp/h_cache \
     --pack /root/autodl-tmp/systemone_expanded \
     --teacher-jsonl /root/autodl-tmp/teacher_train.jsonl \
     --out-head /root/autodl-tmp/out_heads/bf16-general \
     --report-dir /root/autodl-tmp/reports/bf16
   ```
   下载 `bf16-general` 的 `head.safetensors` 与 `config.json` 回本机。

### 数据飞轮闭环（日常可选记录 → 人工确认/修正 → 离线重训 → 热重载上线）

平时跑决策服务时按需打开 `--decision-log-dir`（例如指向 NAS 的 `AI/niq/flywheel`）：
- 服务只顺序新增不可变分段 `seg_*.jsonl`（人可读样本与预测元数据）与对应 `.bin`（每题当时的 2048 维 `last_hidden`），把当时的输入图像按 SHA-256 存到 `images/` 子目录。**重训线性头时直接复用记录里的 hidden，不需要再跑 35B 主干**。
- 同一 `state` 派生的多个问题共享同一个 `state_id`（`fw_` 前缀的内容哈希），训练合并时按 `state_id` 哈希 80% 进训练池、20% 进独立留出集 `flywheel_val`，杜绝同一上下文跨集泄漏。与模型指纹不符或 `h_finite=false` 的记录自动跳过并计数报告。

人工复核工具 `tools/decision/flywheel.py`（纯标准库，不需要 numpy/torch）：
```bash
FW_DIR="/path/to/flywheel"
PY=tools/decision/flywheel.py

# 1. 按置信度从低到高列出待复核样本（优先看模型最没把握的难例）
python3 "$PY" --dir "$FW_DIR" list --limit 30 --status pending
python3 "$PY" --dir "$FW_DIR" stats

# 2. 标注：认可预测 / 人工指定正确答案 / 标记不进训练
python3 "$PY" --dir "$FW_DIR" mark <sample_id> --accept
python3 "$PY" --dir "$FW_DIR" mark <sample_id> --gold <正确标签>
python3 "$PY" --dir "$FW_DIR" mark <sample_id> --reject
# 同一个 sample_id 多次标注以最后一条为准；可一次给多个 sample_id 批量 accept/reject

# 3. 导出已确认/修正样本为标准数据集 JSONL（images/criteria/gold/split 全符合 v1 pack 格式）
python3 "$PY" --dir "$FW_DIR" export --out "$FW_DIR/export_reviewed.jsonl"
```

一键合并重训 + 部署 + 在线热重载（线性头不需要重载模型，只原子替换 CPU 头权重）：
```bash
NAS="/path/to/nas/niq"
export PYTHONPATH=~/.cache/niq-offline-pylib
export NIQ_API_KEY="$(cat ~/.local/share/nihility-iq/api_token)"

python3 tools/decision/train_head_numpy.py \
  --cache "$NAS/int6_hidden/v1_canonical_train" \
  --cache "$NAS/int6_hidden/v1_canonical_eval" \
  --flywheel-dir "$NAS/flywheel" \
  --pack "$NAS/dataset/systemone_multimodal_v1" \
  --model-fingerprint "$(cat $NAS/reports/model_fingerprint.txt)" \
  --out-head "$NAS/heads/systemone-general-flywheel" \
  --deploy-dir models/decision-heads/systemone-general \
  --reload-url http://127.0.0.1:8091/v1/systemone/reload \
  --report-dir "$NAS/reports/flywheel_latest"
```
- 报告里的 `metrics_flywheel_val` 是本次合并训练时未参与训练的飞轮留出样本表现，可用于观察你的真实业务分布上是否越训越好；`metrics_test` 仍是公开数据集冻结盲测（只在未破坏防泄漏切分时用于对照）。
- 若 `--reload-url` 调用失败或返回 400，脚本会以非零退出码明确报错（文件仍已写好，可人工检查后再调一次 `POST /v1/systemone/reload`），绝不把未生效说成已生效。

### 路线 A：本机 A770 采 INT6 hidden + NAS 存储 + 离线训头（默认推荐）

部署主干即 niq INT6 主干（专家 INT6、PLE INT8、非专家 BF16），直接在本机 A770 上导出它的最终 hidden，训出的线性头部署零量化域差；同时不依赖 torch，线性头与温度拟合在本机或离线电脑 CPU 上用 numpy BLAS 数秒到几分钟即可完成。

数据目录全部放在 NAS（例如 SMB 共享挂载到本机后的目录 `/mnt/nas/AI/niq`），本机只保留模型权重与最终选用的头权重。`tools/decision/nas/` 下的脚本复制到 `<NAS>/control/` 后通过 `NIQ_REPO`（仓库根目录）、可选 `NIQ_MODEL`（模型目录）指定本机路径；`progress.py` 用 `--nas` 或 `NIQ_NAS_DIR` 指定数据根目录；`flywheel.py` 用 `--dir` 或 `NIQ_FLYWHEEL_DIR` 指定飞轮目录。数据集包放在 `<NAS>/dataset/systemone_multimodal_v1`，本机仓库内可用软链接指过去（`models/systemone_multimodal_v1` 指向 NAS 目录），命令中仍按原相对路径引用即可。

离线 Python 依赖（本机 `python3` 无 pip/venv 时）：
- 把 `numpy`（必需）和 `pyarrow`/`pillow`（仅数据扩容采集需要）通过 `pip --target ~/.cache/niq-offline-pylib` 或离线 wheel 解压安装到该目录，运行时加 `PYTHONPATH=~/.cache/niq-offline-pylib` 即可，不修改系统 Python 包。
- 温度拟合本身纯标准库（`tools/decision/prompting.py`）。

导出本机 INT6 hidden（支持中断后重跑同一命令断点续传；已完成的 shard 直接跳过且不加载 GPU 模型；`--kv-cache-gb 0` 避免往 SSD 写快照）：

```bash
# 1. 先导出评测三切分（val/calibration/test），约 9.2k 条
niq decision -m models/qwen4-35b-a3b --pack models/systemone_multimodal_v1 \
  --split val,calibration,test --shard-size 128 --max-batch 4 \
  --vram-expert-gb 8.0 --ctx 16384 --kv-cache-gb 0 \
  --dump-hidden "<NAS>/int6_hidden/v1_canonical_eval"

# 2. 再导出训练集（全量 37k 或先用 --limit 12000 跑子集）
niq decision -m models/qwen4-35b-a3b --pack models/systemone_multimodal_v1 \
  --split train --shard-size 128 --max-batch 4 \
  --vram-expert-gb 8.0 --ctx 16384 --kv-cache-gb 0 \
  --dump-hidden "<NAS>/int6_hidden/v1_canonical_train"
```

离线训练、校准与盲测（纯 numpy CPU 运行）：

```bash
FP=$(cat "<NAS>/reports/model_fingerprint.txt")  # 模型指纹也可由 niq decision --check-head 输出获得
PYTHONPATH=~/.cache/niq-offline-pylib python3 tools/decision/train_head_numpy.py \
  --cache "<NAS>/int6_hidden/v1_canonical_train" --cache "<NAS>/int6_hidden/v1_canonical_eval" \
  --pack models/systemone_multimodal_v1 \
  --model-fingerprint "$FP" \
  --out-head "<NAS>/heads/systemone-general" \
  --report-dir "<NAS>/reports/np_general"
```

- `train_head_numpy.py` 会跑超参网格（`--lrs`/`--wds`/`--lambdas`/`--w-rps` 可调），按 `val` 宏平均硬标签 CE 选最佳头与早停，在 `calibration` 上用硬标签拟合三题型温度 `T`（黄金分割搜索），最后只在 `test` 上跑一次盲测，输出 `report.json` 与 `temperatures.json`。
- 模型指纹在 `--model-fingerprint` 绑定后，niq 加载头时会核对模型目录指纹，换权重后头不匹配会直接报错。
- 部署到本机：把 `<NAS>/heads/systemone-general/` 的 `head.safetensors` 和 `config.json` 复制到模型目录内 `models/qwen4-35b-a3b/decision-heads/systemone-general/`，`niq serve -m models/qwen4-35b-a3b` 启动即自动加载（目录名 `systemone-general` 即接口 `model` 名，也可用 `--decision-head-dir` 指定其它目录）。
- 有 `--teacher-jsonl`（如自蒸馏产出的软标签）时传给 `--teacher-jsonl` 并配 `--lambdas 0.0,0.3,0.5` 自动由 `val` 指标选择混合比例。
- 已有头评估：`--eval-only-head <头目录>` 跳过训练，直接在 `--cache` 指定的 INT6 hidden 上输出各指标（可用于验证跨主干/跨版本迁移）。
- 若还跑了公开扩容数据集的 hidden（例如 `<NAS>/int6_hidden/expanded_ext_train`），训练时用扩容 pack 作为 `--pack` 并把三个缓存目录逗号分隔一起传入（脚本按 `sample_id` 自动合并去重、按记录 `split` 分组）：
  ```bash
  PYTHONPATH=~/.cache/niq-offline-pylib python3 tools/decision/train_head_numpy.py \
    --cache "<NAS>/int6_hidden/v1_canonical_train" --cache "<NAS>/int6_hidden/v1_canonical_eval" --cache "<NAS>/int6_hidden/expanded_ext_train" \
    --pack models/systemone_expanded \
    --model-fingerprint "$FP" \
    --out-head "<NAS>/heads/systemone-general" \
    --report-dir "<NAS>/reports/np_general"
  ```
- 服务端 `train_head.py`（torch 版）保留给在服务器上缓存 BF16 hidden 时使用；纯本机路线优先用 `train_head_numpy.py`。

### 本机 A770 INT6 域适配

本地 niq 专家为 INT6、PLE 为 INT8，最后一层 hidden 与官方 BF16 存在分布差异。由于线性头极小，直接在本机 INT6 hidden 上重训/微调只需数十秒到几分钟纯 CPU 训练：

```bash
# 1. 导出 INT6 train 子集（约 12,000 条分层随机池）与全部 val/cal/test hidden
niq decision --split train --limit 12000 --max-batch 4 \
  --dump-hidden /tmp/niq_h_train --kv-cache-gb 0
niq decision --split val,calibration,test --max-batch 4 \
  --dump-hidden /tmp/niq_h_eval --kv-cache-gb 0

# 2. 测 BF16 头纯迁移到 INT6 hidden 的表现（有 torch 的环境运行）
python3 tools/decision/train_head.py --niq-cache "/tmp/niq_h_train,/tmp/niq_h_eval" \
  --pack models/systemone_multimodal_v1 --eval-only-head models/decision-heads/bf16-general

# 3. 在 INT6 train hidden 上重训 64 槽线性头并重新拟合温度（--niq-cache 支持逗号分隔多目录）
python3 tools/decision/train_head.py --niq-cache "/tmp/niq_h_train,/tmp/niq_h_eval" \
  --pack models/systemone_multimodal_v1 \
  --model-fingerprint <niq模型指纹，由 niq decision --check-head 输出> \
  --out-head models/decision-heads/systemone-general \
  --report-dir models/decision-heads/reports
```

没有本机 torch 时，将两个 `niq_h_*` 目录用 `scp`/`rsync` 上传到服务器并在服务器运行上述 `train_head.py --niq-cache` 命令，下载生成的 `head.safetensors` 与 `config.json` 回本机 `models/decision-heads/<头名>/` 即可。

## 参考与第三方许可证

- 内核与算子 ABI 参考 Aurex 内核库，热点专家表与异构调度思路参考 [Aila](https://github.com/Blackwood416/Aila)。第三方许可证文本附于 `licenses/`（`Aila-LICENSE`、`Aurex-LICENSE`）。
- 引擎代码采用 [MIT 许可证](../LICENSE)；转换后的模型权重遵循上游 Qwen 模型的 Apache-2.0 许可证。
