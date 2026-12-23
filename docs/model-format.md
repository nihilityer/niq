# 模型格式与权重准备

引擎使用纯标准文件（标准 `safetensors` 分片 + 标准索引与配置），不使用 GGUF，也不使用自定义打包容器。

## 目录布局

模型默认放在 `models/qwen4-35b-a3b/`（已在 `.gitignore` 中排除），通过 `-m / --model <目录>` 指定：

```text
models/qwen4-35b-a3b/
├── config.json                        # 标准 HF config（读取 text_config）
├── generation_config.json             # 标准 HF 生成配置
├── tokenizer.json                     # 标准 HF BPE tokenizer.json
├── tokenizer_config.json              # 标准 HF tokenizer_config（提供 eos/pad token）
├── vocab.json / merges.txt             # 标准 BPE 原始文件（附带保留）
├── chat_template.jinja                # 标准 HF chat 模板（附带保留）
├── preprocessor_config.json           # 官方图像预处理配置（尺寸范围/patch/mean/std）
├── processor_config.json              # 官方 processor 配置
├── model.safetensors.index.json       # 标准 safetensors 索引（weight_map -> 分片文件名）
├── model-00001-of-00033.safetensors   # 文本 safetensors 分片（共 33 个）
└── model-visual.safetensors           # 独立视觉分片，同样登记在同一索引中
```

## 分片内张量布局

分片内张量全部是合法标准 `safetensors` 条目（任何标准 safetensors 读取器均可打开）：

- **非专家主干与 `lm_head`**：官方原始 `BF16` 张量（及少量 `I64` 的 PLE 哈希元数据张量），张量名与官方一致。
- **路由专家（`int6_slab`）**：每层一个 `U8` 张量 `model.language_model.layers.{l}.mlp.experts.int6_slab`，形状 `[256, 2457600]`。每专家占一个固定宽度 `2,457,600` 字节的 slab：
  - `gate_up` 6-bit 对称量化权重（每 4 个权重打包成 3 字节小端 24-bit，偏置 +32）：`1,572,864` 字节；
  - `gate_up` 分组 BF16 scale（每 64 个权重一个 scale，`1024 × 32`）：`65,536` 字节；
  - `down` 6-bit 打包权重（`2048 × 512`）：`786,432` 字节；
  - `down` BF16 scale（`2048 × 8`）：`32,768` 字节。
- **视觉塔（`model-visual.safetensors`）**：333 个官方 `model.visual.*` 原始 `BF16` 张量（27 层 ViT、patch embed、位置嵌入表与 merger），文件名独立、同样登记在标准索引中。
- **PLE n-gram 嵌入（行级 INT8）**：`<ple前缀>ngram_embedding.shard_{i}.int8` 为 `U8` 张量，形状 `[rows, 130]`，每行 128 个 `int8` 权重 + 2 字节小端 `BF16` scale。

## 获取权重

### 直接下载预转换权重（推荐）

已上传至 HuggingFace：[nihilityer/Qwen4-35B-A3B-int6](https://huggingface.co/nihilityer/Qwen4-35B-A3B-int6)（约 52.5 GB，许可证 Apache-2.0）。

```bash
pip install -U huggingface_hub
hf download nihilityer/Qwen4-35B-A3B-int6 --local-dir models/qwen4-35b-a3b
```

### 从官方原始权重自行转换

需要 Python 3 和 `numpy`（仅转换脚本依赖，推理运行不需要 Python）。转换脚本 `tools/weights/prepare_native_model.py` 从官方 `Qwen/Qwen4-35B-A3B` 下载标准 `config.json`/`tokenizer.json`（取官方 `tokenizer-compat/` 下的标准 BPE 文件）与 safetensors 张量，流式量化为专家 INT6 与 PLE 行级 INT8，写成标准 safetensors 分片并最后原子写出 `model.safetensors.index.json`：

```bash
# 全量生成（默认直连 ModelScope；HF 源需 --source huggingface --proxy ...）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --source modelscope --workers 24

# 已生成目录上仅重生成专家 INT6 分片（复用非专家与 PLE 分片，支持任务级断点续传）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --only-experts --workers 24

# 在已有模型目录上补充官方 BF16 视觉塔分片 model-visual.safetensors（并下载 preprocessor_config.json）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --only-vision --workers 16
```
