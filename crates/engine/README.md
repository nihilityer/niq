# nihility-iq-engine

面向 Intel Arc DG2（A770）的纯 Rust 推理引擎库，适用于 Qwen4 MoE 模型（专家 INT6、PLE INT8、非专家 BF16 的混合精度格式）。可作为库直接嵌入外部程序，不绑定任何 HTTP 服务。

## 核心能力

- `Engine::load(EngineConfig)`：加载模型目录（标准 `safetensors` 分片 + `config.json` + `tokenizer.json` 等），构建连续批调度器（单进程内多任务并发 prefill / decode）。
- `enqueue_job(EngineJobSpec)`：提交文本/多模态生成任务或决策任务，通过 `std::sync::mpsc` 通道流式接收 `EngineEvent`（正文、思考增量、决策结果、完成统计或失败原因）。
- 共享状态前缀：`EngineJobSpec.state_prefix_len` 指定共享前缀 token 长度（向下 64 对齐保存快照），决策任务与普通生成任务均可从同一 `state` 前缀快照恢复，避免重复 prefill。
- 决策线性头：`decision::DecisionHead::load_all` 加载离线训练的小线性头，通过 `DecisionJobSpec` 一次前向直接输出 `noul`（是非概率）、`choice`（选项分布）或 `score`（等级分布）；`set_decision_heads` / `reload_decision_heads` 支持热重载与模型指纹校验。
- JSON Schema 约束生成：`EngineJobSpec.json_schema` 传入 `serde_json::Value` 格式的 JSON Schema，基于 `llguidance` 词级掩码保证输出严格符合 Schema；`json_schema` 为 `None` 时正常采样。
- 工具调用与对话模板：`chat`、`tool_call` 模块提供 Qwen4 chat 模板渲染与流式工具调用解析；`tokenizer` 模块独立提供分词封装。
- 数据飞轮：`flywheel::FlywheelLogger` 可将决策样本的上下文、图像原始字节、`last_hidden` 与预测结果异步写入不可变分段日志，供离线复核后重训线性头。
- 前缀 KV 快照持久化：`EngineConfig.kv_cache_dir` / `kv_cache_gb` 开启 SSD 快照缓存，支持跨会话前缀恢复。

## 运行要求

- Intel Arc DG2 GPU，系统存在可用的 Level Zero 用户态运行时（`libze_loader.so.1` / `ze_loader.dll`）。
- 模型目录内包含非线性头所需的 `hidden` 维度匹配的离线决策头（未加载决策头时纯生成任务不受影响）。
