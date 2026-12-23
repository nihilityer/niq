# HTTP 服务接口与图像输入

启动 OpenAI 兼容服务（默认监听 `127.0.0.1:8091`）：

```bash
niq serve -m models/qwen4-35b-a3b --port 8091 --model-id qwen4-35b-a3b
```

## 接口一览

- `GET /health`：健康检查。
- `GET /v1/models`：模型列表。
- `POST /v1/chat/completions`：对话补全（支持 `stream` SSE 流式、`enable_thinking` / `reasoning_effort` 思考控制、`max_tokens` / `max_completion_tokens` 等字段）。
- `POST /v1/completions`：文本补全。
- `GET /metrics`：运行指标（累计提示/生成 token、prefill/decode 吞吐等）。

通过 `--api-key <key>` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证（请求头 `Authorization: Bearer <key>`）。

## 多模态消息格式

`/v1/chat/completions` 的 `messages[].content` 支持字符串或 OpenAI 多模态数组：

- 文本块：`{"type": "text", "text": "图中写了什么？"}`
- 图像块：`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`（兼容扁平形式 `{"type": "image", "url": "..."}`）

图片来源支持：
- base64 `data:` URL；
- 本地文件路径或 `file://` 路径。

暂不支持远程 `http(s)://` 图片 URL，请先下载到本地或转成 base64 `data:` URL。图像解码支持 PNG 与 JPEG。
