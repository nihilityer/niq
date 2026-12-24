//! Qwen4 工具调用解析与流式状态机。

use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";
const FUNC_OPEN: &str = "<function=";
const PARAM_OPEN: &str = "<parameter=";
const MAX_CALL_BUF: usize = 1 << 20;

static CALL_SEQ: AtomicU64 = AtomicU64::new(1);

/// 单个解析出的工具调用。
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    /// 调用编号
    pub id: String,
    /// 函数名
    pub name: String,
    /// 参数对象
    pub arguments: Value,
}

impl ParsedToolCall {
    /// JSON 参数串。
    #[must_use]
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_default()
    }
}

/// 非流式工具解析结果。
#[derive(Debug, Clone)]
pub struct ParsedToolOutput {
    /// 正文内容
    pub content: String,
    /// 工具调用列表
    pub calls: Vec<ParsedToolCall>,
    /// 末尾块未闭合
    pub incomplete: bool,
}

/// 流式工具解析事件。
#[derive(Debug)]
pub enum StreamToolEvent {
    /// 普通正文增量
    Text(String),
    /// 完整工具调用
    Call(ParsedToolCall),
}

#[derive(Debug, Clone, Deserialize)]
struct FuncMeta {
    name: String,
    #[serde(default)]
    parameters: Option<ParamsMeta>,
}

#[derive(Debug, Clone, Deserialize)]
struct ParamsMeta {
    #[serde(default)]
    properties: HashMap<String, PropMeta>,
}

#[derive(Debug, Clone, Deserialize)]
struct PropMeta {
    #[serde(default)]
    r#type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ToolItem {
    #[serde(default)]
    function: Option<FuncMeta>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    parameters: Option<ParamsMeta>,
}

#[derive(Debug, Default)]
struct ToolSchemas {
    map: HashMap<String, HashMap<String, Option<String>>>,
}

impl ToolSchemas {
    fn from_tools(tools: &[Value]) -> Self {
        let mut map = HashMap::new();
        for t in tools {
            let Ok(item) = serde_json::from_value::<ToolItem>(t.clone()) else {
                continue;
            };
            let meta = if let Some(f) = item.function {
                Some(f)
            } else if let Some(name) = item.name {
                Some(FuncMeta {
                    name,
                    parameters: item.parameters,
                })
            } else {
                None
            };
            if let Some(m) = meta {
                let props = m
                    .parameters
                    .map(|p| {
                        p.properties
                            .into_iter()
                            .map(|(k, v)| (k, v.r#type))
                            .collect()
                    })
                    .unwrap_or_default();
                map.insert(m.name, props);
            }
        }
        Self { map }
    }

    fn param_type(&self, func: &str, param: &str) -> Option<&str> {
        self.map
            .get(func)
            .and_then(|m| m.get(param))
            .and_then(Option::as_deref)
    }
}

#[derive(Deserialize)]
struct JsonCall {
    name: String,
    #[serde(default)]
    arguments: Value,
}

/// 反序列化工具参数。
///
/// # Errors
/// JSON 字符串参数语法非法时返回反序列化错误。
pub fn deserialize_arguments<'de, D>(deserializer: D) -> Result<Value, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Value::deserialize(deserializer)?;
    match v {
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return Ok(Value::Object(Map::new()));
            }
            serde_json::from_str(t).map_err(serde::de::Error::custom)
        }
        Value::Null => Ok(Value::Object(Map::new())),
        other => Ok(other),
    }
}

fn convert_value(raw: &str, ty: Option<&str>) -> Value {
    match ty {
        Some("string") => Value::String(raw.to_owned()),
        Some("integer" | "number" | "boolean" | "object" | "array") => {
            serde_json::from_str::<Value>(raw.trim())
                .unwrap_or_else(|_| Value::String(raw.to_owned()))
        }
        _ => {
            let t = raw.trim();
            let looks_json = t.starts_with('{')
                || t.starts_with('[')
                || matches!(t, "true" | "false" | "null")
                || (t.parse::<i64>().is_ok() || t.parse::<f64>().is_ok());
            if looks_json
                && let Ok(v) = serde_json::from_str::<Value>(t)
                && !v.is_string()
            {
                return v;
            }
            Value::String(raw.to_owned())
        }
    }
}

fn parse_inner(inner: &str, schemas: &ToolSchemas) -> Option<(String, Value)> {
    let s = inner.trim();
    if s.starts_with('{') {
        let jc: JsonCall = serde_json::from_str(s).ok()?;
        let args = match jc.arguments {
            Value::Object(m) => Value::Object(m),
            Value::String(text) => {
                serde_json::from_str::<Value>(text.trim()).unwrap_or(Value::Object(Map::new()))
            }
            _ => Value::Object(Map::new()),
        };
        if jc.name.trim().is_empty() {
            return None;
        }
        return Some((jc.name.trim().to_owned(), args));
    }

    let rest = s.strip_prefix(FUNC_OPEN)?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim();
    if name.is_empty() {
        return None;
    }
    let mut tail = &rest[gt + 1..];
    let mut args = Map::new();
    while let Some(ppos) = tail.find(PARAM_OPEN) {
        let after_p = &tail[ppos + PARAM_OPEN.len()..];
        let Some(pgt) = after_p.find('>') else {
            break;
        };
        let pname = after_p[..pgt].trim();
        let val_start_all = &after_p[pgt + 1..];
        let val_start = val_start_all
            .strip_prefix("\r\n")
            .or_else(|| val_start_all.strip_prefix('\n'))
            .unwrap_or(val_start_all);
        let (raw_val, consumed) = if let Some(et) = val_start.find("\n</parameter>") {
            (&val_start[..et], &val_start[et + "\n</parameter>".len()..])
        } else {
            let et = val_start.find("</parameter>")?;
            (
                val_start[..et].trim_end_matches(['\r', '\n']),
                &val_start[et + "</parameter>".len()..],
            )
        };
        if pname.is_empty() {
            return None;
        }
        let ty = schemas.param_type(name, pname);
        args.insert(pname.to_owned(), convert_value(raw_val, ty));
        tail = consumed;
    }
    Some((name.to_owned(), Value::Object(args)))
}

fn make_id() -> String {
    let seq = CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    format!("call_{nanos:016x}{seq:04x}")
}

fn tool_schemas(tools: Option<&[Value]>) -> Option<ToolSchemas> {
    tools.filter(|t| !t.is_empty()).map(ToolSchemas::from_tools)
}

/// 解析完整生成文本中的工具调用块。
#[must_use]
pub fn parse_output(content: &str, tools: Option<&[Value]>) -> ParsedToolOutput {
    let Some(schemas) = tool_schemas(tools) else {
        return ParsedToolOutput {
            content: content.to_owned(),
            calls: Vec::new(),
            incomplete: false,
        };
    };

    let mut calls = Vec::new();
    let mut first_pos: Option<usize> = None;
    let mut rest = content;
    let mut offset = 0usize;
    let mut incomplete = false;

    while let Some(open_rel) = rest.find(OPEN_TAG) {
        let open_abs = offset + open_rel;
        let inner_start_rel = open_rel + OPEN_TAG.len();
        let after_open = &rest[inner_start_rel..];
        if let Some(close_rel) = after_open.find(CLOSE_TAG) {
            if first_pos.is_none() {
                first_pos = Some(open_abs);
            }
            if let Some((name, args)) = parse_inner(&after_open[..close_rel], &schemas) {
                calls.push(ParsedToolCall {
                    id: make_id(),
                    name,
                    arguments: args,
                });
            }
            let step = inner_start_rel + close_rel + CLOSE_TAG.len();
            rest = &rest[step..];
            offset += step;
        } else {
            incomplete = true;
            break;
        }
    }

    if calls.is_empty() {
        let fallback = parse_fallback(content, &schemas);
        if !fallback.calls.is_empty() {
            return fallback;
        }
        return ParsedToolOutput {
            content: content.to_owned(),
            calls: Vec::new(),
            incomplete,
        };
    }

    let pre = first_pos.map_or("", |p| &content[..p]);
    ParsedToolOutput {
        content: pre.to_owned(),
        calls,
        incomplete,
    }
}

fn parse_fallback(content: &str, schemas: &ToolSchemas) -> ParsedToolOutput {
    let Some(fpos) = content.find(FUNC_OPEN) else {
        return ParsedToolOutput {
            content: content.to_owned(),
            calls: Vec::new(),
            incomplete: false,
        };
    };
    let mut calls = Vec::new();
    let mut rest = &content[fpos..];
    while let Some(end) = rest.find("</function>") {
        let block = &rest[..end + "</function>".len()];
        if let Some((name, args)) = parse_inner(block, schemas) {
            calls.push(ParsedToolCall {
                id: make_id(),
                name,
                arguments: args,
            });
        }
        let next = &rest[end + "</function>".len()..];
        rest = match next.find(FUNC_OPEN) {
            Some(np) if !next[..np].contains(OPEN_TAG) => &next[np..],
            _ => "",
        };
        if rest.is_empty() {
            break;
        }
    }
    let text = content[..fpos].to_owned();
    if calls.is_empty() {
        return ParsedToolOutput {
            content: content.to_owned(),
            calls,
            incomplete: false,
        };
    }
    ParsedToolOutput {
        content: text,
        calls,
        incomplete: false,
    }
}

/// 增量工具调用流解析器。
#[derive(Debug)]
pub struct ToolStreamParser {
    buf: String,
    in_call: bool,
    emitted: bool,
    failed_tail: bool,
    after_call: bool,
    schemas: Option<ToolSchemas>,
}

impl ToolStreamParser {
    /// 构造流解析器。
    #[must_use]
    pub fn new(tools: Option<&[Value]>) -> Self {
        Self {
            buf: String::new(),
            in_call: false,
            emitted: false,
            failed_tail: false,
            after_call: false,
            schemas: tool_schemas(tools),
        }
    }

    /// 是否启用了工具解析。
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.schemas.is_some()
    }

    /// 是否输出过调用。
    #[must_use]
    pub const fn emitted_calls(&self) -> bool {
        self.emitted
    }

    /// 推送文本增量。
    pub fn push(&mut self, delta: &str) -> Vec<StreamToolEvent> {
        self.buf.push_str(delta);
        self.drain(false)
    }

    /// 结束并冲刷事件。
    pub fn finish(&mut self) -> (Vec<StreamToolEvent>, bool) {
        let events = self.drain(true);
        let truncated_call = self.in_call || self.failed_tail;
        if self.in_call {
            self.in_call = false;
            self.buf.clear();
            self.failed_tail = true;
        }
        (events, truncated_call)
    }

    fn drain(&mut self, final_call: bool) -> Vec<StreamToolEvent> {
        let mut out = Vec::new();
        if self.schemas.is_none() {
            if !self.buf.is_empty() {
                out.push(StreamToolEvent::Text(std::mem::take(&mut self.buf)));
            }
            return out;
        }
        loop {
            if !self.in_call {
                if self.after_call {
                    let t = self.buf.trim_start_matches(['\r', '\n', ' ']);
                    if t.is_empty() {
                        if final_call {
                            self.buf.clear();
                        }
                        break;
                    }
                    if OPEN_TAG.starts_with(t) {
                        break;
                    }
                }
                if let Some(pos) = self.buf.find(OPEN_TAG) {
                    let pre: String = self.buf.drain(..pos).collect();
                    if !pre.is_empty() && !(self.after_call && pre.trim().is_empty()) {
                        out.push(StreamToolEvent::Text(pre));
                    }
                    self.buf.drain(..OPEN_TAG.len());
                    self.in_call = true;
                    continue;
                }
                let hold = if final_call {
                    0
                } else {
                    open_tag_hold_len(&self.buf)
                };
                let emit_len = self.buf.len().saturating_sub(hold);
                if emit_len > 0 {
                    let text: String = self.buf.drain(..emit_len).collect();
                    self.after_call = false;
                    out.push(StreamToolEvent::Text(text));
                }
                break;
            }

            if let Some(close_pos) = self.buf.find(CLOSE_TAG) {
                let inner: String = self.buf.drain(..close_pos).collect();
                self.buf.drain(..CLOSE_TAG.len());
                self.in_call = false;
                self.after_call = true;
                let parsed = self.schemas.as_ref().and_then(|sc| parse_inner(&inner, sc));
                if let Some((name, args)) = parsed {
                    self.emitted = true;
                    out.push(StreamToolEvent::Call(ParsedToolCall {
                        id: make_id(),
                        name,
                        arguments: args,
                    }));
                }
                continue;
            }
            if self.buf.len() > MAX_CALL_BUF {
                self.in_call = false;
                self.failed_tail = true;
                let text = std::mem::take(&mut self.buf);
                out.push(StreamToolEvent::Text(text));
            }
            break;
        }
        out
    }
}

fn open_tag_hold_len(buf: &str) -> usize {
    let max_k = (OPEN_TAG.len() - 1).min(buf.len());
    for k in (1..=max_k).rev() {
        let start = buf.len() - k;
        if !buf.is_char_boundary(start) {
            continue;
        }
        if OPEN_TAG.starts_with(&buf[start..]) {
            return k;
        }
    }
    0
}
