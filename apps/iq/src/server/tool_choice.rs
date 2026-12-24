//! 工具选择参数解析。

use super::types::ToolChoiceField;
use nihility_iq_engine::tool_call::{ForcedTool, has_tool};

pub struct ResolvedToolChoice {
    pub tools: Option<Vec<serde_json::Value>>,
    pub forced_tool: Option<ForcedTool>,
    pub forced_prefix: Option<String>,
    pub single_tool_only: bool,
}

#[derive(serde::Deserialize)]
struct NamedChoiceFn {
    name: String,
}

#[derive(serde::Deserialize)]
struct NamedChoiceBody {
    #[serde(default)]
    r#type: Option<String>,
    function: NamedChoiceFn,
}

pub fn resolve_tool_choice(
    tools: Option<Vec<serde_json::Value>>,
    choice: Option<&ToolChoiceField>,
) -> Result<ResolvedToolChoice, String> {
    let has_tools = tools.as_deref().is_some_and(|t| !t.is_empty());
    match choice {
        None => Ok(ResolvedToolChoice {
            tools,
            forced_tool: None,
            forced_prefix: None,
            single_tool_only: false,
        }),
        Some(ToolChoiceField::Mode(m)) if m == "auto" => Ok(ResolvedToolChoice {
            tools,
            forced_tool: None,
            forced_prefix: None,
            single_tool_only: false,
        }),
        Some(ToolChoiceField::Mode(m)) if m == "none" => Ok(ResolvedToolChoice {
            tools: None,
            forced_tool: None,
            forced_prefix: None,
            single_tool_only: false,
        }),
        Some(ToolChoiceField::Mode(m)) if m == "required" => {
            if !has_tools {
                return Err("tool_choice=required 需要非空 tools".to_owned());
            }
            Ok(ResolvedToolChoice {
                tools,
                forced_tool: Some(ForcedTool::Any),
                forced_prefix: Some("<tool_call>\n".to_owned()),
                single_tool_only: false,
            })
        }
        Some(ToolChoiceField::Mode(other)) => Err(format!(
            "非法 tool_choice: {other}，支持 auto / none / required"
        )),
        Some(ToolChoiceField::Named(v)) => {
            if !has_tools {
                return Err("指定 tool_choice 函数需要非空 tools".to_owned());
            }
            let body: NamedChoiceBody = serde_json::from_value(v.clone())
                .map_err(|_| "tool_choice 指定函数格式错误".to_owned())?;
            if body.r#type.as_deref().unwrap_or("function") != "function" {
                return Err("tool_choice 的 type 必须为 function".to_owned());
            }
            let name = body.function.name;
            if name.is_empty() || name.contains(['<', '>', '\n', '\r']) {
                return Err("tool_choice 函数名非法".to_owned());
            }
            let arr = tools.as_deref().unwrap_or(&[]);
            if !has_tool(arr, &name) {
                return Err(format!("tool_choice 指定的函数不在 tools 中: {name}"));
            }
            Ok(ResolvedToolChoice {
                tools,
                forced_tool: Some(ForcedTool::Named(name.clone())),
                forced_prefix: Some(format!("<tool_call>\n<function={name}>\n")),
                single_tool_only: true,
            })
        }
    }
}
