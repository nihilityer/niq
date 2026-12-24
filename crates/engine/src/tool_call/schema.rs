//! 工具 schema 索引。

use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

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
pub(super) struct ToolSchemas {
    map: HashMap<String, HashMap<String, Option<String>>>,
}

impl ToolSchemas {
    pub(super) fn from_tools(tools: &[Value]) -> Self {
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

    pub(super) fn contains(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub(super) fn param_type(&self, func: &str, param: &str) -> Option<&str> {
        self.map
            .get(func)
            .and_then(|m| m.get(param))
            .and_then(Option::as_deref)
    }
}
