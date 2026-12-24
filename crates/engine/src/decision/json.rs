//! 保序 JSON 工具。

use serde::de::DeserializeOwned;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

use crate::error::EngineError;

/// 保序 JSON 值。
#[derive(Debug, Clone, PartialEq)]
pub enum JVal {
    /// 空值
    Null,
    /// 布尔值
    Bool(bool),
    /// 数值
    Num(serde_json::Number),
    /// 字符串
    Str(String),
    /// 数组
    Arr(Vec<Self>),
    /// 保序对象
    Obj(Vec<(String, Self)>),
}

impl JVal {
    /// 解析 JSON。
    ///
    /// # Errors
    /// 语法错误时报错。
    pub fn from_json_str(s: &str) -> Result<Self, EngineError> {
        serde_json::from_str(s).map_err(EngineError::from)
    }

    /// 取字符串引用。
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// 取 f64 数值。
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => n.as_f64(),
            _ => None,
        }
    }

    /// 对象按键取值。
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct JValVisitor;

impl<'de> Visitor<'de> for JValVisitor {
    type Value = JVal;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON 值")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(JVal::Null)
    }

    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(JVal::Bool(v))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(JVal::Num(serde_json::Number::from(v)))
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(JVal::Num(serde_json::Number::from(v)))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        let n = serde_json::Number::from_f64(v).ok_or_else(|| E::custom("非法浮点数"))?;
        Ok(JVal::Num(n))
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(JVal::Str(v.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(JVal::Str(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = seq.next_element()? {
            out.push(v);
        }
        Ok(JVal::Arr(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out: Vec<(String, JVal)> = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, JVal>()? {
            if let Some((_, old)) = out.iter_mut().find(|(ek, _)| ek == &k) {
                *old = v;
            } else {
                out.push((k, v));
            }
        }
        Ok(JVal::Obj(out))
    }
}

impl<'de> Deserialize<'de> for JVal {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(JValVisitor)
    }
}

impl Serialize for JVal {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => s.serialize_unit(),
            Self::Bool(v) => s.serialize_bool(*v),
            Self::Num(n) => n.serialize(s),
            Self::Str(v) => s.serialize_str(v),
            Self::Arr(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for it in items {
                    seq.serialize_element(it)?;
                }
                seq.end()
            }
            Self::Obj(pairs) => {
                let mut m = s.serialize_map(Some(pairs.len()))?;
                for (k, v) in pairs {
                    m.serialize_entry(k, v)?;
                }
                m.end()
            }
        }
    }
}

/// 保序键值序列。
#[derive(Debug, Clone, PartialEq)]
pub struct MapEntries<T>(pub Vec<(String, T)>);

impl<T: Serialize> Serialize for MapEntries<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

struct MapEntriesVisitor<T>(std::marker::PhantomData<T>);

impl<'de, T: DeserializeOwned> Visitor<'de> for MapEntriesVisitor<T> {
    type Value = MapEntries<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON 对象")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out: Vec<(String, T)> = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, T>()? {
            if let Some((_, old)) = out.iter_mut().find(|(ek, _)| ek == &k) {
                *old = v;
            } else {
                out.push((k, v));
            }
        }
        Ok(MapEntries(out))
    }
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for MapEntries<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_map(MapEntriesVisitor(std::marker::PhantomData))
    }
}

fn push_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dumps_into(v: &JVal, out: &mut String) {
    match v {
        JVal::Null => out.push_str("null"),
        JVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JVal::Num(n) => out.push_str(&n.to_string()),
        JVal::Str(s) => push_escaped_str(out, s),
        JVal::Arr(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dumps_into(it, out);
            }
            out.push(']');
        }
        JVal::Obj(pairs) => {
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_escaped_str(out, k);
                out.push_str(": ");
                dumps_into(val, out);
            }
            out.push('}');
        }
    }
}

/// 空格分隔序列化。
#[must_use]
pub fn python_json_dumps(v: &JVal) -> String {
    let mut out = String::new();
    dumps_into(v, &mut out);
    out
}

/// 剔除资产引用字段。
#[must_use]
pub fn strip_asset_refs(v: &JVal, asset_keys: &[String]) -> JVal {
    match v {
        JVal::Str(s) if asset_keys.iter().any(|k| k == s) => JVal::Str(String::new()),
        JVal::Obj(pairs) => {
            let kept: Vec<(String, JVal)> = pairs
                .iter()
                .filter(
                    |(_, val)| !matches!(val, JVal::Str(s) if asset_keys.iter().any(|k| k == s)),
                )
                .cloned()
                .collect();
            if kept.is_empty() && !pairs.is_empty() {
                JVal::Str(String::new())
            } else {
                JVal::Obj(kept)
            }
        }
        other => other.clone(),
    }
}
