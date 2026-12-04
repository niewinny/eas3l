//! Strict source JSON: duplicate keys are rejected at every nesting level.
use crate::{Result, SketchError};
use serde::{
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::Value;
use std::fmt;

pub struct StrictValue(pub Value);
const MAX_SOURCE_DEPTH: usize = 128;

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        StrictValueSeed { depth: 0 }.deserialize(d)
    }
}

/// The depth belongs to this traversal, including Python containers which may
/// contain cycles. No thread-global state or Python recursion guard is needed.
struct StrictValueSeed {
    depth: usize,
}
impl<'de> DeserializeSeed<'de> for StrictValueSeed {
    type Value = StrictValue;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Self::Value, D::Error> {
        if self.depth > MAX_SOURCE_DEPTH {
            return Err(de::Error::custom("source value nesting exceeds 128 levels"));
        }
        struct StrictValueVisitor {
            depth: usize,
        }
        impl<'de> Visitor<'de> for StrictValueVisitor {
            type Value = StrictValue;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("finite source JSON with unique object keys")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Bool(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(v.into()))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(v.into()))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<StrictValue, E> {
                serde_json::Number::from_f64(v)
                    .map(|n| StrictValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("nonfinite source number"))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(v.into()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(v.into()))
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Null))
            }
            fn visit_none<E: de::Error>(self) -> std::result::Result<StrictValue, E> {
                Ok(StrictValue(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<StrictValue, A::Error> {
                let mut values = vec![];
                while let Some(StrictValue(v)) = a.next_element_seed(StrictValueSeed {
                    depth: self.depth + 1,
                })? {
                    values.push(v);
                }
                Ok(StrictValue(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<StrictValue, A::Error> {
                let mut values = serde_json::Map::new();
                while let Some(key) = a.next_key::<String>()? {
                    let StrictValue(value) = a.next_value_seed(StrictValueSeed {
                        depth: self.depth + 1,
                    })?;
                    if values.insert(key.clone(), value).is_some() {
                        return Err(de::Error::custom(format!("duplicate JSON key: {key}")));
                    }
                }
                Ok(StrictValue(Value::Object(values)))
            }
        }
        d.deserialize_any(StrictValueVisitor { depth: self.depth })
    }
}
pub fn from_json<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    // RawValue checks JSON syntax without first rounding numeric tokens through
    // serde_json's ordinary Value parser. Keep that parser unchanged for 3D
    // clients: their frozen inputs must not acquire a workspace-wide feature.
    let raw = serde_json::from_str::<Box<serde_json::value::RawValue>>(text)
        .map_err(|e| SketchError::new("INVALID_JSON", e.to_string()))?;
    let value = raw_source_value(raw.get(), 0)
        .map_err(|e| SketchError::new("INVALID_JSON", e.to_string()))?;
    serde_json::from_value(value).map_err(|e| SketchError::new("INVALID_SCHEMA", e.to_string()))
}

fn raw_source_value(text: &str, depth: usize) -> serde_json::Result<Value> {
    if depth > MAX_SOURCE_DEPTH {
        return Err(de::Error::custom("source JSON nesting exceeds 128 levels"));
    }
    let text = text.trim();
    match text.as_bytes().first().copied() {
        Some(b'{') => {
            struct ObjectVisitor {
                depth: usize,
            }
            impl<'de> Visitor<'de> for ObjectVisitor {
                type Value = Value;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a source JSON object")
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> std::result::Result<Value, A::Error> {
                    let mut result = serde_json::Map::new();
                    while let Some((key, raw)) =
                        map.next_entry::<String, Box<serde_json::value::RawValue>>()?
                    {
                        if result.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate JSON key: {key}")));
                        }
                        let value = raw_source_value(raw.get(), self.depth + 1)
                            .map_err(de::Error::custom)?;
                        result.insert(key, value);
                    }
                    Ok(Value::Object(result))
                }
            }
            let mut parser = serde_json::Deserializer::from_str(text);
            let value = (&mut parser).deserialize_map(ObjectVisitor { depth })?;
            parser.end()?;
            Ok(value)
        }
        Some(b'[') => {
            struct ArrayVisitor {
                depth: usize,
            }
            impl<'de> Visitor<'de> for ArrayVisitor {
                type Value = Value;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a source JSON array")
                }
                fn visit_seq<A: SeqAccess<'de>>(
                    self,
                    mut sequence: A,
                ) -> std::result::Result<Value, A::Error> {
                    let mut result = vec![];
                    while let Some(raw) =
                        sequence.next_element::<Box<serde_json::value::RawValue>>()?
                    {
                        result.push(
                            raw_source_value(raw.get(), self.depth + 1)
                                .map_err(de::Error::custom)?,
                        );
                    }
                    Ok(Value::Array(result))
                }
            }
            let mut parser = serde_json::Deserializer::from_str(text);
            let value = (&mut parser).deserialize_seq(ArrayVisitor { depth })?;
            parser.end()?;
            Ok(value)
        }
        Some(b'"') => serde_json::from_str::<String>(text).map(Value::String),
        Some(b't' | b'f') => serde_json::from_str::<bool>(text).map(Value::Bool),
        Some(b'n') => serde_json::from_str::<()>(text).map(|()| Value::Null),
        Some(b'-' | b'0'..=b'9') => {
            // Keep integral schema/ID/revision fields integral. Signed zero
            // remains a float so saved source coordinates retain its sign bit.
            if text != "-0" && !text.contains(['.', 'e', 'E']) {
                if text.starts_with('-') {
                    if let Ok(value) = text.parse::<i64>() {
                        return Ok(value.into());
                    }
                } else if let Ok(value) = text.parse::<u64>() {
                    return Ok(value.into());
                }
            }
            let value = text.parse::<f64>().map_err(de::Error::custom)?;
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .ok_or_else(|| de::Error::custom("nonfinite source number"))
        }
        _ => Err(de::Error::custom("invalid source JSON value")),
    }
}
pub fn to_json<T: Serialize>(value: &T) -> Result<String> {
    // Value's default ordered map gives deterministic key order independently
    // of Rust struct declaration order. Source validation rejects nonfinite data.
    serde_json::to_value(value)
        .and_then(|v| serde_json::to_string(&v))
        .map_err(|e| SketchError::new("INVALID_JSON", e.to_string()))
}
