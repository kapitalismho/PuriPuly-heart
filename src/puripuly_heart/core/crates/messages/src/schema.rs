use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use serde_json::{Map, Value, json};

use crate::renderer::{FromRenderer, RENDERER_CONTRACT, ToRenderer};
use crate::session::PROTOCOL_VERSION;

const PREFIX: &str = "#/$defs/";

static DEFINITIONS: LazyLock<Map<String, Value>> = LazyLock::new(crate::definitions);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invalid {
    pub path: String,
    pub rule: String,
}

impl Invalid {
    pub(crate) fn new(path: &str, rule: impl Into<String>) -> Self {
        let path = if path.is_empty() { "$" } else { path };
        Self {
            path: path.to_owned(),
            rule: rule.into(),
        }
    }
}

impl fmt::Display for Invalid {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.path, self.rule)
    }
}

impl std::error::Error for Invalid {}

pub trait Described {
    fn describe(definitions: &mut Definitions) -> Value;
}

#[derive(Default)]
pub struct Definitions {
    all: Map<String, Value>,
    pending: HashSet<&'static str>,
}

impl Definitions {
    pub(crate) fn define(
        &mut self,
        name: &'static str,
        build: impl FnOnce(&mut Self) -> Value,
    ) -> Value {
        if !self.all.contains_key(name) && self.pending.insert(name) {
            let schema = build(self);
            self.pending.remove(name);
            self.all.insert(name.to_owned(), schema);
        }
        json!({ "$ref": format!("{PREFIX}{name}") })
    }

    pub(crate) fn tagged<T: Described>(&mut self, tag: &str, value: &str) -> Value {
        let reference = T::describe(self);
        let object = reference["$ref"]
            .as_str()
            .and_then(|path| self.all.get_mut(path.trim_start_matches(PREFIX)))
            .expect("a tagged message is an object of its own");
        *object = with_tag(object.take(), tag, value);
        reference
    }

    pub(crate) fn members<T: Described + ?Sized>(&mut self) -> Value {
        let mut inner = Self::default();
        let reference = T::describe(&mut inner);
        let object = reference["$ref"]
            .as_str()
            .and_then(|path| inner.all.shift_remove(path.trim_start_matches(PREFIX)))
            .expect("a tagged message is an object of its own");
        for (name, schema) in inner.all {
            self.all.entry(name).or_insert(schema);
        }
        object
    }

    pub(crate) fn finish(self) -> Map<String, Value> {
        self.all
    }
}

pub(crate) fn with_tag(mut object: Value, tag: &str, value: &str) -> Value {
    let mut properties = Map::from_iter([(tag.to_owned(), json!({ "const": value }))]);
    if let Value::Object(rest) = object["properties"].take() {
        properties.extend(rest);
    }
    let mut required = vec![Value::from(tag)];
    if let Value::Array(rest) = object["required"].take() {
        required.extend(rest);
    }
    object["properties"] = properties.into();
    object["required"] = required.into();
    object["additionalProperties"] = false.into();
    object
}

pub(crate) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

pub(crate) struct Object {
    description: Option<&'static str>,
    properties: Map<String, Value>,
    required: Vec<&'static str>,
}

impl Object {
    pub(crate) fn new(description: Option<&'static str>) -> Self {
        Self {
            description,
            properties: Map::new(),
            required: Vec::new(),
        }
    }

    pub(crate) fn required(&mut self, name: &'static str, schema: Value) {
        self.required.push(name);
        self.optional(name, schema);
    }

    pub(crate) fn optional(&mut self, name: &'static str, schema: Value) {
        self.properties.insert(name.to_owned(), schema);
    }

    pub(crate) fn finish(self) -> Value {
        let mut schema = described(self.description, json!({ "type": "object" }));
        schema["properties"] = self.properties.into();
        if !self.required.is_empty() {
            schema["required"] = self.required.into();
        }
        schema["additionalProperties"] = false.into();
        schema
    }
}

pub(crate) fn described(description: Option<&'static str>, schema: Value) -> Value {
    match description {
        Some(text) => with_rules(json!({ "description": text }), schema),
        None => schema,
    }
}

pub(crate) fn with_rules(mut schema: Value, rules: Value) -> Value {
    if let (Value::Object(schema), Value::Object(rules)) = (&mut schema, rules) {
        schema.extend(rules);
    }
    schema
}

macro_rules! plain {
    ($($name:literal: $($kind:ty),+;)*) => {
        $($(impl Described for $kind {
            fn describe(_: &mut Definitions) -> Value {
                json!({ "type": $name })
            }
        })+)*
    };
}

plain! {
    "string": String, str, PathBuf;
    "boolean": bool;
    "integer": i64, i32, u64, u32, u16, u8, usize;
    "number": f64, serde_json::Number;
    "object": Map<String, Value>;
}

impl<T: Described + ?Sized> Described for Arc<T> {
    fn describe(definitions: &mut Definitions) -> Value {
        T::describe(definitions)
    }
}

impl<T: Described> Described for Box<T> {
    fn describe(definitions: &mut Definitions) -> Value {
        T::describe(definitions)
    }
}

impl<T: Described> Described for Vec<T> {
    fn describe(definitions: &mut Definitions) -> Value {
        <[T]>::describe(definitions)
    }
}

impl<T: Described> Described for [T] {
    fn describe(definitions: &mut Definitions) -> Value {
        json!({ "type": "array", "items": T::describe(definitions) })
    }
}

impl<T: Described> Described for BTreeMap<String, T> {
    fn describe(definitions: &mut Definitions) -> Value {
        json!({ "type": "object", "additionalProperties": T::describe(definitions) })
    }
}

impl<T: Described> Described for Option<T> {
    fn describe(definitions: &mut Definitions) -> Value {
        let mut schema = T::describe(definitions);
        match schema.get("type") {
            Some(Value::String(name)) if schema.get("enum").is_none() => {
                schema["type"] = json!([name, "null"]);
                schema
            }
            _ => json!({ "anyOf": [schema, { "type": "null" }] }),
        }
    }
}

macro_rules! wire_name {
    ($field:ident) => {
        stringify!($field)
    };
    ($field:ident, $name:literal) => {
        $name
    };
}

macro_rules! description {
    () => {
        None
    };
    ($text:literal) => {
        Some($text)
    };
}

macro_rules! shown {
    () => {
        true
    };
    (private) => {
        false
    };
}

macro_rules! objects {
    ($(
        $(#[$meta:meta])*
        struct $name:ident $(as $wire:literal)? $(($description:literal))? $([$privacy:ident])? {
            $($field:ident $(= $key:literal)?: $kind:ty $([$($rule:tt)*])?,)*
        } $(optional {
            $($option:ident $(= $option_key:literal)?: $option_kind:ty $([$($option_rule:tt)*])?,)*
        })? $(defaulted {
            $($default:ident: $default_kind:ty,)*
        })?
    )*) => {$(
        $(#[$meta])*
        #[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            $($(#[serde(rename = $key)])? pub $field: $kind,)*
            $($(
                #[serde(default, skip_serializing_if = "Option::is_none")]
                $(#[serde(rename = $option_key)])?
                pub $option: Option<$option_kind>,
            )*)?
            $($(
                #[serde(default, skip_serializing_if = "crate::schema::is_default")]
                pub $default: $default_kind,
            )*)?
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                #[allow(unused_mut)]
                let mut shown = formatter.debug_struct(stringify!($name));
                if shown!($($privacy)?) {
                    $(shown.field(stringify!($field), &self.$field);)*
                    $($(shown.field(stringify!($option), &self.$option);)*)?
                    $($(shown.field(stringify!($default), &self.$default);)*)?
                    shown.finish()
                } else {
                    shown.finish_non_exhaustive()
                }
            }
        }

        impl $crate::schema::Described for $name {
            fn describe(definitions: &mut $crate::schema::Definitions) -> serde_json::Value {
                definitions.define(wire_name!($name $(, $wire)?), |_definitions| {
                    #[allow(unused_mut)]
                    let mut object = $crate::schema::Object::new(description!($($description)?));
                    $(object.required(
                        wire_name!($field $(, $key)?),
                        $crate::schema::with_rules(
                            <$kind as $crate::schema::Described>::describe(_definitions),
                            serde_json::json!({ $($($rule)*)? }),
                        ),
                    );)*
                    $($(object.optional(
                        wire_name!($option $(, $option_key)?),
                        $crate::schema::with_rules(
                            <$option_kind as $crate::schema::Described>::describe(_definitions),
                            serde_json::json!({ $($($option_rule)*)? }),
                        ),
                    );)*)?
                    $($(object.optional(
                        stringify!($default),
                        <$default_kind as $crate::schema::Described>::describe(_definitions),
                    );)*)?
                    object.finish()
                })
            }
        }
    )*};
}

macro_rules! names {
    ($($name:ident { $($variant:ident = $text:literal,)* })*) => {$(
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash,
            serde::Serialize, serde::Deserialize,
        )]
        pub enum $name {
            $(#[serde(rename = $text)] $variant,)*
        }

        impl $name {
            pub const ALL: &[Self] = &[$(Self::$variant),*];

            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $text,)*
                }
            }

            pub fn parse(name: &str) -> Option<Self> {
                match name {
                    $($text => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    )*};
}

macro_rules! inline_names {
    ($(enum $name:ident $list:tt)*) => {$(
        names!($name $list);

        impl $crate::schema::Described for $name {
            fn describe(_: &mut $crate::schema::Definitions) -> serde_json::Value {
                serde_json::json!({ "type": "string", "enum": Self::ALL })
            }
        }
    )*};
}

macro_rules! defined_names {
    ($(enum $name:ident $(($description:literal))? { $($list:tt)* })*) => {$(
        names!($name { $($list)* });

        impl $crate::schema::Described for $name {
            fn describe(definitions: &mut $crate::schema::Definitions) -> serde_json::Value {
                definitions.define(stringify!($name), |_| {
                    $crate::schema::described(
                        description!($($description)?),
                        serde_json::json!({ "type": "string", "enum": Self::ALL }),
                    )
                })
            }
        }
    )*};
}

macro_rules! tagged_union {
    ($name:ident by $tag:literal { $($variant:ident($kind:ident) = $value:literal,)* }) => {
        #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(tag = $tag)]
        pub enum $name {
            $(#[serde(rename = $value)] $variant($kind),)*
        }

        $(impl From<$kind> for $name {
            fn from(value: $kind) -> Self {
                Self::$variant(value)
            }
        })*

        impl $crate::schema::Described for $name {
            fn describe(definitions: &mut $crate::schema::Definitions) -> serde_json::Value {
                definitions.define(stringify!($name), |definitions| {
                    serde_json::json!({ "oneOf": [
                        $(definitions.tagged::<$kind>($tag, $value)),*
                    ] })
                })
            }
        }
    };
}

macro_rules! variant_members {
    ($definitions:ident) => {
        $crate::schema::Object::new(None).finish()
    };
    ($definitions:ident, $kind:ty) => {
        $definitions.members::<$kind>()
    };
    ($definitions:ident, { $($field:ident: $kind:ty,)* }) => {{
        let mut object = $crate::schema::Object::new(None);
        $(object.required(
            stringify!($field),
            <$kind as $crate::schema::Described>::describe($definitions),
        );)*
        object.finish()
    }};
}

macro_rules! tagged_lines {
    ($(
        enum $name:ident by $tag:literal {
            $($variant:ident $(($kind:ty))? $({ $($field:ident: $field_kind:ty,)* })? = $value:literal,)*
        }
    )*) => {$(
        #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(tag = $tag)]
        pub enum $name {
            $(
                #[serde(rename = $value)]
                $variant $(($kind))? $({ $($field: $field_kind,)* })?,
            )*
        }

        impl $crate::schema::Described for $name {
            fn describe(definitions: &mut $crate::schema::Definitions) -> serde_json::Value {
                definitions.define(stringify!($name), |definitions| {
                    let variants: Vec<serde_json::Value> = vec![$({
                        let members = variant_members!(
                            definitions $(, $kind)? $(, { $($field: $field_kind,)* })?
                        );
                        definitions.define(concat!(stringify!($name), stringify!($variant)), |_| {
                            $crate::schema::with_tag(members, $tag, $value)
                        })
                    }),*];
                    serde_json::json!({ "oneOf": variants })
                })
            }
        }
    )*};
}

const NOTICE: &str = "One JSON object per line. Generated by scripts/protocol/generate.py from src/puripuly_heart/core/crates/messages. Do not edit.";

pub fn renderer_document() -> Value {
    let mut definitions = Definitions::default();
    ToRenderer::describe(&mut definitions);
    FromRenderer::describe(&mut definitions);
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PuriPuly Heart caption renderer lines",
        "description": NOTICE,
        "x-contract": RENDERER_CONTRACT,
        "$defs": Value::Object(definitions.finish()),
    })
}

pub fn document() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PuriPuly Heart client protocol",
        "description": NOTICE,
        "x-protocol": PROTOCOL_VERSION,
        "$defs": Value::Object(DEFINITIONS.clone()),
    })
}

pub fn check(definition: &str, value: &Value) -> Result<(), Invalid> {
    check_schema(&DEFINITIONS[definition], value, "")
}

fn resolve(mut schema: &Value) -> &Value {
    while let Some(path) = schema.get("$ref").and_then(Value::as_str) {
        schema = &DEFINITIONS[path.trim_start_matches(PREFIX)];
    }
    schema
}

fn matches(expected: &str, value: &Value) -> bool {
    match expected {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "integer" => value.is_i64(),
        "number" => value.is_number(),
        _ => value.is_null(),
    }
}

fn check_schema(schema: &Value, value: &Value, path: &str) -> Result<(), Invalid> {
    let schema = resolve(schema);
    for part in items(schema, "allOf") {
        check_schema(part, value, path)?;
    }
    if let Some(options) = schema.get("oneOf").or_else(|| schema.get("anyOf")) {
        check_options(options.as_array().into_iter().flatten(), value, path)?;
    }
    if schema.get("const").is_some_and(|only| only != value) {
        return Err(Invalid::new(path, "unexpected value"));
    }
    if schema.get("enum").is_some() && !items(schema, "enum").any(|name| name == value) {
        return Err(Invalid::new(path, "unsupported value"));
    }
    match schema.get("type") {
        Some(Value::String(name)) if !matches(name, value) => {
            return Err(Invalid::new(path, format!("expected {name}")));
        }
        Some(Value::Array(names)) => {
            let names: Vec<_> = names.iter().filter_map(Value::as_str).collect();
            if !names.iter().any(|name| matches(name, value)) {
                return Err(Invalid::new(
                    path,
                    format!("expected {}", names.join(" or ")),
                ));
            }
        }
        _ => {}
    }
    match value {
        Value::Object(value) => check_object(schema, value, path),
        Value::Array(value) => check_array(schema, value, path),
        Value::String(value) => check_length(
            schema,
            ("minLength", "too short"),
            ("maxLength", "too long"),
            || value.chars().count() as u64,
            path,
        ),
        Value::Number(value) => {
            let below = |bound: &Value| value.as_f64() < bound.as_f64();
            let above = |bound: &Value| value.as_f64() > bound.as_f64();
            if schema.get("minimum").is_some_and(below) || schema.get("maximum").is_some_and(above)
            {
                return Err(Invalid::new(path, "out of range"));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn items<'a>(schema: &'a Value, name: &str) -> impl Iterator<Item = &'a Value> {
    schema
        .get(name)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

fn check_length(
    schema: &Value,
    (minimum, short): (&str, &str),
    (maximum, long): (&str, &str),
    length: impl Fn() -> u64,
    path: &str,
) -> Result<(), Invalid> {
    let bound = |name| schema.get(name).and_then(Value::as_u64);
    if bound(minimum).is_some_and(|minimum| length() < minimum) {
        return Err(Invalid::new(path, short));
    }
    if bound(maximum).is_some_and(|maximum| length() > maximum) {
        return Err(Invalid::new(path, long));
    }
    Ok(())
}

fn check_options<'a>(
    options: impl Iterator<Item = &'a Value>,
    value: &Value,
    path: &str,
) -> Result<(), Invalid> {
    let mut failure = None;
    for option in options {
        let kind = resolve(option).pointer("/properties/type/const");
        if kind.is_some() && value.get("type") != kind {
            continue;
        }
        match check_schema(option, value, path) {
            Ok(()) => return Ok(()),
            Err(invalid) if kind.is_some() => return Err(invalid),
            Err(invalid) => failure = failure.or(Some(invalid)),
        }
    }
    Err(failure.unwrap_or_else(|| Invalid::new(path, "no matching form")))
}

fn check_object(schema: &Value, value: &Map<String, Value>, path: &str) -> Result<(), Invalid> {
    for name in items(schema, "required").filter_map(Value::as_str) {
        if !value.contains_key(name) {
            return Err(Invalid::new(path, format!("missing {name}")));
        }
    }
    let properties = schema.get("properties");
    let extra = schema.get("additionalProperties");
    for (name, item) in value {
        let rule = match properties.and_then(|properties| properties.get(name)) {
            Some(rule) => rule,
            None if extra == Some(&Value::Bool(false)) => {
                return Err(Invalid::new(path, "unknown field"));
            }
            None => match extra {
                Some(rule) if rule.is_object() => rule,
                _ => continue,
            },
        };
        let child = if path.is_empty() {
            name.clone()
        } else {
            format!("{path}.{name}")
        };
        check_schema(rule, item, &child)?;
    }
    Ok(())
}

fn check_array(schema: &Value, value: &[Value], path: &str) -> Result<(), Invalid> {
    check_length(
        schema,
        ("minItems", "too few items"),
        ("maxItems", "too many items"),
        || value.len() as u64,
        path,
    )?;
    if schema.get("uniqueItems").is_some()
        && value
            .iter()
            .map(Value::to_string)
            .collect::<HashSet<_>>()
            .len()
            != value.len()
    {
        return Err(Invalid::new(path, "repeated item"));
    }
    if let Some(rule) = schema.get("items") {
        for (index, item) in value.iter().enumerate() {
            check_schema(rule, item, &format!("{path}[{index}]"))?;
        }
    }
    Ok(())
}
