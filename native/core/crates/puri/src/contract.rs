use std::collections::HashMap;
use std::time::Duration;

use puripuly_messages::Map;
use serde_json::{Value, json};

use crate::context::DESCRIPTIONS;
use crate::fields::FIELDS;
use crate::machine::DECIDE_MS;
use crate::routing::Decision;
use crate::tools::{self, ACTIONS};

pub const DECIDES_WITHIN: Duration = Duration::from_millis(DECIDE_MS);

pub fn tools(choices: &Value) -> Option<String> {
    let schemas = tools::schemas(choices)?;
    let listed = schemas.into_iter().map(|(name, description, schema)| {
        json!({
            "type": "function",
            "name": name,
            "description": description,
            "strict": false,
            "parameters": share(accepted(schema)),
        })
    });
    Some(source("appTools", &listed.collect()))
}

pub fn contexts() -> String {
    let listed = DESCRIPTIONS
        .iter()
        .map(|(name, description)| json!({ "name": name, "description": description }));
    source("contextModules", &listed.collect())
}

pub fn actions() -> Vec<[&'static str; 3]> {
    let named = |action: &tools::Action| [action.family, action.key, action.value];
    ACTIONS.iter().map(named).collect()
}

pub fn setting_paths() -> impl Iterator<Item = (&'static str, &'static str)> {
    let paths = FIELDS.iter().map(|field| (field.name, field.path));
    paths.filter(|(_, path)| !path.is_empty())
}

pub fn decision(answer: &Map) -> Value {
    let decision = Decision::read(answer);
    json!({
        "route": decision.route,
        "effort": decision.effort,
        "source": decision.source,
        "reason": decision.reason,
        "context_modules": decision.modules,
        "context_relation": decision.relation.as_str(),
    })
}

fn source(name: &str, listed: &Value) -> String {
    format!("export const {name} = {listed:#};\n")
}

fn accepted(schema: Value) -> Value {
    match schema {
        Value::Object(schema) => schema
            .into_iter()
            .filter(|(name, _)| name != "uniqueItems")
            .map(|(name, given)| (name, accepted(given)))
            .collect(),
        Value::Array(items) => items.into_iter().map(accepted).collect(),
        given => given,
    }
}

fn parts(schema: &Value) -> impl Iterator<Item = (Option<&String>, &Value)> {
    let named = schema.get("properties").and_then(Value::as_object);
    let named = named.into_iter().flatten();
    let items = schema.get("items").filter(|items| items.is_object());
    named
        .map(|(name, part)| (Some(name), part))
        .chain(items.map(|items| (None, items)))
}

fn sorted(schema: &Value) -> String {
    match schema {
        Value::Object(schema) => {
            let mut names: Vec<_> = schema.iter().collect();
            names.sort_unstable_by_key(|(name, _)| name.as_str());
            let named = names
                .into_iter()
                .map(|(name, given)| format!("{}:{}", json!(name), sorted(given)));
            format!("{{{}}}", named.collect::<Vec<_>>().join(","))
        }
        Value::Array(items) => {
            let items: Vec<_> = items.iter().map(sorted).collect();
            format!("[{}]", items.join(","))
        }
        given => given.to_string(),
    }
}

struct Repeated {
    text: String,
    name: String,
    schema: Value,
    times: usize,
}

fn count(
    schema: &Value,
    name: Option<&String>,
    found: &mut Vec<Repeated>,
    places: &mut HashMap<String, usize>,
) {
    for (field, part) in parts(schema) {
        let name = field.or(name);
        if part.get("$ref").is_none() {
            let text = sorted(part);
            let at = *places.entry(text).or_insert_with_key(|text| {
                found.push(Repeated {
                    text: text.clone(),
                    name: name.cloned().unwrap_or_default(),
                    schema: part.clone(),
                    times: 0,
                });
                found.len() - 1
            });
            found[at].times += 1;
        }
        count(part, name, found, places);
    }
}

fn replace(schema: &mut Value, text: &str, reference: &Value) {
    let mut each = |part: &mut Value| {
        if sorted(part) == text {
            *part = reference.clone();
        } else {
            replace(part, text, reference);
        }
    };
    if let Some(Value::Object(named)) = schema.get_mut("properties") {
        named.values_mut().for_each(&mut each);
    }
    if let Some(items) = schema.get_mut("items").filter(|items| items.is_object()) {
        each(items);
    }
}

fn share(mut schema: Value) -> Value {
    let mut definitions = Map::new();
    loop {
        let mut found = Vec::new();
        count(&schema, None, &mut found, &mut HashMap::new());
        let mut best: Option<(i64, String, Repeated)> = None;
        for repeated in found {
            let mut name = match repeated.name.as_str() {
                "source" => "language".to_owned(),
                "secondary_target" => "optional_language".to_owned(),
                "peer_stt.provider" => "stt_provider".to_owned(),
                name => name.replace('.', "_"),
            };
            while definitions.contains_key(&name) {
                name.push('_');
            }
            let reference = format!(r##"{{"$ref":"#/$defs/{name}"}}"##);
            let size = |text: &str| text.chars().count() as i64;
            let times = repeated.times as i64;
            let saved =
                (times - 1) * size(&repeated.text) - times * size(&reference) - size(&name) - 3;
            if saved > 0 && best.as_ref().is_none_or(|(most, ..)| saved > *most) {
                best = Some((saved, name, repeated));
            }
        }
        let Some((_, name, repeated)) = best else {
            break;
        };
        let reference = json!({ "$ref": format!("#/$defs/{name}") });
        replace(&mut schema, &repeated.text, &reference);
        definitions.insert(name, repeated.schema);
    }
    if !definitions.is_empty() {
        schema["$defs"] = definitions.into();
    }
    schema
}
