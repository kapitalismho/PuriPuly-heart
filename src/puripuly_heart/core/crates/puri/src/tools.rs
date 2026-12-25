use std::sync::LazyLock;

use puripuly_messages::Map;
use serde_json::{Value, json};

use crate::fields;
use crate::provider::{self, PROVIDERS};
use crate::{context, privacy};

pub(crate) const FAMILIES: [(&str, &str, &str); 6] = [
    (
        "read_app",
        "topic",
        "Observe current app state without UI or runtime effects.",
    ),
    (
        "set_app",
        "target",
        "Set an existing runtime switch; no saved settings change.",
    ),
    (
        "probe_app",
        "target",
        "Run an isolated scoped check, not live pipeline repair or output delivery.",
    ),
    (
        "retry_app",
        "target",
        "Retry existing application recovery through its resource owner.",
    ),
    (
        "open_app",
        "view",
        "Stage existing app controls; staging is not display, click, verification or readiness.",
    ),
    (
        "manage_proposal",
        "action",
        "Create or withdraw a user card, never approve or send it.",
    ),
];
const PROMPTS_SECTION: [&str; 5] = ["api", "general", "overlay", "photo", "prompts"];
const LONGEST_TEXT: u64 = 4096;
const MOST_ITEMS: u64 = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Handler {
    Context,
    Query(&'static str),
    Command(&'static str, &'static [(&'static str, &'static str)]),
    Card(&'static str),
    Settings,
    Setup,
    Navigation,
    Operation,
    Report,
    Withdraw,
}

#[derive(Debug)]
pub(crate) struct Action {
    pub family: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    pub handler: Handler,
    fields: Vec<(&'static str, Value)>,
    optional: &'static [&'static str],
    guidance: &'static str,
}

pub(crate) static ACTIONS: LazyLock<Vec<Action>> = LazyLock::new(actions);

fn text(longest: u64) -> Value {
    json!({ "type": "string", "minLength": 1, "maxLength": longest })
}

fn one_of(choices: impl IntoIterator<Item = &'static str>) -> Value {
    json!({ "type": "string", "enum": choices.into_iter().collect::<Vec<_>>() })
}

fn actions() -> Vec<Action> {
    let mut names: Vec<_> = PROVIDERS.iter().map(|provider| provider.id).collect();
    names.sort_unstable();
    let provider = one_of(names);
    let switch = json!({ "type": "boolean" });
    let mut actions = Vec::new();
    let mut add = |family: &'static str, value, handler, fields, optional, guidance| {
        let known = FAMILIES.iter().find(|(name, _, _)| *name == family);
        actions.push(Action {
            family,
            key: known.map_or("target", |(_, key, _)| key),
            value,
            handler,
            fields,
            optional,
            guidance,
        });
    };
    for topic in context::TOPICS {
        if topic != "diagnostics" {
            add("read_app", topic, Handler::Context, vec![], &[], "");
        }
    }
    let filters = vec![
        ("diagnostic_id", text(64)),
        ("operation_id", text(64)),
        ("after", json!({ "type": "integer", "minimum": 0 })),
    ];
    let optional = &["diagnostic_id", "operation_id", "after"][..];
    add(
        "read_app",
        "diagnostics",
        Handler::Context,
        filters,
        optional,
        "",
    );
    for (topic, query) in [
        ("gpu", "gpu.status"),
        ("models", "models.status"),
        ("auth", "auth.status"),
        ("peer_consent", "consent.peer_translation"),
    ] {
        add("read_app", topic, Handler::Query(query), vec![], &[], "");
    }
    let named = || vec![("provider", provider.clone())];
    add(
        "read_app",
        "provider_setup",
        Handler::Setup,
        named(),
        &[],
        "",
    );
    add(
        "read_app",
        "operation",
        Handler::Operation,
        vec![("operation_id", text(64))],
        &[],
        "Retained receipt; resolve pending/uncertain work by its identity, not resubmission.",
    );
    let own = &[("channel", "self")][..];
    let peer = &[("channel", "peer")][..];
    for (target, command, binding) in [
        ("capture.self", "capture.set", own),
        ("capture.peer", "capture.set", peer),
        ("translation", "translation.set", &[][..]),
        ("overlay", "overlay.set", &[][..]),
    ] {
        let fields = vec![("enabled", switch.clone())];
        add(
            "set_app",
            target,
            Handler::Command(command, binding),
            fields,
            &[],
            "",
        );
    }
    for (family, target, command, binding, guidance) in [
        (
            "probe_app",
            "recognition.self",
            "recognition.probe",
            own,
            "",
        ),
        (
            "probe_app",
            "recognition.peer",
            "recognition.probe",
            peer,
            "",
        ),
        (
            "probe_app",
            "translation.self",
            "translation.probe",
            own,
            "",
        ),
        (
            "probe_app",
            "translation.peer",
            "translation.probe",
            peer,
            "",
        ),
        (
            "probe_app",
            "microphone",
            "audio.diagnose",
            &[][..],
            "Self microphone routes only: local capture/VAD, no Peer loopback or recognition; no settings change.",
        ),
        (
            "probe_app",
            "managed_access",
            "accounts.managed.refresh",
            &[][..],
            "Whether the selected managed credential is still usable; no translation request",
        ),
        (
            "retry_app",
            "audio",
            "audio.retry",
            &[][..],
            "Restarts only a faulted Peer app/process capture shown as retry_available; otherwise rejected and nothing restarts",
        ),
        (
            "retry_app",
            "osc_discovery",
            "osc.discovery.retry",
            &[][..],
            "",
        ),
        (
            "retry_app",
            "gpu_activation",
            "models.retry",
            &[("backend", "gpu")][..],
            "",
        ),
    ] {
        add(
            family,
            target,
            Handler::Command(command, binding),
            vec![],
            &[],
            guidance,
        );
    }
    add("open_app", "accounts", Handler::Context, vec![], &[], "");
    add(
        "open_app",
        "provider_setup",
        Handler::Setup,
        named(),
        &[],
        "",
    );
    add(
        "open_app",
        "settings",
        Handler::Navigation,
        vec![
            ("section", one_of(PROMPTS_SECTION)),
            ("provider", provider.clone()),
        ],
        &["provider"],
        "",
    );
    add(
        "manage_proposal",
        "settings",
        Handler::Settings,
        vec![("changes", json!({ "type": "object" }))],
        &[],
        "Sparse changes only; absent fields stay unchanged, never null placeholders.",
    );
    add(
        "manage_proposal",
        "report",
        Handler::Report,
        vec![("summary", text(2000))],
        &[],
        "Offers a send button; upload requires the user's click.",
    );
    let accounts = one_of(["qq", "discord", "openrouter", "chatgpt"]);
    add(
        "manage_proposal",
        "auth.logout",
        Handler::Card("auth.logout"),
        vec![("provider", accounts)],
        &[],
        "",
    );
    let reset = Handler::Card("overlay.position.reset");
    add(
        "manage_proposal",
        "overlay.position.reset",
        reset,
        vec![],
        &[],
        "",
    );
    add(
        "manage_proposal",
        "secrets.delete",
        Handler::Card("secrets.delete"),
        vec![("name", one_of(context::SECRETS))],
        &[],
        "",
    );
    add(
        "manage_proposal",
        "withdraw",
        Handler::Withdraw,
        vec![("card_id", text(64))],
        &[],
        "Only the matching pending card; accepted application work is not cancelled.",
    );
    actions
}

impl Action {
    pub fn schema(&self, changes: Option<&Value>) -> Value {
        let mut properties = Map::new();
        properties.insert(self.key.into(), one_of([self.value]));
        for (name, schema) in &self.fields {
            let schema = match changes {
                Some(changes) if self.handler == Handler::Settings => changes,
                _ => schema,
            };
            properties.insert((*name).into(), schema.clone());
        }
        let needed = self.fields.iter().map(|(name, _)| *name);
        let needed = needed.filter(|name| !self.optional.contains(name));
        let required: Vec<_> = std::iter::once(self.key).chain(needed).collect();
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    }

    pub fn signature(&self) -> String {
        if self.fields.is_empty() {
            return self.value.to_owned();
        }
        let named = self.fields.iter().map(|(name, _)| {
            let mark = if self.optional.contains(name) {
                "?"
            } else {
                ""
            };
            format!("{name}{mark}")
        });
        format!("{}({})", self.value, named.collect::<Vec<_>>().join(", "))
    }

    pub fn accepts(&self, mut arguments: Map) -> Option<Map> {
        if self.handler != Handler::Settings && !fits(&arguments.clone().into(), &self.schema(None))
        {
            return None;
        }
        arguments.shift_remove(self.key);
        if self.handler == Handler::Settings {
            arguments.shift_remove("summary");
        }
        Some(arguments)
    }

    pub fn problem(&self, arguments: &Map, changes: &Value) -> Option<String> {
        let mut arguments = arguments.clone();
        arguments.insert(self.key.into(), self.value.into());
        problem(&arguments.into(), &self.schema(Some(changes)), "")
    }

    pub fn wrong(&self, problem: &str) -> String {
        format!("Use {}; {problem}.", self.signature())
    }
}

pub(crate) fn select(family: &str, arguments: &Map) -> Option<&'static Action> {
    ACTIONS.iter().find(|action| {
        action.family == family
            && arguments.get(action.key).and_then(Value::as_str) == Some(action.value)
    })
}

pub(crate) fn schemas(choices: &Value) -> Option<Vec<(&'static str, String, Value)>> {
    let changes = settings_schema(choices)?;
    let described = FAMILIES.iter().map(|(family, key, purpose)| {
        let actions: Vec<_> = ACTIONS
            .iter()
            .filter(|action| action.family == *family)
            .collect();
        let names: Vec<_> = actions.iter().map(|action| action.value).collect();
        let mut properties = Map::new();
        properties.insert((*key).into(), one_of(names));
        for action in &actions {
            for (name, schema) in &action.fields {
                let schema = match action.handler {
                    Handler::Settings => &changes,
                    _ => schema,
                };
                properties.entry(*name).or_insert_with(|| schema.clone());
            }
        }
        let shared = |name: &&String| {
            *name == key
                || actions.iter().all(|action| {
                    let mut fields = action.fields.iter();
                    fields.any(|(field, _)| field == name)
                        && !action.optional.contains(&name.as_str())
                })
        };
        let required: Vec<_> = properties.keys().filter(shared).cloned().collect();
        let told = actions.iter().map(|action| match action.guidance {
            "" => action.signature(),
            guidance => format!("{}. {}", action.signature(), guidance.trim_end_matches('.')),
        });
        let told = told.collect::<Vec<_>>().join("; ");
        let description =
            format!("{purpose} Arguments: {told}. Supply only the selected action's fields.");
        let schema = json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        });
        (*family, description, schema)
    });
    Some(described.collect())
}

pub(crate) fn settings_schema(choices: &Value) -> Option<Value> {
    let schemas = choices.get("field_schemas")?;
    let mut names: Vec<_> = fields::editable().map(|field| field.name).collect();
    names.push("languages");
    names.sort_unstable();
    let mut properties = Map::new();
    for name in names {
        let open = fields::find(name).is_some_and(|field| field.kind.offers_what_is_there());
        let schema = match open {
            true => json!({ "type": "string" }),
            false => schema(choices, schemas.get(name)?)?,
        };
        properties.insert(name.into(), schema);
    }
    Some(json!({
        "type": "object",
        "properties": properties,
        "required": [],
        "additionalProperties": false,
    }))
}

fn listed<'a>(choices: &'a Value, pointer: &Value) -> Option<&'a Value> {
    let mut parts = pointer.as_str()?.trim_start_matches('/').split('/');
    parts.try_fold(choices, |found, part| found.get(part))
}

fn schema(choices: &Value, source: &Value) -> Option<Value> {
    let kind = source.get("type")?.as_str()?;
    if kind == "object" {
        let mut properties = Map::new();
        if let Some(Value::Object(members)) = source.get("properties") {
            for (name, member) in members {
                properties.insert(name.clone(), schema(choices, member)?);
            }
        } else if let Some(keys) = source.get("key_choices") {
            let by_key = source.get("value_choices_by_key")?.as_str()?;
            for name in listed(choices, keys)?.as_array()? {
                let name = name.as_str()?;
                let member = json!({ "type": "string", "choices": format!("{by_key}/{name}") });
                properties.insert(name.into(), schema(choices, &member)?);
            }
        }
        return Some(json!({
            "type": "object",
            "properties": properties,
            "required": [],
            "additionalProperties": false,
        }));
    }
    let mut result = Map::new();
    if kind == "array<string>" {
        let mut items = json!({ "type": "string" });
        if let Some(pointer) = source.get("items") {
            items["enum"] = listed(choices, pointer)?.clone();
        }
        result.insert("type".into(), "array".into());
        result.insert("items".into(), items);
        for (given, name) in [
            ("min_items", "minItems"),
            ("max_items", "maxItems"),
            ("unique", "uniqueItems"),
        ] {
            if let Some(bound) = source.get(given) {
                result.insert(name.into(), bound.clone());
            }
        }
        return Some(result.into());
    }
    let kind = match kind {
        "optional-string" => "string",
        kind @ ("string" | "boolean" | "integer" | "number") => kind,
        _ => return None,
    };
    result.insert("type".into(), kind.into());
    for bound in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
        if let Some(given) = source.get(bound) {
            result.insert(bound.into(), given.clone());
        }
    }
    if let Some(pointer) = source.get("choices") {
        let mut offered = match listed(choices, pointer)? {
            Value::Object(groups) => {
                let mut offered = Vec::new();
                for given in groups.values().filter_map(Value::as_array).flatten() {
                    if !offered.contains(given) {
                        offered.push(given.clone());
                    }
                }
                offered
            }
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::Object(option) => option.get("value").cloned().unwrap_or_default(),
                    item => item.clone(),
                })
                .collect(),
            _ => return None,
        };
        let none = Value::from("");
        if source.get("empty_allowed") == Some(&true.into()) && !offered.contains(&none) {
            offered.push(none);
        }
        result.insert("enum".into(), offered.into());
    }
    Some(result.into())
}

fn fits(value: &Value, schema: &Value) -> bool {
    let bound = |name: &str| schema.get(name).and_then(Value::as_f64);
    let length = |name: &str, otherwise| {
        let given = schema.get(name).and_then(Value::as_u64);
        given.unwrap_or(otherwise)
    };
    if let Some(Value::Array(choices)) = schema.get("enum")
        && !choices.contains(value)
    {
        return false;
    }
    match (schema.get("type").and_then(Value::as_str), value) {
        (Some("string"), Value::String(text)) => {
            let size = text.chars().count() as u64;
            (length("minLength", 0)..=length("maxLength", LONGEST_TEXT)).contains(&size)
                && !privacy::has_key(text)
        }
        (Some("boolean"), Value::Bool(_)) => true,
        (Some(kind @ ("integer" | "number")), Value::Number(number)) => {
            let given = number.as_f64().unwrap_or(f64::NAN);
            (kind == "number" || !number.is_f64())
                && given.is_finite()
                && bound("minimum").is_none_or(|least| given >= least)
                && bound("maximum").is_none_or(|most| given <= most)
                && bound("exclusiveMinimum").is_none_or(|least| given > least)
                && bound("exclusiveMaximum").is_none_or(|most| given < most)
        }
        (Some("array"), Value::Array(items)) => {
            let size = items.len() as u64;
            let unique = schema.get("uniqueItems") == Some(&true.into());
            let repeated = |(at, item): (usize, &Value)| items[..at].contains(item);
            (length("minItems", 0)..=length("maxItems", MOST_ITEMS)).contains(&size)
                && schema
                    .get("items")
                    .is_none_or(|schema| items.iter().all(|item| fits(item, schema)))
                && !(unique && items.iter().enumerate().any(repeated))
        }
        (Some("object"), Value::Object(given)) => {
            let known = |name: &str| schema.get("properties")?.get(name);
            let mut given = given.iter();
            given.all(|(name, item)| known(name).is_some_and(|schema| fits(item, schema)))
                && missing(value, schema).is_none()
        }
        _ => false,
    }
}

fn missing<'a>(value: &Value, schema: &'a Value) -> Option<&'a str> {
    let mut required = schema.get("required")?.as_array()?.iter();
    required.find_map(|name| name.as_str().filter(|name| value.get(name).is_none()))
}

fn problem(value: &Value, schema: &Value, path: &str) -> Option<String> {
    if fits(value, schema) {
        return None;
    }
    let properties = schema.get("properties");
    if let (Value::Object(given), Some(properties)) = (value, properties) {
        for name in given.keys() {
            if properties.get(name).is_some() {
                continue;
            }
            let nested = name
                .split_once('.')
                .filter(|(parent, child)| !child.is_empty() && properties.get(parent).is_some());
            return Some(match nested {
                Some((parent, child)) => format!(
                    "{path}{name} is not a field; nest it as {path}{parent}: {{{child}: ...}}"
                ),
                None => format!("remove {path}{name}, which is not a field of this action"),
            });
        }
        if let Some(name) = missing(value, schema) {
            return Some(format!("add {path}{name}"));
        }
        let mut each = given.iter();
        let inner = each
            .find_map(|(name, item)| problem(item, &properties[name], &format!("{path}{name}.")));
        if inner.is_some() {
            return inner;
        }
    }
    let name = match path.trim_end_matches('.') {
        "" => "arguments",
        name => name,
    };
    Some(match value {
        Value::Null => format!("omit {name} instead of sending null"),
        _ => format!("{name} has an unsupported value"),
    })
}

pub(crate) fn rejected(code: &str, explanation: &str) -> Value {
    json!({ "status": "rejected", "error": { "code": code, "explanation": explanation } })
}

pub(crate) fn setup(provider: &provider::Provider, navigated: Option<&Value>) -> Value {
    let mut result = json!({ "status": "available" });
    if let Value::Object(described) = provider.describe() {
        for (name, given) in described {
            result[name] = given;
        }
    }
    result["link_rendered"] = false.into();
    result["link_opened"] = false.into();
    result["field_visibility"] = "not_observed".into();
    result["completion_observable"] = false.into();
    result["last_navigation"] = navigated.cloned().unwrap_or_default();
    result
}
