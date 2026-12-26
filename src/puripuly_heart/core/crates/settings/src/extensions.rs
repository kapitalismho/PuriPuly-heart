use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::{Invalid, PhotoState, Settings};

const SECRET_FRAGMENTS: [&str; 12] = [
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "body",
    "credential_value",
    "password",
    "payload",
    "private_key",
    "raw",
    "secret",
    "token",
];

const FREE_FORM: [&str; 8] = [
    "intent.presets",
    "intent.translation.connection_history",
    "intent.local_llm.extra_body",
    "intent.stt.custom_terms",
    "intent.stt.custom.extra",
    "intent.photo.extra_body",
    "verifier_context",
    "verifier_evidence",
];

const RETIRED: [(&[&str], &[&str]); 11] = [
    (&["managed_identity"], &REFERRAL),
    (&["managed_connection"], &REFERRAL),
    (&["intent", "overlay"], &["speaker_transition_mode"]),
    (&["intent", "desktop_audio"], &["smart_turn_enabled"]),
    (&["intent", "prompts"], &["system_prompt"]),
    (
        &["intent", "translation"],
        &[
            "cerebras",
            "gemini",
            "fallback",
            "fallback_selection_alias",
            "openrouter_fallback_selection_alias",
        ],
    ),
    (&["intent", "stt"], &["rolling_enabled"]),
    (&["intent", "peer_stt"], &["rolling_enabled"]),
    (&["state", "managed_connection"], &REFERRAL),
    (
        &["state", "provider_verification"],
        &["cerebras", "google", "gemini_transcribe"],
    ),
    (&[], &["system_prompt"]),
];

const REFERRAL: [&str; 7] = [
    "referral_id",
    "referral_source",
    "talk_together_pass",
    "pass_status",
    "invite_count",
    "invite_limit",
    "referral_bonus_applied",
];

static KNOWN: LazyLock<Map<String, Value>> =
    LazyLock::new(|| match Settings::default().to_json() {
        Value::Object(mut known) => {
            known["state"]["photo"] = json!(PhotoState::default());
            known
        }
        _ => Map::new(),
    });

pub(crate) fn plain_name(name: &str) -> String {
    static WORDS: LazyLock<[(Regex, &str); 3]> = LazyLock::new(|| {
        [
            ("([A-Z]+)([A-Z][a-z])", "${1}_${2}"),
            ("([a-z0-9])([A-Z])", "${1}_${2}"),
            ("[^a-zA-Z0-9]+", "_"),
        ]
        .map(|(pattern, into)| (Regex::new(pattern).expect("fixed pattern"), into))
    });
    let mut name = name.trim().to_owned();
    for (pattern, into) in WORDS.iter() {
        if let std::borrow::Cow::Owned(changed) = pattern.replace_all(&name, *into) {
            name = changed;
        }
    }
    name.trim_matches('_').to_lowercase()
}

pub(crate) fn is_secret_name(name: &str) -> bool {
    let name = plain_name(name);
    SECRET_FRAGMENTS
        .iter()
        .any(|fragment| name.contains(fragment))
}

fn holds_secret_name(value: &Value) -> bool {
    match value {
        Value::Object(values) => values
            .iter()
            .any(|(name, value)| is_secret_name(name) || holds_secret_name(value)),
        Value::Array(values) => values.iter().any(holds_secret_name),
        _ => false,
    }
}

pub(crate) fn check_shape(raw: &Map<String, Value>) -> Result<(), Invalid> {
    fn walk(raw: &Map<String, Value>, known: &Map<String, Value>) -> bool {
        known
            .iter()
            .all(|(name, known)| match (raw.get(name), known) {
                (Some(Value::Object(raw)), Value::Object(known)) => walk(raw, known),
                (Some(_), Value::Object(_)) => false,
                _ => true,
            })
    }
    if walk(raw, &KNOWN) {
        Ok(())
    } else {
        Err(Invalid("section"))
    }
}

pub(crate) fn unknown_keys(raw: &Map<String, Value>) -> Result<Map<String, Value>, Invalid> {
    fn walk(
        raw: &Map<String, Value>,
        known: &Map<String, Value>,
        path: &str,
    ) -> Map<String, Value> {
        let mut unknown = Map::new();
        for (name, value) in raw {
            if is_secret_name(name) {
                continue;
            }
            match (known.get(name), value) {
                (None, value) => {
                    unknown.insert(name.clone(), value.clone());
                }
                (Some(Value::Object(known)), Value::Object(value)) => {
                    let path = if path.is_empty() {
                        name.clone()
                    } else {
                        format!("{path}.{name}")
                    };
                    if FREE_FORM.contains(&path.as_str()) || FREE_FORM.contains(&name.as_str()) {
                        continue;
                    }
                    let nested = walk(value, known, &path);
                    if !nested.is_empty() {
                        unknown.insert(name.clone(), Value::Object(nested));
                    }
                }
                _ => {}
            }
        }
        unknown
    }
    let mut unknown = walk(raw, &KNOWN, "");
    for (path, names) in RETIRED {
        forget(&mut unknown, path, names);
    }
    for section in ["intent", "state"] {
        forget(&mut unknown, &[section], &[]);
    }
    if unknown.values().any(holds_secret_name) {
        return Err(Invalid("unknown key"));
    }
    Ok(unknown)
}

fn forget(values: &mut Map<String, Value>, path: &[&str], names: &[&str]) {
    let Some((section, rest)) = path.split_first() else {
        for name in names {
            values.shift_remove(*name);
        }
        return;
    };
    if let Some(Value::Object(nested)) = values.get_mut(*section) {
        forget(nested, rest, names);
        if nested.is_empty() {
            values.shift_remove(*section);
        }
    }
}

pub(crate) fn merge(target: &mut Map<String, Value>, unknown: &Map<String, Value>) {
    for (name, value) in unknown {
        match (target.get_mut(name), value) {
            (None, value) => {
                target.insert(name.clone(), value.clone());
            }
            (Some(Value::Object(target)), Value::Object(value)) => merge(target, value),
            _ => {}
        }
    }
}
