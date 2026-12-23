use puripuly_settings::{
    Settings, contains_private_provider_options, contains_private_transport_value,
};
use serde_json::{Map, Value, json};

const REDACTED: &str = "<redacted>";
const PRIVATE: [&str; 2] = ["prompt", "vocabulary"];
const SECRET: [&str; 6] = [
    "secret",
    "api_key",
    "token",
    "password",
    "credential",
    "referral",
];

pub(crate) fn redact(value: Value) -> Value {
    redacted(value, false)
}

fn redacted(value: Value, provider_options: bool) -> Value {
    match value {
        Value::Object(fields) => fields
            .into_iter()
            .map(|(name, value)| {
                let lowered = name.to_lowercase();
                let options = matches!(lowered.as_str(), "extra" | "extra_body");
                let marked = |markers: &[&str]| markers.iter().any(|mark| lowered.contains(mark));
                let private = lowered == "custom_terms"
                    || marked(&PRIVATE)
                    || (!provider_options && marked(&SECRET))
                    || (options && contains_private_provider_options(&value));
                let value = if private {
                    REDACTED.into()
                } else {
                    redacted(value, provider_options || options)
                };
                (name, value)
            })
            .collect::<Map<_, _>>()
            .into(),
        Value::Array(items) => items
            .into_iter()
            .map(|item| redacted(item, provider_options))
            .collect(),
        Value::String(text) if contains_private_transport_value(&text) => REDACTED.into(),
        value => value,
    }
}

pub(crate) fn private_presence(settings: &Settings) -> Value {
    let intent = &settings.intent;
    let hosts = &intent.translation.qwen;
    let custom = &intent.stt.custom;
    let prompt = intent
        .prompts
        .system_prompt_override
        .as_ref()
        .is_some_and(|text| !text.is_empty());
    json!({
        "photo.base_url": !intent.photo.base_url.is_empty(),
        "photo.model": !intent.photo.model.is_empty(),
        "photo.extra_body_json": !intent.photo.extra_body.is_empty(),
        "translation.qwen.beijing.api_host": !hosts.beijing.api_host.is_empty(),
        "translation.qwen.singapore.api_host": !hosts.singapore.api_host.is_empty(),
        "local_llm.base_url": !intent.local_llm.base_url.is_empty(),
        "local_llm.model": !intent.local_llm.model.is_empty(),
        "local_llm.extra_body_json": !intent.local_llm.extra_body.is_empty(),
        "stt.custom.endpoint": !custom.endpoint.is_empty(),
        "stt.custom.model": !custom.model.is_empty(),
        "stt.custom.extra_json": !custom.extra.is_empty(),
        "prompts.system_prompt_override": prompt,
        "prompts.value": prompt,
        "custom_vocabulary": intent.stt.custom_terms.values().any(|terms| !terms.is_empty()),
    })
}
