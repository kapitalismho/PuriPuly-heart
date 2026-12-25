use puripuly_settings::Settings;
use serde_json::{Map, Value};

use crate::endpoint;

const RESERVED: [&str; 6] = [
    "file",
    "type",
    "session",
    "audio",
    "input_audio_format",
    "input_audio_transcription",
];
const SENSITIVE: [&str; 6] = [
    "api_key",
    "authorization",
    "headers",
    "token",
    "secret",
    "password",
];
const TURN_DETECTION: &str = "turn_detection";

pub fn is_custom(provider: &str) -> bool {
    matches!(provider, "custom" | "custom_offline" | "custom_realtime")
}

pub fn is_realtime(provider: &str, settings: &Settings) -> bool {
    match provider {
        "custom_realtime" => true,
        "custom" => settings.intent.stt.custom.mode.as_str().trim() == "realtime",
        _ => false,
    }
}

pub fn endpoint_works(realtime: bool, text: &str) -> bool {
    let schemes: &[&str] = if realtime {
        &["http", "https", "ws", "wss"]
    } else {
        &["http", "https"]
    };
    endpoint::parse(text.trim()).is_some_and(|url| endpoint::plain(&url, schemes))
}

pub fn detects_turns(extra: &Map<String, Value>) -> bool {
    extra
        .iter()
        .any(|(key, value)| key.trim().eq_ignore_ascii_case(TURN_DETECTION) && !value.is_null())
}

pub fn options_work(extra: &Map<String, Value>) -> bool {
    extra.keys().all(|key| {
        let name = key.trim().to_lowercase();
        !name.is_empty()
            && !SENSITIVE.contains(&name.as_str())
            && !RESERVED.contains(&name.as_str())
    })
}

pub fn normalize_options(extra: Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut normalized = Map::new();
    for (key, value) in extra {
        let trimmed = key.trim();
        let name = trimmed.to_lowercase();
        if name.is_empty() {
            return Err("Custom STT extra keys must be non-empty strings".to_owned());
        }
        if SENSITIVE.contains(&name.as_str()) {
            return Err(format!("sensitive Custom STT extra key: {name}"));
        }
        if name == TURN_DETECTION {
            if normalized.contains_key(TURN_DETECTION) {
                return Err("duplicate Custom STT extra key: turn_detection".to_owned());
            }
            normalized.insert(name, value);
            continue;
        }
        if RESERVED.contains(&name.as_str()) {
            return Err(format!("reserved Custom STT extra key: {name}"));
        }
        normalized.insert(trimmed.to_owned(), value);
    }
    Ok(normalized)
}
