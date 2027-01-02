use std::sync::LazyLock;

use puripuly_base::tinyasr;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::Invalid;
use crate::intent::{
    DEFAULT_BROKER_BASE_URL, DEFAULT_VAD_HANGOVER_MS, ELEVENLABS_SCRIBE_MODEL,
    GEMINI_TRANSCRIBE_MODEL, OPENROUTER_DEEPSEEK_V4_FLASH_41, OPENROUTER_GEMMA_4_26B,
    OPENROUTER_GEMMA_4_31B, SETTINGS_VERSION,
};
use crate::prompts::default_prompt;
use crate::settle::iso_date;

type Object = Map<String, Value>;

const COMBINED: &str = "gemma4_26b_31b";
const FLASH_41: &str = "deepseek_v4_flash_41";
const QWEN_38: &str = "qwen38_flash";
const LEGACY_BROKER: &str = "https://puripuly-heart-broker.kapitalismho.workers.dev";
const PROMPT_RESET_VERSION: i64 = 60;

const REPLACED_PROMPT: &str = "0404aa00ebd0285e9442a87db5c62e368e63f025523eea4bf693f09e072fbb25";

const RELEASED_PROMPTS: [&str; 5] = [
    "9badb2a6aa2dca63f57eef67bdd46d8ecbe171b0eff951d1fced92377df8ba6e",
    "a58bc860304d36629e701af1e278d8ac03091f96b748435f87daed1cc4fc8807",
    "e2666581bd2d453c5ffc503a82604594655b926c7fe5c9cb48108715398ae994",
    "5cd516c94c8ad7024d142fb869e39e67caec6ba7dd417de69111077df45bfc54",
    REPLACED_PROMPT,
];

const RETIRED_GEMINI: [&str; 10] = [
    "gemini",
    "gemini_flash",
    "gemini3_flash",
    "gemini31_flash_lite",
    "gemini37_flash",
    "gemini-3-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
];

static NOTHING: LazyLock<Object> = LazyLock::new(Object::new);

pub(crate) fn is_canonical(raw: &Object) -> bool {
    raw.contains_key("intent") || raw.contains_key("state")
}

pub(crate) fn version(raw: &Object) -> Result<i64, Invalid> {
    raw.get("settings_version")
        .and_then(Value::as_i64)
        .filter(|version| *version >= 1)
        .ok_or(Invalid("settings_version"))
}

pub(crate) fn version_label(raw: &Object) -> String {
    match raw.get("settings_version") {
        Some(Value::Number(number)) if !number.is_f64() => number.to_string(),
        Some(Value::String(text))
            if !text.trim().is_empty() && text.trim().bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            match text.trim().trim_start_matches('0') {
                "" => "0".to_owned(),
                digits => digits.to_owned(),
            }
        }
        _ => "unknown".to_owned(),
    }
}

pub(crate) fn own_prompt(raw: &Object) -> Option<&str> {
    if is_canonical(raw) && version(raw).is_ok_and(|version| version >= PROMPT_RESET_VERSION) {
        return None;
    }
    let prompts = section(section(raw, "intent"), "prompts");
    let prompt = text(prompts, "system_prompt_override")
        .or_else(|| text(prompts, "system_prompt"))
        .or_else(|| text(raw, "system_prompt"))
        .filter(|prompt| !prompt.is_empty() && *prompt != default_prompt())?;
    (!RELEASED_PROMPTS.contains(&digest(prompt).as_str())).then_some(prompt)
}

pub(crate) fn allows_telemetry(raw: &Object) -> bool {
    let telemetry = section(section(raw, "intent"), "telemetry");
    telemetry.get("enabled") == Some(&json!(true)) && !is(telemetry, "consent", "decline")
}

fn digest(prompt: &str) -> String {
    Sha256::digest(prompt.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn section<'a>(raw: &'a Object, name: &str) -> &'a Object {
    raw.get(name).and_then(Value::as_object).unwrap_or(&NOTHING)
}

fn text<'a>(raw: &'a Object, name: &str) -> Option<&'a str> {
    raw.get(name).and_then(Value::as_str)
}

fn object<'a>(raw: &'a mut Object, name: &str) -> Option<&'a mut Object> {
    raw.get_mut(name).and_then(Value::as_object_mut)
}

fn ensure<'a>(raw: &'a mut Object, name: &str) -> &'a mut Object {
    let value = raw.entry(name).or_insert_with(|| json!({}));
    if !value.is_object() {
        *value = json!({});
    }
    value.as_object_mut().expect("an object was just ensured")
}

fn set(raw: &mut Object, name: &str, value: impl Into<Value>) {
    raw.insert(name.to_owned(), value.into());
}

fn set_default(raw: &mut Object, name: &str, value: impl Into<Value>) {
    raw.entry(name).or_insert_with(|| value.into());
}

fn is(raw: &Object, name: &str, expected: &str) -> bool {
    text(raw, name) == Some(expected)
}

fn is_one_of(raw: &Object, name: &str, expected: &[&str]) -> bool {
    text(raw, name).is_some_and(|value| expected.contains(&value))
}

pub(crate) fn migrate(raw: &mut Object, version: i64, telemetry_id: &str) {
    set(raw, "settings_version", SETTINGS_VERSION);
    let old_telemetry = version < 37
        || section(section(raw, "intent"), "telemetry").contains_key("consent")
        || section(section(raw, "state"), "telemetry")
            .contains_key("sent_translation_success_dates_utc");
    let intent = ensure(raw, "intent");
    let before_voice_input = !intent.contains_key("voice_input");
    migrate_translation(ensure(intent, "translation"), version);
    if let Some(osc) = object(intent, "osc")
        && !osc.contains_key("connection_mode")
    {
        set(osc, "connection_mode", "automatic");
        let port = osc.get("port").cloned().unwrap_or(json!(9000));
        set_default(osc, "send_port", port);
        set_default(osc, "receive_port", 9001);
    }
    if version < 31
        && let Some(languages) = object(intent, "languages")
        && is(languages, "peer_source_mode", "soniox_auto")
    {
        set(languages, "peer_source_mode", "auto");
    }
    retire_qwen_asr(intent);
    migrate_recognition(intent, version);
    if let Some(slots) =
        object(intent, "presets").and_then(|presets| presets.get_mut("slots")?.as_array_mut())
    {
        for slot in slots {
            if let Some(configuration) = slot
                .as_object_mut()
                .and_then(|slot| object(slot, "configuration"))
            {
                migrate_recognition(configuration, version);
            }
        }
    }
    if let Some(stt) = object(intent, "stt") {
        if version < 61 && stt.get("low_latency_vad_hangover_ms") == Some(&json!(500)) {
            set(stt, "low_latency_vad_hangover_ms", DEFAULT_VAD_HANGOVER_MS);
        }
        if version < 56
            && let Some(scribe) = object(stt, "elevenlabs_scribe")
            && is_one_of(scribe, "model", &["scribe_v2_realtime", ""])
        {
            set(scribe, "model", ELEVENLABS_SCRIBE_MODEL);
        }
    }
    migrate_desktop_audio(ensure(intent, "desktop_audio"));
    let prompts = ensure(intent, "prompts");
    if version < PROMPT_RESET_VERSION
        || before_voice_input
            && text(prompts, "system_prompt_override")
                .is_some_and(|prompt| digest(prompt) == REPLACED_PROMPT)
    {
        set(prompts, "system_prompt_override", Value::Null);
    }
    if old_telemetry {
        migrate_telemetry(raw, telemetry_id);
    }
    let intent = ensure(raw, "intent");
    if version < 39 {
        roll_deepgram(intent);
    }
    set_default(
        ensure(intent, "stt"),
        "cloud_free_tier_providers",
        json!(["gemini_transcribe"]),
    );
    set_default(
        ensure(raw, "state"),
        "main_input_hint",
        json!({"first_launch_completed": true}),
    );
}

fn migrate_translation(translation: &mut Object, version: i64) {
    if version < 59
        && text(translation, "openrouter_broker_base_url")
            .is_some_and(|url| url.trim_end_matches('/') == LEGACY_BROKER)
    {
        set(
            translation,
            "openrouter_broker_base_url",
            DEFAULT_BROKER_BASE_URL,
        );
    }
    let kept_combined = section(translation, "connection_history").contains_key(COMBINED);
    if version < 46 && translation.get("concurrency_limit") == Some(&json!(5)) {
        set(translation, "concurrency_limit", 10);
    }
    if version < 32 {
        split_gemma(translation);
    }
    if version < 42 {
        retire_cerebras(translation);
    }
    if version < 43 {
        retire_managed_gemma_12b(translation);
    }
    retire_gemini(translation);
    retire_qwen_35_plus(translation);
    retire_deepseek_v4(translation);
    combine_gemma(translation, kept_combined);
}

fn split_gemma(translation: &mut Object) {
    if is(translation, "model", "gemma4") {
        let alias = if is(translation, "connection", "openrouter") {
            "gemma4_26b_31b_byok"
        } else {
            "gemma4_26b_31b_managed"
        };
        set(translation, "model", COMBINED);
        set(translation, "openrouter_selection_alias", alias);
        set(
            translation,
            "openrouter_provider_routing",
            "gemma4_26b_31b_latency",
        );
    }
    if let Some(history) = object(translation, "connection_history")
        && let Some(connection) = history.get("gemma4").cloned()
    {
        set_default(history, COMBINED, connection);
    }
}

fn retire_cerebras(translation: &mut Object) {
    if is(translation, "model", "gemma4_31b_cerebras")
        || is(translation, "model", "gemma4_31b") && is(translation, "connection", "cerebras")
    {
        set(translation, "model", "gemma4_31b");
        set(translation, "connection", "openrouter");
        set(translation, "openrouter_model", OPENROUTER_GEMMA_4_31B);
        set(translation, "openrouter_selected_source", "byok");
        set(translation, "openrouter_selection_alias", "gemma4_31b_byok");
        set(
            translation,
            "openrouter_provider_routing",
            "gemma4_31b_latency",
        );
    }
    if is(translation, "previous_llm_model", "gemma4_31b_cerebras") {
        set(translation, "previous_llm_model", "gemma4_31b");
    }
    if let Some(history) = object(translation, "connection_history") {
        let retired = history.shift_remove("gemma4_31b_cerebras").is_some();
        if retired || is(history, "gemma4_31b", "cerebras") {
            set(history, "gemma4_31b", "openrouter");
        }
    }
}

fn retire_managed_gemma_12b(translation: &mut Object) {
    let selected = is(translation, "model", "managed_gemma_12b");
    if selected {
        set(translation, "model", "managed_gemma");
        set(translation, "connection", "gpu");
    }
    if is(translation, "previous_llm_model", "managed_gemma_12b") {
        set(translation, "previous_llm_model", "managed_gemma");
    }
    if let Some(history) = object(translation, "connection_history") {
        history.shift_remove("managed_gemma_12b");
        if selected {
            set(history, "managed_gemma", "gpu");
        }
    }
}

fn retire_gemini(translation: &mut Object) {
    let selected = is_one_of(translation, "model", &RETIRED_GEMINI);
    let routed = text(translation, "openrouter_model")
        .is_some_and(|model| model.trim().starts_with("google/gemini-"))
        || text(translation, "openrouter_selection_alias")
            .is_some_and(|alias| alias.contains("gemini"));
    if selected {
        set(translation, "model", COMBINED);
        set(translation, "connection", "managed");
    }
    if is_one_of(translation, "previous_llm_model", &RETIRED_GEMINI) {
        set(translation, "previous_llm_model", COMBINED);
    }
    if let Some(history) = object(translation, "connection_history") {
        let before = history.len();
        history.retain(|model, _| !RETIRED_GEMINI.contains(&model.as_str()));
        if selected {
            set(history, COMBINED, "managed");
        } else if history.len() < before {
            set_default(history, COMBINED, "managed");
        }
    }
    if selected || routed {
        set(translation, "openrouter_model", OPENROUTER_GEMMA_4_26B);
        set(translation, "openrouter_selected_source", "managed");
        set(
            translation,
            "openrouter_selection_alias",
            "gemma4_26b_31b_managed",
        );
        set(
            translation,
            "openrouter_provider_routing",
            "gemma4_26b_31b_latency",
        );
    } else if is(
        translation,
        "openrouter_provider_routing",
        "google_gemini_latency",
    ) {
        set(translation, "openrouter_provider_routing", "default");
    }
}

fn retire_qwen_35_plus(translation: &mut Object) {
    const RETIRED: [&str; 2] = ["qwen35_plus", "qwen3.5-plus"];
    for name in ["model", "previous_llm_model"] {
        if is_one_of(translation, name, &RETIRED) {
            set(translation, name, QWEN_38);
        }
    }
    if let Some(qwen) = object(translation, "qwen")
        && is_one_of(qwen, "llm_model", &RETIRED)
    {
        set(qwen, "llm_model", "qwen3.8-flash");
    }
    if let Some(history) = object(translation, "connection_history") {
        for retired in RETIRED {
            if let Some(connection) = history.get(retired).cloned() {
                set_default(history, QWEN_38, connection);
                history.shift_remove(retired);
            }
        }
    }
}

fn retire_deepseek_v4(translation: &mut Object) {
    const FLASH: &str = "deepseek_v4_flash";
    const PRO: &str = "deepseek_v4_pro";
    const SUPPORTED: [&str; 4] = ["managed", "managed_china", "openrouter", "official_byok"];
    let china = is_one_of(
        translation,
        "openrouter_provider_routing",
        &["deepseek_only", "deepseek_v4_flash_china"],
    );
    let old_route = china
        || is(
            translation,
            "openrouter_provider_routing",
            "deepseek_v4_flash_latency",
        );
    let selected = is_one_of(translation, "model", &[FLASH, PRO]);
    if selected {
        let connection = if is(translation, "model", PRO) {
            "official_byok"
        } else if is(translation, "connection", "openrouter")
            && is(translation, "openrouter_selected_source", "managed")
            && is(
                translation,
                "openrouter_selection_alias",
                "deepseek_v4_flash_managed",
            )
        {
            if china { "managed_china" } else { "managed" }
        } else {
            SUPPORTED
                .into_iter()
                .find(|connection| is(translation, "connection", connection))
                .unwrap_or("openrouter")
        };
        set(translation, "model", FLASH_41);
        set(translation, "connection", connection);
    }
    if is_one_of(translation, "previous_llm_model", &[FLASH, PRO]) {
        set(translation, "previous_llm_model", FLASH_41);
    }
    let connection = translation.get("connection").cloned();
    if let Some(history) = object(translation, "connection_history") {
        let saved_flash = history.shift_remove(FLASH);
        let saved_pro = history.shift_remove(PRO);
        match (saved_flash, connection) {
            (_, Some(connection)) if selected => set(history, FLASH_41, connection),
            (Some(Value::String(saved)), _) if SUPPORTED.contains(&saved.as_str()) => {
                set_default(history, FLASH_41, saved);
            }
            _ if saved_pro.is_some() => set_default(history, FLASH_41, "official_byok"),
            _ => {}
        }
    }
    let old_model = text(translation, "openrouter_model").is_some_and(|model| {
        matches!(
            model.trim(),
            "deepseek/deepseek-v4-flash"
                | "deepseek/deepseek-v4-flash-0423"
                | "deepseek/deepseek-v4-flash-0731"
        )
    });
    let alias = match text(translation, "openrouter_selection_alias") {
        Some("deepseek_v4_flash_managed") => Some("deepseek_v4_flash_41_managed"),
        Some("deepseek_v4_flash_byok") => Some("deepseek_v4_flash_41_byok"),
        _ => None,
    };
    if old_model {
        set(
            translation,
            "openrouter_model",
            OPENROUTER_DEEPSEEK_V4_FLASH_41,
        );
    }
    if let Some(alias) = alias {
        set(translation, "openrouter_selection_alias", alias);
    }
    if old_route {
        set(translation, "openrouter_provider_routing", "default");
    }
    if is(translation, "model", FLASH_41) {
        if is(translation, "connection", "official_byok") {
            set(
                translation,
                "openrouter_model",
                OPENROUTER_DEEPSEEK_V4_FLASH_41,
            );
            set(translation, "openrouter_provider_routing", "default");
            if let Some(deepseek) = object(translation, "deepseek") {
                set(deepseek, "llm_model", "deepseek-flash");
            }
        } else if selected || old_model || alias.is_some() || old_route {
            let managed = is_one_of(translation, "connection", &["managed", "managed_china"]);
            let source = if managed { "managed" } else { "byok" };
            set(
                translation,
                "openrouter_model",
                OPENROUTER_DEEPSEEK_V4_FLASH_41,
            );
            set(translation, "openrouter_selected_source", source);
            set(
                translation,
                "openrouter_selection_alias",
                format!("{FLASH_41}_{source}"),
            );
            set(
                translation,
                "openrouter_provider_routing",
                "deepseek_v4_flash_41_strict",
            );
        }
    }
    if let Some(deepseek) = object(translation, "deepseek")
        && is(deepseek, "llm_model", "deepseek-v4-flash")
    {
        set(deepseek, "llm_model", "deepseek-flash");
    }
}

fn combine_gemma(translation: &mut Object, kept_combined: bool) {
    const RETIRED: [&str; 2] = ["gemma4", "gemma4_31b"];
    const VALID: [&str; 3] = ["managed", "openrouter", "openrouter_korea"];
    let gemma = |name: &str| name == COMBINED || RETIRED.contains(&name);
    let valid = |connection: Option<&str>| {
        connection.and_then(|name| VALID.into_iter().find(|known| *known == name))
    };
    let current = valid(text(translation, "connection"));
    let model_is_gemma = text(translation, "model").is_some_and(gemma);
    let previous = RETIRED
        .into_iter()
        .find(|retired| is(translation, "previous_llm_model", retired));
    let history = section(translation, "connection_history");
    if model_is_gemma || previous.is_some() || history.keys().any(|name| gemma(name)) {
        let saved = |model: &str| valid(text(history, model));
        let selected = current
            .filter(|_| model_is_gemma)
            .or_else(|| saved(COMBINED).filter(|_| kept_combined))
            .or_else(|| previous.and_then(saved))
            .or_else(|| saved("gemma4"))
            .or_else(|| saved("gemma4_31b"))
            .unwrap_or("managed");
        let history = ensure(translation, "connection_history");
        set(history, COMBINED, selected);
        history.retain(|model, _| !RETIRED.contains(&model.as_str()));
    }
    for name in ["previous_llm_model", "model"] {
        if is_one_of(translation, name, &RETIRED) {
            set(translation, name, COMBINED);
        }
    }
    let alias = match text(translation, "openrouter_selection_alias") {
        Some("gemma4_managed" | "gemma4_31b_managed") => Some("gemma4_26b_31b_managed"),
        Some("gemma4_byok" | "gemma4_31b_byok") => Some("gemma4_26b_31b_byok"),
        _ => None,
    };
    if let Some(alias) = alias {
        set(translation, "openrouter_selection_alias", alias);
    }
    if is(translation, "model", COMBINED)
        && let Some(current) = current
    {
        let source = if current == "managed" {
            "managed"
        } else {
            "byok"
        };
        let (model, routing) = if current == "openrouter_korea" {
            (OPENROUTER_GEMMA_4_31B, "gemma4_31b_korea")
        } else {
            (OPENROUTER_GEMMA_4_26B, "gemma4_26b_31b_latency")
        };
        set(translation, "openrouter_model", model);
        set(translation, "openrouter_provider_routing", routing);
        set(translation, "openrouter_selected_source", source);
        set(
            translation,
            "openrouter_selection_alias",
            format!("{COMBINED}_{source}"),
        );
    }
}

fn retire_qwen_asr(intent: &mut Object) {
    let languages = section(intent, "languages");
    let source = text(languages, "source_language").unwrap_or_default();
    let peer = text(languages, "peer_source_language").filter(|code| !code.is_empty());
    let replacement = |language: &str| {
        let language = language.trim().to_lowercase();
        match language.split('-').next() {
            Some("tr" | "uk") => "rolling_free",
            _ => "qwen_audio",
        }
    };
    let replacements = [
        ("stt", replacement(source)),
        ("peer_stt", replacement(peer.unwrap_or(source))),
    ];
    for (channel, provider) in replacements {
        if let Some(block) = object(intent, channel)
            && is(block, "provider", "qwen_asr")
        {
            set(block, "provider", provider);
        }
    }
    if let Some(stt) = object(intent, "stt") {
        stt.shift_remove("qwen_asr");
    }
}

fn migrate_recognition(configuration: &mut Object, version: i64) {
    for channel in ["stt", "peer_stt"] {
        let Some(block) = object(configuration, channel) else {
            continue;
        };
        if is_one_of(
            block,
            "provider",
            &["local_granite", "local_fun_asr_mlt_nano"],
        ) {
            set(block, "provider", "local_cpu_auto");
        } else if is(block, "provider", "local_parakeet_ja") {
            set(block, "provider", "local_kanaria_ja");
        }
    }
    if version < 62
        && let Some(gemini) =
            object(configuration, "stt").and_then(|stt| object(stt, "gemini_transcribe"))
        && is(gemini, "model", "gemini-3.5-transcribe-live")
    {
        set(gemini, "model", GEMINI_TRANSCRIBE_MODEL);
    }
    if version < 63 {
        retire_tinyasr_languages(configuration);
    }
}

fn retire_tinyasr_languages(configuration: &mut Object) {
    let languages = section(configuration, "languages");
    let source = text(languages, "source_language");
    let peer = text(languages, "peer_source_language")
        .filter(|code| !code.is_empty())
        .or(source);
    let unsupported = |language: Option<&str>| {
        language.is_some_and(|language| tinyasr::resolve(language).is_none())
    };
    let channels = [
        ("stt", unsupported(source)),
        ("peer_stt", unsupported(peer)),
    ];
    for (channel, unsupported) in channels {
        if unsupported
            && let Some(block) = object(configuration, channel)
            && is(block, "provider", "local_tinyasr")
        {
            set(block, "provider", "local_cpu_auto");
        }
    }
}

fn migrate_desktop_audio(audio: &mut Object) {
    if !audio.contains_key("capture_target") {
        let name = text(audio, "output_device").filter(|name| !name.trim().is_empty());
        let target = json!({
            "kind": if name.is_some() { "named_output_device" } else { "default_output_device" },
            "device_name": name,
            "process": null,
        });
        set(audio, "capture_target", target);
    }
    if !audio.contains_key("output_device") {
        let target = section(audio, "capture_target");
        let name = match text(target, "kind") {
            Some("named_output_device") => text(target, "device_name").unwrap_or_default(),
            _ => "",
        }
        .to_owned();
        set(audio, "output_device", name);
    }
}

fn migrate_telemetry(raw: &mut Object, telemetry_id: &str) {
    let intent = ensure(raw, "intent");
    let telemetry = section(intent, "telemetry");
    let consent = telemetry.get("consent");
    let enabled = match telemetry.get("enabled") {
        Some(enabled) => enabled == &json!(true) && consent != Some(&json!("decline")),
        None => consent.is_none_or(|consent| matches!(consent.as_str(), Some("allow" | "unknown"))),
    };
    set(intent, "telemetry", json!({ "enabled": enabled }));
    let state = ensure(raw, "state");
    let telemetry = section(state, "telemetry");
    let sent = telemetry
        .get("sent_translation_success_dates_utc")
        .or_else(|| telemetry.get("last_sent_date_utc"));
    let dates = match sent {
        Some(Value::Array(dates)) => dates.as_slice(),
        Some(date) => std::slice::from_ref(date),
        None => &[],
    };
    let latest = dates
        .iter()
        .filter_map(|date| iso_date(date.as_str()?))
        .max();
    let id = text(telemetry, "anonymous_id")
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .unwrap_or(telemetry_id)
        .to_owned();
    let telemetry = json!({
        "anonymous_id": enabled.then_some(id),
        "last_sent_date_utc": latest.filter(|_| enabled),
    });
    set(state, "telemetry", telemetry);
}

fn roll_deepgram(intent: &mut Object) {
    let mut rolled = false;
    for channel in ["stt", "peer_stt"] {
        if let Some(block) = object(intent, channel)
            && is(block, "provider", "deepgram")
        {
            set(block, "provider", "rolling_free");
            rolled = true;
        }
    }
    if rolled {
        let stt = ensure(intent, "stt");
        set(
            stt,
            "cloud_free_tier_providers",
            json!(["gemini_transcribe", "deepgram"]),
        );
    }
}
