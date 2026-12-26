use puripuly_messages::{Message, Phrase};
use puripuly_settings::LANGUAGES;
use serde_json::{Map, Value, json};

use crate::privacy;

pub(crate) type Words = dyn Fn(&Message) -> Option<String> + Send + Sync;

const MOST_OPTIONS: usize = 128;
const HOSTS: [(&str, &str); 4] = [
    ("MME", "windows_mme"),
    ("Windows WASAPI", "windows_wasapi"),
    (
        "Windows WASAPI (Compatibility Mode)",
        "windows_wasapi_compatibility",
    ),
    ("Windows DirectSound", "windows_directsound"),
];
const SCHEMA_KEYS: [&str; 17] = [
    "type",
    "free_form",
    "nullable",
    "choices",
    "items",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "min_items",
    "max_items",
    "unique",
    "empty_allowed",
    "required",
    "properties",
    "key_choices",
    "value_choices_by_key",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Boolean,
    Chatbox,
    ChatboxFormat,
    Connection,
    Connections,
    Device,
    Extension,
    Gpu,
    Host,
    Language,
    LanguageGroup,
    Languages,
    Locale,
    Milliseconds,
    Osc,
    Overlay,
    PhotoCoordinates,
    PhotoRoute,
    Private,
    Provider,
    Providers,
    RealtimeProfile,
    Region,
    Size,
    SourceMode,
    Threshold,
    Transparency,
    VoiceRoute,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Field {
    pub name: &'static str,
    label: &'static str,
    pub kind: Kind,
    section: &'static str,
    pub path: &'static str,
}

const fn field(
    name: &'static str,
    label: &'static str,
    kind: Kind,
    section: &'static str,
    path: &'static str,
) -> Field {
    Field {
        name,
        label,
        kind,
        section,
        path,
    }
}

pub(crate) const FIELDS: &[Field] = &[
    field(
        "locale",
        "settings.section.ui",
        Kind::Locale,
        "general",
        "ui.locale",
    ),
    field(
        "clipboard.enabled",
        "settings.clipboard_auto_translate",
        Kind::Boolean,
        "general",
        "clipboard.auto_translate_enabled",
    ),
    field(
        "photo.enabled",
        "settings.photo.enabled.title",
        Kind::Boolean,
        "photo",
        "photo.enabled",
    ),
    field(
        "photo.route",
        "settings.photo.route.title",
        Kind::PhotoRoute,
        "photo",
        "photo.route",
    ),
    field(
        "photo.base_url",
        "settings.local_llm.base_url",
        Kind::Private,
        "photo",
        "photo.base_url",
    ),
    field(
        "photo.model",
        "settings.local_llm.model",
        Kind::Private,
        "photo",
        "photo.model",
    ),
    field(
        "photo.extra_body_json",
        "settings.local_llm.extra_body",
        Kind::Private,
        "photo",
        "photo.extra_body",
    ),
    field(
        "photo.coordinates",
        "settings.photo.coordinates.title",
        Kind::PhotoCoordinates,
        "photo",
        "photo.coordinates",
    ),
    field(
        "photo.delete_translated",
        "settings.photo.delete_translated.title",
        Kind::Boolean,
        "photo",
        "photo.delete_translated",
    ),
    field(
        "chatbox.source.enabled",
        "settings.chatbox_include_source",
        Kind::Chatbox,
        "general",
        "osc.chatbox_include_source",
    ),
    field(
        "chatbox.source.format",
        "settings.presentation.chatbox_source_format",
        Kind::ChatboxFormat,
        "general",
        "osc.chatbox_source_format",
    ),
    field(
        "chatbox.activation_notice.enabled",
        "settings.activation_notice.title",
        Kind::Boolean,
        "general",
        "osc.activation_notice_enabled",
    ),
    field(
        "vrc_mic_intercept.enabled",
        "settings.vrc_mic_intercept",
        Kind::Boolean,
        "general",
        "osc.vrc_mic_intercept",
    ),
    field(
        "overlay.target",
        "settings.overlay.caption_location",
        Kind::Overlay,
        "overlay",
        "overlay.target",
    ),
    field(
        "overlay.translation.enabled",
        "settings.overlay.show_translation",
        Kind::Boolean,
        "overlay",
        "overlay.show_translation",
    ),
    field(
        "overlay.peer_original.enabled",
        "settings.overlay.show_peer_original",
        Kind::Boolean,
        "overlay",
        "overlay.show_peer_original",
    ),
    field(
        "overlay.vr_compatibility_mode",
        "settings.overlay.target.steamvr_compatibility",
        Kind::Boolean,
        "overlay",
        "overlay.vr_compatibility_mode",
    ),
    field(
        "overlay.background_alpha",
        "settings.overlay.desktop.background_alpha.title",
        Kind::Transparency,
        "overlay",
        "overlay.desktop_flet.visual.background_alpha",
    ),
    field(
        "overlay.swap_caption_languages",
        "settings.overlay.desktop.swap_caption_languages.title",
        Kind::Boolean,
        "overlay",
        "overlay.desktop_flet.swap_caption_languages",
    ),
    field(
        "overlay.desktop_size",
        "settings.overlay.desktop.size.title",
        Kind::Size,
        "overlay",
        "overlay.desktop_flet.size_preset",
    ),
    field(
        "self_vad.speech_threshold",
        "settings.section.self_vad_sensitivity",
        Kind::Threshold,
        "audio",
        "stt.vad_speech_threshold",
    ),
    field(
        "peer_vad.speech_threshold",
        "settings.section.peer_vad_sensitivity",
        Kind::Threshold,
        "audio",
        "desktop_audio.vad_speech_threshold",
    ),
    field(
        "peer_vad.hangover_ms",
        "settings.presentation.peer_vad.hangover_ms",
        Kind::Milliseconds,
        "audio",
        "desktop_audio.vad_hangover_ms",
    ),
    field(
        "peer_vad.pre_roll_ms",
        "settings.presentation.peer_vad.pre_roll_ms",
        Kind::Milliseconds,
        "audio",
        "desktop_audio.vad_pre_roll_ms",
    ),
    field(
        "peer_expected_languages",
        "settings.peer_auto_languages.title",
        Kind::Languages,
        "api",
        "languages.peer_expected_languages",
    ),
    field(
        "stt.gpu_device_id",
        "settings.gpu_device.asr",
        Kind::Gpu,
        "api",
        "stt.gpu_device_id",
    ),
    field(
        "translation.gpu_device_id",
        "settings.gpu_device.llm",
        Kind::Gpu,
        "api",
        "translation.gpu_device_id",
    ),
    field(
        "translation.qwen.region",
        "settings.qwen_region",
        Kind::Region,
        "api",
        "translation.qwen.region",
    ),
    field(
        "translation.qwen.beijing.api_host",
        "settings.qwen_api_host",
        Kind::Private,
        "api",
        "translation.qwen.beijing.api_host",
    ),
    field(
        "translation.qwen.singapore.api_host",
        "settings.qwen_api_host",
        Kind::Private,
        "api",
        "translation.qwen.singapore.api_host",
    ),
    field(
        "translation.http_extension_id",
        "settings.http_extension.title",
        Kind::Extension,
        "api",
        "translation.http_extension_id",
    ),
    field(
        "local_llm.base_url",
        "settings.local_llm.base_url",
        Kind::Private,
        "api",
        "local_llm.base_url",
    ),
    field(
        "local_llm.model",
        "settings.local_llm.model",
        Kind::Private,
        "api",
        "local_llm.model",
    ),
    field(
        "local_llm.extra_body_json",
        "settings.local_llm.extra_body",
        Kind::Private,
        "api",
        "local_llm.extra_body",
    ),
    field(
        "stt.custom.endpoint",
        "settings.custom_stt.endpoint",
        Kind::Private,
        "api",
        "stt.custom.endpoint",
    ),
    field(
        "stt.custom.model",
        "settings.custom_stt.model",
        Kind::Private,
        "api",
        "stt.custom.model",
    ),
    field(
        "stt.custom.extra_json",
        "settings.custom_stt.extra",
        Kind::Private,
        "api",
        "stt.custom.extra",
    ),
    field(
        "stt.custom.realtime_profile",
        "settings.custom_stt.realtime_profile",
        Kind::RealtimeProfile,
        "api",
        "stt.custom.realtime_profile",
    ),
    field(
        "stt.elevenlabs_scribe.enable_speaker_diarization",
        "settings.speaker_diarization",
        Kind::Boolean,
        "api",
        "stt.elevenlabs_scribe.enable_speaker_diarization",
    ),
    field(
        "stt.soniox.enable_speaker_diarization",
        "settings.speaker_diarization",
        Kind::Boolean,
        "api",
        "stt.soniox.enable_speaker_diarization",
    ),
    field(
        "prompts.system_prompt_override",
        "settings.section.persona",
        Kind::Private,
        "api",
        "prompts.system_prompt_override",
    ),
    field(
        "stt.provider",
        "settings.section.stt",
        Kind::Provider,
        "api",
        "stt.provider",
    ),
    field(
        "peer_stt.provider",
        "settings.section.peer_stt",
        Kind::Provider,
        "api",
        "peer_stt.provider",
    ),
    field(
        "stt.cloud_free_tier_providers",
        "settings.cloud_free_tier",
        Kind::Providers,
        "api",
        "stt.cloud_free_tier_providers",
    ),
    field(
        "audio.input_host_api",
        "settings.audio_host_api",
        Kind::Host,
        "audio",
        "audio.input_host_api",
    ),
    field(
        "audio.input_device",
        "settings.section.microphone_audio",
        Kind::Device,
        "audio",
        "audio.input_device",
    ),
    field(
        "audio.output_device",
        "settings.section.loopback_audio",
        Kind::Device,
        "audio",
        "desktop_audio.output_device",
    ),
    field(
        "translation.model",
        "settings.section.translation",
        Kind::Provider,
        "api",
        "translation.model",
    ),
    field(
        "translation.self_voice_route",
        "settings.voice_translation.self",
        Kind::VoiceRoute,
        "api",
        "translation.self_voice_route",
    ),
    field(
        "translation.peer_voice_route",
        "settings.voice_translation.peer",
        Kind::VoiceRoute,
        "api",
        "translation.peer_voice_route",
    ),
    field(
        "translation.connection",
        "settings.translation_connection",
        Kind::Connection,
        "api",
        "translation.connection",
    ),
    field(
        "translation.connection_history",
        "settings.translation_connection",
        Kind::Connections,
        "api",
        "translation.connection_history",
    ),
    field(
        "translation.previous_llm_model",
        "settings.section.translation",
        Kind::Provider,
        "api",
        "translation.previous_llm_model",
    ),
    field(
        "prompts.value",
        "settings.section.persona",
        Kind::Private,
        "api",
        "",
    ),
    field(
        "osc.connection",
        "settings.osc.connection.title",
        Kind::Osc,
        "general",
        "osc.connection",
    ),
    field(
        "custom_vocabulary",
        "settings.section.custom_vocabulary",
        Kind::Private,
        "api",
        "",
    ),
    field(
        "languages",
        "settings.presentation.languages",
        Kind::LanguageGroup,
        "general",
        "",
    ),
    field(
        "telemetry.enabled",
        "settings.telemetry.title",
        Kind::Boolean,
        "general",
        "telemetry.enabled",
    ),
    field(
        "audio",
        "settings.section.microphone_audio",
        Kind::Device,
        "audio",
        "",
    ),
    field(
        "translation",
        "settings.section.translation",
        Kind::Provider,
        "api",
        "",
    ),
    field(
        "readings.japanese_furigana",
        "settings.readings.japanese_furigana",
        Kind::Boolean,
        "overlay",
        "readings.japanese_furigana",
    ),
    field(
        "readings.korean_romanization",
        "settings.readings.korean_romanization",
        Kind::Boolean,
        "overlay",
        "readings.korean_romanization",
    ),
    field(
        "readings.mandarin_pinyin",
        "settings.readings.mandarin_pinyin",
        Kind::Boolean,
        "overlay",
        "readings.mandarin_pinyin",
    ),
    field(
        "languages.source",
        "settings.presentation.languages.source",
        Kind::Language,
        "general",
        "languages.source_language",
    ),
    field(
        "languages.secondary_source",
        "settings.presentation.languages.secondary_source",
        Kind::Language,
        "general",
        "languages.secondary_source_language",
    ),
    field(
        "languages.target",
        "settings.presentation.languages.target",
        Kind::Language,
        "general",
        "languages.target_language",
    ),
    field(
        "languages.secondary_target",
        "settings.presentation.languages.secondary_target",
        Kind::Language,
        "general",
        "languages.secondary_target_language",
    ),
    field(
        "languages.peer_source",
        "settings.presentation.languages.peer_source",
        Kind::Language,
        "general",
        "languages.peer_source_language",
    ),
    field(
        "languages.peer_target",
        "settings.presentation.languages.peer_target",
        Kind::Language,
        "general",
        "languages.peer_target_language",
    ),
    field(
        "languages.peer_source_mode",
        "settings.presentation.languages.peer_source_mode",
        Kind::SourceMode,
        "general",
        "languages.peer_source_mode",
    ),
];

pub(crate) struct Labels(Vec<(String, String)>);

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Chatbox => "chatbox",
            Self::ChatboxFormat => "chatbox_format",
            Self::Connection => "connection",
            Self::Connections => "connections",
            Self::Device => "device",
            Self::Extension => "extension",
            Self::Gpu => "gpu",
            Self::Host => "host",
            Self::Language => "language",
            Self::LanguageGroup => "language_group",
            Self::Languages => "languages",
            Self::Locale => "locale",
            Self::Milliseconds => "milliseconds",
            Self::Osc => "osc",
            Self::Overlay => "overlay",
            Self::PhotoCoordinates => "photo_coordinates",
            Self::PhotoRoute => "photo_route",
            Self::Private => "private",
            Self::Provider => "provider",
            Self::Providers => "providers",
            Self::RealtimeProfile => "realtime_profile",
            Self::Region => "region",
            Self::Size => "size",
            Self::SourceMode => "source_mode",
            Self::Threshold => "threshold",
            Self::Transparency => "transparency",
            Self::VoiceRoute => "voice_route",
        }
    }

    fn prefix(self) -> Option<&'static str> {
        Some(match self {
            Self::Provider => "provider",
            Self::Locale => "locale",
            Self::Overlay => "settings.overlay.target",
            Self::PhotoRoute => "settings.photo.route",
            Self::PhotoCoordinates => "settings.photo.coordinates",
            Self::Size => "settings.overlay.desktop.size.option",
            Self::Connection => "settings.translation_connection",
            Self::Region => "region",
            Self::RealtimeProfile => "settings.custom_stt.realtime_profile",
            Self::VoiceRoute => "settings.voice_translation",
            _ => return None,
        })
    }

    pub fn offers_what_is_there(self) -> bool {
        matches!(
            self,
            Self::Device | Self::Host | Self::Gpu | Self::Extension
        )
    }
}

impl Field {
    pub fn private(&self) -> bool {
        self.kind == Kind::Private
    }

    pub fn description(&self) -> Message {
        Message::new(format!("settings.description.{}", self.name))
    }

    pub fn section(&self) -> Message {
        Message::new(format!("settings.subtab.{}", self.section))
    }
}

impl Labels {
    pub fn none() -> Self {
        Self(Vec::new())
    }

    pub fn new(labels: impl IntoIterator<Item = (String, String)>) -> Self {
        Self(labels.into_iter().collect())
    }

    fn get(&self, value: &str) -> Option<&str> {
        let known = self.0.iter().rev().find(|(known, _)| known == value);
        known.map(|(_, label)| label.as_str())
    }
}

pub(crate) fn find(name: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|field| field.name == name)
}

pub(crate) fn editable() -> impl Iterator<Item = &'static Field> {
    FIELDS.iter().filter(|field| {
        !field.private() && !field.path.is_empty() && !field.name.starts_with("languages.")
    })
}

fn languages() -> impl Iterator<Item = (&'static str, &'static Field)> {
    let split = |field: &'static Field| Some((field.name.strip_prefix("languages.")?, field));
    FIELDS.iter().filter_map(split)
}

pub(crate) fn readable() -> impl Iterator<Item = &'static Field> {
    editable().chain(languages().map(|(_, field)| field))
}

pub(crate) fn written(words: &Words, message: &Message) -> String {
    words(message).unwrap_or_else(|| message.id.clone())
}

pub(crate) fn spoken(words: &Words, phrase: &Phrase) -> String {
    match phrase {
        Phrase::Text(text) => text.clone(),
        Phrase::Message(message) => written(words, message),
    }
}

fn joined(words: &Words, phrases: &[Phrase]) -> String {
    let texts: Vec<String> = phrases.iter().map(|phrase| spoken(words, phrase)).collect();
    texts.join(" · ")
}

fn known(words: &Words, id: String, otherwise: &str) -> Phrase {
    let message = Message::new(id);
    if words(&message).is_some() {
        return message.into();
    }
    Phrase::Text(otherwise.to_owned())
}

fn told(id: &str) -> Phrase {
    Message::new(id).into()
}

pub(crate) fn value(phrase: Phrase) -> puripuly_messages::Value {
    match phrase {
        Phrase::Text(text) => text.into(),
        Phrase::Message(message) => message.into(),
    }
}

fn owner(words: &Words, code: &str) -> Phrase {
    let brand = match code {
        "openai" => "OpenAI",
        "qq" => "QQ",
        "discord" => "Discord",
        "chatgpt" => "ChatGPT",
        code => code,
    };
    known(words, format!("provider.{code}"), brand)
}

fn secret_label(words: &Words, name: &str) -> Phrase {
    let known_owner = match name {
        "alibaba_api_key_beijing" => Some("provider.alibaba_beijing"),
        "alibaba_api_key_singapore" => Some("provider.alibaba_singapore"),
        "custom_stt_api_key" => Some("settings.custom_stt.title"),
        "photo_api_key" => Some("settings.photo.model.custom"),
        _ => None,
    };
    let owner = match (known_owner, name.strip_suffix("_api_key")) {
        (Some(id), _) => known(words, id.to_owned(), name),
        (None, Some(code)) => owner(words, code),
        (None, None) => Phrase::Text(name.to_owned()),
    };
    Message::new("settings.presentation.secret")
        .with("owner", value(owner))
        .into()
}

pub(crate) fn label(words: &Words, name: &str) -> Phrase {
    if let Some(secret) = name.strip_prefix("secrets.") {
        return secret_label(words, secret);
    }
    if let Some(account) = name.strip_prefix("accounts.") {
        return Message::new("settings.presentation.account")
            .with("provider", value(owner(words, account)))
            .into();
    }
    if name == "overlay.desktop_position" {
        return told("settings.presentation.desktop_position");
    }
    find(name).map_or_else(|| Phrase::Text(name.to_owned()), |field| told(field.label))
}

fn command_value(name: &str, given: &Value) -> Option<Phrase> {
    let id = match (name.split('.').next()?, given) {
        ("secrets", Value::Bool(true)) => "settings.presentation.secret.saved",
        ("secrets", Value::Bool(false)) => "settings.presentation.secret.none",
        ("accounts", Value::Bool(true)) => "settings.presentation.account.signed_in",
        ("accounts", Value::Bool(false)) => "settings.presentation.account.signed_out",
        _ if name == "overlay.desktop_position" && given == "default" => {
            "settings.presentation.desktop_position.default"
        }
        ("secrets" | "accounts", _) => "settings.presentation.unknown",
        _ if name == "overlay.desktop_position" => "settings.presentation.unknown",
        _ => return None,
    };
    Some(told(id))
}

fn plain(given: &Value) -> String {
    match given {
        Value::String(text) => text.clone(),
        given => given.to_string(),
    }
}

fn one(words: &Words, name: &str, given: &Value) -> puripuly_messages::Value {
    let mut phrases = phrases(words, name, given, &Labels::none());
    let first = phrases.pop();
    value(first.unwrap_or_else(|| Phrase::Text(String::new())))
}

fn pair(label: Phrase, given: puripuly_messages::Value) -> Phrase {
    Message::new("settings.presentation.pair")
        .with("label", value(label))
        .with("value", given)
        .into()
}

pub(crate) fn phrases(words: &Words, name: &str, given: &Value, labels: &Labels) -> Vec<Phrase> {
    if let Some(phrase) = command_value(name, given) {
        return vec![phrase];
    }
    let Some(kind) = find(name).map(|field| field.kind) else {
        return vec![told("settings.presentation.unknown")];
    };
    if let Some(label) = given.as_str().and_then(|text| labels.get(text))
        && kind != Kind::Private
    {
        return vec![Phrase::Text(label.to_owned())];
    }
    let on = |on: bool, prefix: &str| told(&format!("{prefix}.{}", if on { "on" } else { "off" }));
    let phrase = match (kind, given) {
        (Kind::Private, _) => told("settings.presentation.local_only"),
        (Kind::Transparency, Value::Number(alpha)) => {
            let shown = (1.0 - alpha.as_f64().unwrap_or_default()) * 100.0;
            Phrase::Text(format!("{}%", shown.round_ties_even()))
        }
        (Kind::Threshold, Value::Number(threshold)) => {
            Phrase::Text(format!("{:.2}", threshold.as_f64().unwrap_or_default()))
        }
        (Kind::Milliseconds, Value::Number(length)) => {
            let length = length.as_f64().unwrap_or_default().trunc();
            Phrase::Text(format!("{length}ms"))
        }
        (Kind::Chatbox, Value::Bool(given)) => on(*given, "settings.chatbox_source"),
        (_, Value::Bool(given)) => on(*given, "settings.option"),
        (Kind::Host | Kind::Device, given) if given.is_null() || given == "" => {
            told("settings.default_option")
        }
        (_, given) if given.is_null() || given == "" => {
            told("dashboard.language.secondary_target.none")
        }
        (Kind::Languages | Kind::Providers, Value::Array(items)) => {
            let leaf = match kind {
                Kind::Languages => "languages.source",
                _ => "stt.provider",
            };
            let each = items
                .iter()
                .flat_map(|item| phrases(words, leaf, item, &Labels::none()));
            return each.collect();
        }
        (Kind::LanguageGroup, Value::Object(chosen)) => {
            let each = chosen.iter().map(|(name, given)| {
                let name = format!("languages.{name}");
                pair(label(words, &name), one(words, &name, given))
            });
            return each.collect();
        }
        (Kind::Connections, Value::Object(chosen)) => {
            let each = chosen.iter().map(|(model, connection)| {
                let model = phrases(
                    words,
                    "translation.model",
                    &model.as_str().into(),
                    &Labels::none(),
                );
                let model = model.into_iter().next();
                pair(
                    model.unwrap_or_else(|| Phrase::Text(String::new())),
                    one(words, "translation.connection", connection),
                )
            });
            return each.collect();
        }
        (Kind::Osc, Value::Object(chosen)) => {
            let each = chosen.iter().map(|(name, given)| {
                let title = match name.as_str() {
                    "mode" => told("settings.osc.mode"),
                    "send_port" => told("settings.osc.send_port"),
                    "receive_port" => told("settings.osc.receive_port"),
                    name => Phrase::Text(name.to_owned()),
                };
                let shown = match given {
                    Value::Number(number) => puripuly_messages::Value::Number(number.clone()),
                    given if name == "mode" => {
                        let id = format!("settings.osc.mode.{}", plain(given));
                        value(known(words, id.clone(), &id))
                    }
                    given => plain(given).into(),
                };
                pair(title, shown)
            });
            return each.collect();
        }
        (_, Value::Object(_)) => told("settings.presentation.unknown"),
        (kind, given) => {
            let text = plain(given);
            match kind {
                Kind::Language => match LANGUAGES.iter().find(|known| known.code == text) {
                    Some(language) => {
                        known(words, format!("language.{}", language.code), language.name)
                    }
                    None => Phrase::Text(text),
                },
                Kind::SourceMode => told(match text.as_str() {
                    "auto" => "dashboard.peer_source.automatic",
                    "manual" => "settings.osc.mode.manual",
                    _ => "settings.presentation.unknown",
                }),
                Kind::Gpu if text == "auto" => told("settings.gpu_device.auto"),
                Kind::Gpu => Message::new("settings.gpu_device.unavailable")
                    .with("device", text)
                    .into(),
                Kind::Host => {
                    let named = HOSTS.iter().find(|(host, _)| *host == text);
                    let code = named.map_or(text.as_str(), |(_, code)| code);
                    let id = format!("settings.audio_host_api.option.{code}");
                    known(words, id, &text)
                }
                kind => match kind.prefix() {
                    Some(prefix) => known(words, format!("{prefix}.{text}"), &text),
                    None => Phrase::Text(text),
                },
            }
        }
    };
    vec![phrase]
}

pub(crate) struct Catalog {
    schemas: Map<String, Value>,
    choices: Map<String, Value>,
    names: Vec<String>,
}

impl Catalog {
    pub fn new(answer: &Map<String, Value>) -> Self {
        let object = |name: &str| answer.get(name).and_then(Value::as_object);
        let shown = |name: &&String| find(name).is_some() && !name.starts_with("languages.");
        let names = answer.get("fields").and_then(Value::as_array);
        let names = names.into_iter().flatten().filter_map(Value::as_str);
        Self {
            schemas: object("field_schemas")
                .into_iter()
                .flatten()
                .filter(|(name, _)| shown(name))
                .map(|(name, given)| (name.clone(), schema(given)))
                .collect(),
            choices: object("choices")
                .into_iter()
                .flatten()
                .filter(|(name, _)| shown(name) && !find(name).is_some_and(Field::private))
                .map(|(name, given)| (name.clone(), options(given)))
                .collect(),
            names: names
                .filter(|name| find(name).is_some())
                .map(str::to_owned)
                .collect(),
        }
    }

    pub fn describe(&self, words: &Words, name: &str) -> Option<Value> {
        let field = find(name)?;
        Some(json!({
            "label": spoken(words, &label(words, name)),
            "description": written(words, &field.description()),
            "section": written(words, &field.section()),
            "local_only": field.private(),
            "value_kind": field.kind.as_str(),
            "schema": self.schema(name),
            "choices": self.offered(words, name),
        }))
    }

    pub fn knows(&self, name: &str) -> bool {
        name.starts_with("languages.") || self.names.iter().any(|known| known == name)
    }

    fn schema(&self, name: &str) -> Value {
        let schema = match name.strip_prefix("languages.") {
            Some(language) => self
                .schemas
                .get("languages")
                .and_then(|group| group.get("properties")?.get(language)),
            None => self.schemas.get(name),
        };
        schema.cloned().unwrap_or_else(|| json!({}))
    }

    pub fn offered(&self, words: &Words, name: &str) -> Value {
        if let Some(language) = name.strip_prefix("languages.") {
            let group = self.choices.get("languages").and_then(Value::as_object);
            let list = |key: &str| group.and_then(|group| group.get(key));
            let found = match language {
                "peer_source_mode" => list("peer_source_modes"),
                "secondary_source" => list("secondary_source_codes").or_else(|| list("codes")),
                _ => list("codes"),
            };
            let mut found = found.and_then(Value::as_array).cloned().unwrap_or_default();
            if self.schema(name)["empty_allowed"] == true {
                found.insert(0, "".into());
            }
            return labelled(words, name, &found.into());
        }
        let choices = self.choices.get(name).unwrap_or(&Value::Null);
        match (name, choices) {
            ("languages", Value::Object(group)) => group
                .iter()
                .map(|(key, given)| {
                    let field = match key.as_str() {
                        "peer_source_modes" => "languages.peer_source_mode",
                        _ => "languages.source",
                    };
                    (key.clone(), labelled(words, field, given))
                })
                .collect(),
            ("translation.connection_history", choices) => {
                labelled(words, "translation.connection", choices)
            }
            (name, choices) => labelled(words, name, choices),
        }
    }
}

fn schema(given: &Value) -> Value {
    let Value::Object(given) = given else {
        return given.clone();
    };
    let kept = given
        .iter()
        .filter(|(name, _)| SCHEMA_KEYS.contains(&name.as_str()));
    kept.map(|(name, given)| {
        let given = match given {
            Value::Object(members) if name == "properties" => members
                .iter()
                .map(|(name, member)| (name.clone(), schema(member)))
                .collect(),
            given => schema(given),
        };
        (name.clone(), given)
    })
    .collect()
}

fn options(given: &Value) -> Value {
    match given {
        Value::Array(items) => items.iter().take(MOST_OPTIONS).map(options).collect(),
        Value::Object(option) if option.contains_key("value") => {
            let original = &option["value"];
            let shown = privacy::label(original.as_str().unwrap_or_default());
            let mut result = json!({
                "value": shown,
                "selectable": *original == shown && option.get("selectable") != Some(&false.into()),
            });
            for name in ["label", "display_name", "host_api"] {
                if let Some(Value::String(text)) = option.get(name) {
                    result[name] = privacy::label(text).into();
                }
            }
            if let Some(Value::Bool(available)) = option.get("available") {
                result["available"] = (*available).into();
            }
            result
        }
        Value::Object(group) => group
            .iter()
            .filter(|(name, _)| privacy::is_label(name))
            .map(|(name, given)| (name.clone(), options(given)))
            .collect(),
        Value::String(text) => privacy::label(text).into(),
        given => given.clone(),
    }
}

pub(crate) fn names_given(choices: &[Value]) -> impl Iterator<Item = (String, String)> {
    choices.iter().filter_map(|option| {
        let text = |name: &str| option.get(name)?.as_str().filter(|text| !text.is_empty());
        let label = text("label").or_else(|| text("display_name"))?;
        let offered = option.get("available") != Some(&false.into());
        offered.then(|| (plain(&option["value"]), label.to_owned()))
    })
}

fn labelled(words: &Words, field: &str, choices: &Value) -> Value {
    match choices {
        Value::Object(groups) => groups
            .iter()
            .map(|(name, given)| (name.clone(), labelled(words, field, given)))
            .collect(),
        Value::Array(items) => {
            let labels = Labels::new(names_given(items));
            let shown = |given: &Value| joined(words, &phrases(words, field, given, &labels));
            let each = items.iter().map(|item| match item {
                Value::Object(option) => {
                    let mut option = option.clone();
                    let label = shown(&option["value"]);
                    option.insert("label".into(), label.into());
                    option.into()
                }
                item => json!({ "value": item, "label": shown(item) }),
            });
            each.collect()
        }
        choices => choices.clone(),
    }
}
