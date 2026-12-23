use puripuly_settings::{
    Connection, DEFAULT_CHATBOX_SOURCE_FORMAT, LANGUAGES, OscMode, OverlaySize, OverlayTarget,
    PeerSourceMode, PhotoCoordinates, PhotoRoute, QwenRegion, RealtimeProfile, Settings,
    SttProvider, TranslationModel, VAD_ONSET_MIN, VoiceRoute, WASAPI_COMPATIBILITY,
    normalize_local_llm_base_url, normalize_prompt_override, parse_photo_extra_body,
    photo_endpoint, valid_chatbox_source_format, workspace_api_host_region,
};
use puripuly_view::{Devices, Extension, LOCALES, LoopbackTarget, loopback_target};
use serde_json::{Map, Value};

use crate::arguments::InvalidArguments;
use crate::receipt::Outcome;
use Kind::{Boolean, Integer, List, Number, Object, OptionalText, Text};

pub(crate) const WASAPI: &str = "Windows WASAPI";
pub(crate) const MAX_VOCABULARY_TERMS: usize = 100;
const RECENT_LANGUAGES: usize = 3;

pub(crate) const CLOUD_FREE_TIER: [SttProvider; 3] = [
    SttProvider::ElevenlabsScribe,
    SttProvider::GeminiTranscribe,
    SttProvider::Deepgram,
];

const TYPE: InvalidArguments = InvalidArguments("settings field has an invalid value type");
const VALUE: InvalidArguments = InvalidArguments("unsupported settings field value");
const UNKNOWN: InvalidArguments = InvalidArguments("unknown settings field");
const COMBINATION: InvalidArguments =
    InvalidArguments("unsupported translation model and connection combination");

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Boolean,
    Number,
    Integer,
    Object,
    List,
    OptionalText,
    Text,
}

impl Kind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Boolean => "boolean",
            Number => "number",
            Integer => "integer",
            Object => "object",
            List => "array<string>",
            OptionalText => "optional-string",
            Text => "string",
        }
    }
}

pub(crate) const FIELDS: [(&str, Kind); 61] = [
    ("audio.input_device", Text),
    ("audio.input_host_api", Text),
    ("audio.output_device", Text),
    ("chatbox.activation_notice.enabled", Boolean),
    ("chatbox.source.enabled", Boolean),
    ("chatbox.source.format", Text),
    ("clipboard.enabled", Boolean),
    ("custom_vocabulary", Object),
    ("languages", Object),
    ("local_llm.base_url", Text),
    ("local_llm.extra_body_json", Text),
    ("local_llm.model", Text),
    ("locale", Text),
    ("osc.connection", Object),
    ("overlay.background_alpha", Number),
    ("overlay.desktop_size", Text),
    ("overlay.peer_original.enabled", Boolean),
    ("overlay.swap_caption_languages", Boolean),
    ("overlay.target", Text),
    ("overlay.translation.enabled", Boolean),
    ("overlay.vr_compatibility_mode", Boolean),
    ("peer_expected_languages", List),
    ("peer_stt.provider", Text),
    ("peer_vad.hangover_ms", Integer),
    ("peer_vad.pre_roll_ms", Integer),
    ("peer_vad.speech_threshold", Number),
    ("photo.base_url", Text),
    ("photo.coordinates", Text),
    ("photo.delete_translated", Boolean),
    ("photo.enabled", Boolean),
    ("photo.extra_body_json", Text),
    ("photo.model", Text),
    ("photo.route", Text),
    ("prompts.system_prompt_override", Text),
    ("prompts.value", Text),
    ("readings.japanese_furigana", Boolean),
    ("readings.korean_romanization", Boolean),
    ("readings.mandarin_pinyin", Boolean),
    ("self_vad.speech_threshold", Number),
    ("stt.cloud_free_tier_providers", List),
    ("stt.custom.endpoint", Text),
    ("stt.custom.extra_json", Text),
    ("stt.custom.model", Text),
    ("stt.custom.realtime_profile", Text),
    ("stt.elevenlabs_scribe.enable_speaker_diarization", Boolean),
    ("stt.gpu_device_id", Text),
    ("stt.provider", Text),
    ("stt.soniox.enable_speaker_diarization", Boolean),
    ("telemetry.enabled", Boolean),
    ("translation.connection", Text),
    ("translation.connection_history", Object),
    ("translation.gpu_device_id", Text),
    ("translation.http_extension_id", Text),
    ("translation.model", Text),
    ("translation.peer_voice_route", Text),
    ("translation.previous_llm_model", OptionalText),
    ("translation.qwen.beijing.api_host", Text),
    ("translation.qwen.region", Text),
    ("translation.qwen.singapore.api_host", Text),
    ("translation.self_voice_route", Text),
    ("vrc_mic_intercept.enabled", Boolean),
];

pub(crate) const FREE_FORM: [&str; 10] = [
    "local_llm.base_url",
    "local_llm.extra_body_json",
    "local_llm.model",
    "photo.base_url",
    "photo.extra_body_json",
    "photo.model",
    "prompts.value",
    "stt.custom.endpoint",
    "stt.custom.extra_json",
    "stt.custom.model",
];

const TRANSLATION_ORDER: [&str; 4] = [
    "translation.model",
    "translation.connection",
    "translation.connection_history",
    "translation.previous_llm_model",
];

pub(crate) fn names() -> Vec<&'static str> {
    FIELDS.iter().map(|(name, _)| *name).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct SettingsChanges(Map<String, Value>);

#[derive(Clone, Copy, Debug, Default)]
pub struct Available<'a> {
    pub devices: Option<&'a Devices>,
    pub extensions: &'a [Extension],
}

impl SettingsChanges {
    pub(crate) fn parse(changes: Map<String, Value>) -> Result<Self, InvalidArguments> {
        for (name, value) in &changes {
            if !FIELDS.iter().any(|(known, _)| known == name) {
                return Err(UNKNOWN);
            }
            edit(name, value).map(drop)?;
        }
        Ok(Self(changes))
    }

    pub(crate) fn providers(own: Option<&SttProvider>, peer: Option<&SttProvider>) -> Self {
        let changes = [("stt.provider", own), ("peer_stt.provider", peer)];
        Self(
            changes
                .into_iter()
                .filter_map(|(name, provider)| {
                    provider.map(|provider| (name.to_owned(), provider.as_str().into()))
                })
                .collect(),
        )
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    pub fn apply(
        &self,
        settings: &Settings,
        available: Available<'_>,
    ) -> Result<Settings, InvalidArguments> {
        self.check(settings, available)?;
        let mut candidate = settings.clone();
        let ordered = self
            .0
            .iter()
            .filter(|(name, _)| !TRANSLATION_ORDER.contains(&name.as_str()))
            .chain(
                TRANSLATION_ORDER
                    .iter()
                    .filter_map(|name| self.0.get_key_value(*name)),
            );
        for (name, value) in ordered {
            edit(name, value)?(&mut candidate)?;
        }
        candidate.normalized().map_err(|_| VALUE)
    }

    fn check(&self, settings: &Settings, available: Available<'_>) -> Result<(), InvalidArguments> {
        let chosen = |name| self.0.get(name).and_then(Value::as_str);
        let empty = Devices::default();
        let devices = available.devices.unwrap_or(&empty);
        let host_api =
            chosen("audio.input_host_api").unwrap_or(&settings.intent.audio.input_host_api);
        let actual = actual_host_api(host_api);
        let known = |api: &str| devices.host_apis.iter().any(|known| known == api);

        let valid = chosen("audio.input_host_api").is_none_or(|api| {
            api.is_empty() || known(api) || (api == WASAPI_COMPATIBILITY && known(WASAPI))
        }) && chosen("audio.input_device").is_none_or(|name| {
            name.is_empty()
                || devices.microphones.iter().any(|microphone| {
                    microphone.name == name && (actual.is_empty() || microphone.host_api == actual)
                })
        }) && chosen("audio.output_device").is_none_or(|name| {
            name.is_empty() || loopback_outputs(devices).any(|output| output == name)
        }) && chosen("translation.http_extension_id").is_none_or(|id| {
            id.is_empty()
                || available
                    .extensions
                    .iter()
                    .any(|extension| extension.id == id)
        }) && [
            ("stt.gpu_device_id", &devices.recognition_gpus),
            ("translation.gpu_device_id", &devices.translation_gpus),
        ]
        .into_iter()
        .all(|(name, gpus)| {
            chosen(name).is_none_or(|id| {
                id == "auto"
                    || gpus.iter().flatten().any(|gpu| {
                        gpu.id == id || Some(gpu.id.as_str()) == id.strip_prefix("vulkan:")
                    })
            })
        });
        if valid { Ok(()) } else { Err(VALUE) }
    }
}

pub fn audio_target_change(
    value: &str,
    settings: &Settings,
    targets: &[LoopbackTarget],
) -> Result<Settings, Outcome> {
    let target = targets
        .iter()
        .find(|target| target.value == value)
        .ok_or(InvalidArguments("unknown audio target option"))?;
    if !target.selectable {
        return Err(Outcome::audio_target_unavailable());
    }
    let mut candidate = settings.clone();
    candidate.set_capture_target(loopback_target(value).map_err(|_| VALUE)?);
    Ok(candidate)
}

pub(crate) fn actual_host_api(selected: &str) -> &str {
    if selected == WASAPI_COMPATIBILITY {
        WASAPI
    } else {
        selected
    }
}

pub(crate) fn loopback_outputs(devices: &Devices) -> impl Iterator<Item = &str> {
    devices
        .loopback
        .iter()
        .filter_map(|target| target.value.strip_prefix("device:"))
        .filter(|name| !name.is_empty())
}

type Edit = Box<dyn FnOnce(&mut Settings) -> Result<(), InvalidArguments>>;

macro_rules! put {
    ($($field:ident).+ = $value:expr) => {{
        let value = $value;
        change(move |settings| settings.intent.$($field).+ = value)
    }};
}

macro_rules! known {
    ($id:ident, $text:expr) => {
        match $id::from($text) {
            $id::Other(_) => Err(VALUE),
            known => Ok(known),
        }
    };
}

fn change(edit: impl FnOnce(&mut Settings) + 'static) -> Edit {
    Box::new(|settings| {
        edit(settings);
        Ok(())
    })
}

fn edit(name: &str, value: &Value) -> Result<Edit, InvalidArguments> {
    Ok(match name {
        "locale" => {
            let locale = text(value)?;
            ensure(LOCALES.contains(&locale))?;
            put!(ui.locale = locale.to_owned())
        }
        "clipboard.enabled" => put!(clipboard.auto_translate_enabled = flag(value)?),
        "readings.japanese_furigana" => put!(readings.japanese_furigana = flag(value)?),
        "readings.korean_romanization" => put!(readings.korean_romanization = flag(value)?),
        "readings.mandarin_pinyin" => put!(readings.mandarin_pinyin = flag(value)?),
        "photo.enabled" => put!(photo.enabled = flag(value)?),
        "photo.delete_translated" => put!(photo.delete_translated = flag(value)?),
        "photo.route" => put!(photo.route = PhotoRoute::parse(text(value)?).ok_or(VALUE)?),
        "photo.coordinates" => {
            put!(photo.coordinates = known!(PhotoCoordinates, text(value)?)?)
        }
        "photo.base_url" => {
            let url = text(value)?;
            photo_endpoint(url).map_err(|_| VALUE)?;
            put!(photo.base_url = url.trim().to_owned())
        }
        "photo.model" => put!(photo.model = text(value)?.trim().to_owned()),
        "photo.extra_body_json" => {
            put!(photo.extra_body = parse_photo_extra_body(text(value)?).map_err(|_| VALUE)?)
        }
        "chatbox.source.enabled" => put!(osc.chatbox_include_source = flag(value)?),
        "chatbox.activation_notice.enabled" => {
            put!(osc.activation_notice_enabled = flag(value)?)
        }
        "chatbox.source.format" => {
            let format = text(value)?;
            ensure(valid_chatbox_source_format(format))?;
            let format = format.to_owned();
            change(move |settings| {
                let osc = &mut settings.intent.osc;
                if format != DEFAULT_CHATBOX_SOURCE_FORMAT {
                    osc.chatbox_custom_format.clone_from(&format);
                }
                osc.chatbox_source_format = format;
            })
        }
        "vrc_mic_intercept.enabled" => put!(osc.vrc_mic_intercept = flag(value)?),
        "osc.connection" => osc_connection(object(value)?)?,
        "overlay.target" => put!(overlay.target = known!(OverlayTarget, text(value)?)?),
        "overlay.translation.enabled" => put!(overlay.show_translation = flag(value)?),
        "overlay.peer_original.enabled" => put!(overlay.show_peer_original = flag(value)?),
        "overlay.vr_compatibility_mode" => put!(overlay.vr_compatibility_mode = flag(value)?),
        "overlay.swap_caption_languages" => {
            put!(overlay.desktop_flet.swap_caption_languages = flag(value)?)
        }
        "overlay.desktop_size" => {
            put!(overlay.desktop_flet.size_preset = known!(OverlaySize, text(value)?)?)
        }
        "overlay.background_alpha" => {
            let alpha = number(value)?;
            ensure((0.0..=1.0).contains(&alpha))?;
            put!(overlay.desktop_flet.visual.background_alpha = alpha)
        }
        "self_vad.speech_threshold" => put!(stt.vad_speech_threshold = threshold(value)?),
        "peer_vad.speech_threshold" => {
            put!(desktop_audio.vad_speech_threshold = threshold(value)?)
        }
        "peer_vad.hangover_ms" => put!(desktop_audio.vad_hangover_ms = duration(value)?),
        "peer_vad.pre_roll_ms" => put!(desktop_audio.vad_pre_roll_ms = duration(value)?),
        "peer_expected_languages" => {
            let languages = texts(value)?;
            ensure(languages.iter().all(|code| supported(code)))?;
            put!(
                languages.peer_expected_languages =
                    languages.into_iter().map(str::to_owned).collect()
            )
        }
        "languages" => languages(object(value)?)?,
        "custom_vocabulary" => vocabulary(object(value)?)?,
        "stt.provider" => put!(stt.provider = provider(text(value)?)?),
        "peer_stt.provider" => put!(peer_stt.provider = provider(text(value)?)?),
        "stt.cloud_free_tier_providers" => {
            let chosen = texts(value)?;
            ensure(
                !chosen.is_empty()
                    && unique(&chosen)
                    && chosen
                        .iter()
                        .all(|name| CLOUD_FREE_TIER.iter().any(|known| known.as_str() == *name)),
            )?;
            put!(
                stt.cloud_free_tier_providers = CLOUD_FREE_TIER
                    .into_iter()
                    .filter(|known| chosen.contains(&known.as_str()))
                    .collect()
            )
        }
        "stt.custom.endpoint" => put!(stt.custom.endpoint = text(value)?.to_owned()),
        "stt.custom.model" => put!(stt.custom.model = text(value)?.to_owned()),
        "stt.custom.extra_json" => put!(stt.custom.extra = json_object(text(value)?)?),
        "stt.custom.realtime_profile" => {
            put!(stt.custom.realtime_profile = RealtimeProfile::parse(text(value)?).ok_or(VALUE)?)
        }
        "stt.elevenlabs_scribe.enable_speaker_diarization" => {
            put!(stt.elevenlabs_scribe.enable_speaker_diarization = flag(value)?)
        }
        "stt.soniox.enable_speaker_diarization" => {
            put!(stt.soniox.enable_speaker_diarization = flag(value)?)
        }
        "stt.gpu_device_id" => put!(stt.gpu_device_id = text(value)?.to_owned()),
        "audio.input_host_api" => put!(audio.input_host_api = text(value)?.to_owned()),
        "audio.input_device" => put!(audio.input_device = text(value)?.to_owned()),
        "audio.output_device" => put!(desktop_audio.output_device = text(value)?.to_owned()),
        "local_llm.base_url" => {
            let url = text(value)?;
            ensure(!url.is_empty())?;
            normalize_local_llm_base_url(url)
                .map_err(|_| InvalidArguments("unsupported local LLM URL"))?;
            put!(local_llm.base_url = url.to_owned())
        }
        "local_llm.model" => {
            let model = text(value)?;
            ensure(!model.is_empty())?;
            put!(local_llm.model = model.to_owned())
        }
        "local_llm.extra_body_json" => put!(local_llm.extra_body = json_object(text(value)?)?),
        "prompts.value" | "prompts.system_prompt_override" => {
            put!(
                prompts.system_prompt_override =
                    normalize_prompt_override(text(value)?).map(str::to_owned)
            )
        }
        "telemetry.enabled" => {
            let enabled = flag(value)?;
            change(move |settings| settings.set_telemetry(enabled))
        }
        "translation.gpu_device_id" => put!(translation.gpu_device_id = text(value)?.to_owned()),
        "translation.http_extension_id" => {
            put!(translation.http_extension_id = Some(text(value)?.to_owned()))
        }
        "translation.qwen.region" => {
            put!(translation.qwen.region = QwenRegion::parse(text(value)?).ok_or(VALUE)?)
        }
        "translation.qwen.beijing.api_host" => api_host(QwenRegion::Beijing, text(value)?)?,
        "translation.qwen.singapore.api_host" => api_host(QwenRegion::Singapore, text(value)?)?,
        "translation.self_voice_route" => {
            let route = VoiceRoute::parse(text(value)?).ok_or(VALUE)?;
            change(move |settings| {
                settings.intent.translation.set_self_voice_route(route);
                settings.materialize_translation();
            })
        }
        "translation.peer_voice_route" => {
            put!(translation.peer_voice_route = VoiceRoute::parse(text(value)?).ok_or(VALUE)?)
        }
        "translation.model" => translation_model(known!(TranslationModel, text(value)?)?),
        "translation.connection" => {
            let connection = known!(Connection, text(value)?)?;
            Box::new(move |settings| {
                let model = settings.intent.translation.model.clone();
                select(settings, model, connection)
            })
        }
        "translation.connection_history" => {
            let chosen = object(value)?
                .iter()
                .map(|(model, connection)| {
                    let model = known!(TranslationModel, model.as_str())?;
                    let connection = known!(Connection, connection.as_str().ok_or(VALUE)?)?;
                    ensure(model.connections().contains(&connection))?;
                    Ok((model, connection))
                })
                .collect::<Result<Vec<_>, _>>()?;
            change(move |settings| {
                settings
                    .intent
                    .translation
                    .connection_history
                    .extend(chosen);
                settings.materialize_translation();
            })
        }
        "translation.previous_llm_model" => {
            let previous = match value {
                Value::Null => None,
                value => Some(known!(TranslationModel, text(value)?)?),
            };
            change(move |settings| {
                settings.intent.translation.previous_llm_model = previous;
                settings.materialize_translation();
            })
        }
        _ => return Err(UNKNOWN),
    })
}

fn translation_model(model: TranslationModel) -> Edit {
    Box::new(move |settings| {
        let translation = &settings.intent.translation;
        let connection = if translation.model == model {
            Some(translation.connection.clone())
        } else {
            translation
                .connection_history
                .get(&model)
                .filter(|saved| model.connections().contains(saved))
                .cloned()
                .or_else(|| model.default_connection())
        };
        select(settings, model, connection.ok_or(COMBINATION)?)
    })
}

fn select(
    settings: &mut Settings,
    model: TranslationModel,
    connection: Connection,
) -> Result<(), InvalidArguments> {
    if !model.connections().contains(&connection) {
        return Err(COMBINATION);
    }
    let translation = &mut settings.intent.translation;
    translation
        .connection_history
        .insert(model.clone(), connection.clone());
    translation.model = model;
    translation.connection = connection;
    settings.materialize_translation();
    Ok(())
}

fn api_host(region: QwenRegion, text: &str) -> Result<Edit, InvalidArguments> {
    let host = if text.is_empty() {
        String::new()
    } else {
        let (found, host) = workspace_api_host_region(text).ok_or(VALUE)?;
        ensure(found == region)?;
        host
    };
    Ok(Box::new(move |settings| {
        settings
            .set_qwen_api_host(region, &host)
            .map(drop)
            .map_err(|_| VALUE)
    }))
}

fn osc_connection(given: &Map<String, Value>) -> Result<Edit, InvalidArguments> {
    only(given, &["mode", "send_port", "receive_port"])?;
    let mode = given
        .get("mode")
        .and_then(Value::as_str)
        .and_then(OscMode::parse)
        .ok_or(VALUE)?;
    let port = |value: &Value| {
        value
            .as_u64()
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port > 0)
    };
    let receive = given.get("receive_port").and_then(port).ok_or(VALUE)?;
    let send = given
        .get("send_port")
        .map(|value| port(value).ok_or(VALUE))
        .transpose()?;
    Ok(change(move |settings| {
        let osc = &mut settings.intent.osc;
        let send = send.unwrap_or(osc.send_port);
        osc.connection_mode = mode;
        osc.port = send;
        osc.send_port = send;
        osc.receive_port = receive;
    }))
}

fn languages(given: &Map<String, Value>) -> Result<Edit, InvalidArguments> {
    const FIELDS: [&str; 7] = [
        "source",
        "secondary_source",
        "target",
        "secondary_target",
        "peer_source",
        "peer_target",
        "peer_source_mode",
    ];
    ensure(!given.is_empty())?;
    only(given, &FIELDS)?;
    let mut chosen = Vec::with_capacity(given.len());
    let mut mode = None;
    for (name, code) in given {
        let code = code.as_str().ok_or(VALUE)?;
        match name.as_str() {
            "peer_source_mode" => mode = Some(PeerSourceMode::parse(code).ok_or(VALUE)?),
            name => {
                let optional = !matches!(name, "source" | "target");
                ensure((optional && code.is_empty()) || supported(code))?;
                chosen.push((name.to_owned(), code.to_owned()));
            }
        }
    }
    Ok(change(move |settings| {
        let languages = &mut settings.intent.languages;
        for (name, code) in chosen {
            *match name.as_str() {
                "source" => &mut languages.source_language,
                "secondary_source" => &mut languages.secondary_source_language,
                "target" => &mut languages.target_language,
                "secondary_target" => &mut languages.secondary_target_language,
                "peer_source" => &mut languages.peer_source_language,
                _ => &mut languages.peer_target_language,
            } = code;
        }
        if let Some(mode) = mode {
            languages.peer_source_mode = mode;
        }
        let mut recent: Vec<String> = Vec::with_capacity(RECENT_LANGUAGES);
        for code in languages
            .recent_source_languages
            .iter()
            .chain(&languages.recent_target_languages)
        {
            let code = code.trim();
            if recent.len() < RECENT_LANGUAGES
                && !code.is_empty()
                && !recent.iter().any(|known| known == code)
            {
                recent.push(code.to_owned());
            }
        }
        languages.recent_target_languages.clone_from(&recent);
        languages.recent_source_languages = recent;
    }))
}

fn vocabulary(given: &Map<String, Value>) -> Result<Edit, InvalidArguments> {
    only(given, &["source_language", "terms"])?;
    let language = given
        .get("source_language")
        .and_then(Value::as_str)
        .ok_or(VALUE)?
        .to_owned();
    ensure(supported(&language))?;
    let terms = given.get("terms").and_then(Value::as_array).ok_or(VALUE)?;
    ensure(terms.len() <= MAX_VOCABULARY_TERMS)?;
    let terms = terms
        .iter()
        .map(|term| term.as_str().map(str::to_owned).ok_or(VALUE))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(change(move |settings| {
        let stt = &mut settings.intent.stt;
        stt.custom_terms.insert(language, terms);
        stt.custom_vocabulary_enabled = stt.custom_terms.values().any(|terms| !terms.is_empty());
    }))
}

pub(crate) fn provider(text: &str) -> Result<SttProvider, InvalidArguments> {
    known!(SttProvider, text)
}

fn ensure(valid: bool) -> Result<(), InvalidArguments> {
    if valid { Ok(()) } else { Err(VALUE) }
}

fn only(given: &Map<String, Value>, names: &[&str]) -> Result<(), InvalidArguments> {
    ensure(given.keys().all(|name| names.contains(&name.as_str())))
}

pub(crate) fn unique(values: &[&str]) -> bool {
    values
        .iter()
        .enumerate()
        .all(|(index, value)| !values[..index].contains(value))
}

fn text(value: &Value) -> Result<&str, InvalidArguments> {
    value.as_str().ok_or(TYPE)
}

fn flag(value: &Value) -> Result<bool, InvalidArguments> {
    value.as_bool().ok_or(TYPE)
}

fn number(value: &Value) -> Result<f64, InvalidArguments> {
    value.as_f64().ok_or(TYPE)
}

fn duration(value: &Value) -> Result<i64, InvalidArguments> {
    value.as_i64().filter(|duration| *duration >= 0).ok_or(TYPE)
}

fn object(value: &Value) -> Result<&Map<String, Value>, InvalidArguments> {
    value.as_object().ok_or(TYPE)
}

fn texts(value: &Value) -> Result<Vec<&str>, InvalidArguments> {
    value
        .as_array()
        .and_then(|items| items.iter().map(Value::as_str).collect())
        .ok_or(TYPE)
}

fn threshold(value: &Value) -> Result<f64, InvalidArguments> {
    let threshold = number(value)?;
    ensure((VAD_ONSET_MIN..=1.0).contains(&threshold))?;
    Ok(threshold)
}

fn json_object(text: &str) -> Result<Map<String, Value>, InvalidArguments> {
    serde_json::from_str(text).map_err(|_| VALUE)
}

fn supported(code: &str) -> bool {
    LANGUAGES.iter().any(|language| language.code == code)
}
