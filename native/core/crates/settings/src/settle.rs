use chrono::NaiveDate;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::choices::is_supported;
use crate::extensions::plain_name;
use crate::ids::*;
use crate::intent::*;
use crate::prompts::normalize_prompt_override;
use crate::services::normalize_api_host;
use crate::state::{ManagedConnection, TelemetryState, Verification, stripped};
use crate::{Invalid, Settings};

const FREE_TIER: [SttProvider; 3] = [
    SttProvider::ElevenlabsScribe,
    SttProvider::GeminiTranscribe,
    SttProvider::Deepgram,
];

pub const RESERVED_LLM_OPTIONS: [&str; 8] = [
    "function_call",
    "functions",
    "max_tokens",
    "messages",
    "model",
    "stream",
    "tool_choice",
    "tools",
];

pub const SENSITIVE_LLM_OPTIONS: [&str; 6] = [
    "api_key",
    "authorization",
    "headers",
    "password",
    "secret",
    "token",
];

const OPERATION_STATES: [&str; 11] = [
    "AUTHENTICATED",
    "ISSUE_READY",
    "CREATING",
    "CREATE_UNKNOWN",
    "RECONCILING",
    "CLEANUP_REQUIRED",
    "CLEAN",
    "RETRY_READY",
    "DELIVERY_PENDING",
    "ACTIVE",
    "FAILED",
];

impl Settings {
    pub fn normalized(mut self) -> Result<Self, Invalid> {
        self.settle();
        self.check()?;
        Ok(self)
    }

    pub fn settle(&mut self) {
        self.settle_with(|| Uuid::new_v4().simple().to_string());
    }

    pub(crate) fn settle_with(&mut self, telemetry_id: impl FnOnce() -> String) {
        let intent = &mut self.intent;
        settle_translation(&mut intent.translation);
        settle_options(&mut intent.local_llm.extra_body);
        settle_stt(&mut intent.stt);
        settle_languages(&mut intent.languages);
        raise_threshold(&mut intent.desktop_audio.vad_speech_threshold);
        settle_osc(&mut intent.osc);
        intent.integrated_context.enabled = true;
        if let Some(text) = &intent.prompts.system_prompt_override
            && normalize_prompt_override(text).is_none()
        {
            intent.prompts.system_prompt_override = None;
        }
        settle_managed(&mut self.state.managed_connection);
        if let Verification::Checked(evidence) = &self.state.provider_verification.gemini
            && (evidence.provider != "gemini" || evidence.secret_key != "gemini_api_key")
        {
            self.state.provider_verification.gemini = Verification::Unknown;
        }
        self.state.telemetry = match std::mem::take(&mut self.state.telemetry) {
            _ if !intent.telemetry.enabled => TelemetryState::default(),
            state => TelemetryState {
                anonymous_id: stripped(state.anonymous_id).or_else(|| Some(telemetry_id())),
                last_sent_date_utc: state.last_sent_date_utc.and_then(|text| iso_date(&text)),
            },
        };
    }

    pub fn check(&self) -> Result<(), Invalid> {
        let intent = &self.intent;
        let osc = &intent.osc;
        let calibration = &intent.overlay.calibration;
        let qwen = &intent.translation.qwen;
        let hosted = |region: QwenRegion| {
            let host = &qwen.endpoint(region).api_host;
            normalize_api_host(host, region).as_ref() == Ok(host)
        };
        let finite = [
            intent.stt.drain_timeout_s,
            intent.stt.vad_speech_threshold,
            intent.stt.soniox.keepalive_interval_s,
            intent.desktop_audio.vad_speech_threshold,
            calibration.offset_x,
            calibration.offset_y,
            calibration.distance,
            calibration.text_scale,
            calibration.background_alpha,
            intent.overlay.desktop_flet.visual.background_alpha,
        ]
        .iter()
        .all(|value| value.is_finite());
        for (valid, path) in [
            (finite, "number"),
            (
                hosted(QwenRegion::Beijing),
                "intent.translation.qwen.beijing.api_host",
            ),
            (
                hosted(QwenRegion::Singapore),
                "intent.translation.qwen.singapore.api_host",
            ),
            (
                intent.stt.elevenlabs_scribe.model == ELEVENLABS_SCRIBE_MODEL,
                "intent.stt.elevenlabs_scribe.model",
            ),
            (
                !intent.languages.target_language.is_empty(),
                "intent.languages.target_language",
            ),
            (
                calibration.distance > 0.0,
                "intent.overlay.calibration.distance",
            ),
            (
                calibration.text_scale > 0.0,
                "intent.overlay.calibration.text_scale",
            ),
            (
                (0.0..=1.0).contains(&calibration.background_alpha),
                "intent.overlay.calibration.background_alpha",
            ),
            (osc.send_port != 0, "intent.osc.send_port"),
            (osc.receive_port != 0, "intent.osc.receive_port"),
            (!osc.host.trim().is_empty(), "intent.osc.host"),
            (
                osc.chatbox_address.starts_with('/'),
                "intent.osc.chatbox_address",
            ),
            (osc.chatbox_max_chars > 0, "intent.osc.chatbox_max_chars"),
            (
                (0..=100).contains(&intent.voice_input.sound_volume)
                    && intent.voice_input.sound_volume % 10 == 0,
                "intent.voice_input.sound_volume",
            ),
        ] {
            if !valid {
                return Err(Invalid(path));
            }
        }
        Ok(())
    }
}

fn trim(text: &mut String) {
    if text.trim().len() != text.len() {
        *text = text.trim().to_owned();
    }
}

fn settle_translation(translation: &mut Translation) {
    if matches!(
        translation.openrouter_model.trim(),
        "deepseek/deepseek-v4.1-flash" | "deepseek/deepseek-v4.1-flash-1017"
    ) {
        translation.openrouter_model = OPENROUTER_DEEPSEEK_V4_FLASH_41.into();
    }
    if translation.model == TranslationModel::ManagedGemma26b {
        translation.connection = Connection::Gpu;
    }
    if let Some(connection) = translation
        .connection_history
        .get_mut(&TranslationModel::ManagedGemma26b)
    {
        *connection = Connection::Gpu;
    }
    trim(&mut translation.gpu_device_id);
    if let Some((backend, adapter)) = translation.gpu_device_id.split_once(':')
        && adapter.starts_with("Vulkan")
        && backend != "vulkan"
    {
        translation.gpu_device_id = adapter.to_owned();
    }
    if translation.gpu_device_id.is_empty() {
        translation.gpu_device_id = "auto".into();
    }
    for region in QwenRegion::ALL {
        let endpoint = translation.qwen.endpoint_mut(*region);
        if let Ok(host) = normalize_api_host(&endpoint.api_host, *region) {
            endpoint.api_host = host;
        }
    }
}

fn settle_options(options: &mut Map<String, Value>) {
    fn settle_value(value: &mut Value) {
        match value {
            Value::Object(options) => settle_options(options),
            Value::Array(values) => values.iter_mut().for_each(settle_value),
            _ => {}
        }
    }
    let blocked = options.keys().any(|name| {
        let name = plain_name(name);
        RESERVED_LLM_OPTIONS.contains(&name.as_str())
            || SENSITIVE_LLM_OPTIONS.contains(&name.as_str())
    });
    if blocked {
        *options = default_extra_body();
    } else {
        options.values_mut().for_each(settle_value);
    }
}

fn raise_threshold(threshold: &mut f64) {
    if (0.0..VAD_ONSET_MIN).contains(threshold) {
        *threshold = VAD_ONSET_MIN;
    }
}

fn settle_stt(stt: &mut Stt) {
    trim(&mut stt.gpu_device_id);
    if stt.gpu_device_id.is_empty() {
        stt.gpu_device_id = "auto".into();
    }
    let chosen: Vec<_> = FREE_TIER
        .into_iter()
        .filter(|provider| {
            stt.cloud_free_tier_providers
                .iter()
                .any(|name| name.as_str().trim() == provider.as_str())
        })
        .collect();
    stt.cloud_free_tier_providers = if chosen.is_empty() {
        vec![SttProvider::GeminiTranscribe]
    } else {
        chosen
    };
    raise_threshold(&mut stt.vad_speech_threshold);
    stt.low_latency_mode = true;
    if stt.soniox.model == "stt-rt-v5" {
        stt.soniox.model = "stt-rt-v6".into();
    }
}

fn settle_languages(languages: &mut Languages) {
    trim(&mut languages.target_language);
    trim(&mut languages.secondary_target_language);
    if languages.secondary_target_language == languages.target_language {
        languages.secondary_target_language.clear();
    }
    trim(&mut languages.secondary_source_language);
    if languages.secondary_source_language == languages.source_language
        || !is_supported(&languages.secondary_source_language)
    {
        languages.secondary_source_language.clear();
    }
    let mut expected: Vec<String> = Vec::with_capacity(languages.peer_expected_languages.len());
    for language in &languages.peer_expected_languages {
        let language = language.trim();
        if !language.is_empty() && !expected.iter().any(|known| known == language) {
            expected.push(language.to_owned());
        }
    }
    languages.peer_expected_languages = expected;
}

fn settle_osc(osc: &mut Osc) {
    if osc.port != OSC_SEND_PORT {
        osc.send_port = osc.port;
    }
    osc.port = osc.send_port;
    for (format, fallback) in [
        (
            &mut osc.chatbox_source_format,
            DEFAULT_CHATBOX_SOURCE_FORMAT,
        ),
        (
            &mut osc.chatbox_custom_format,
            DEFAULT_CHATBOX_CUSTOM_FORMAT,
        ),
    ] {
        if !valid_chatbox_source_format(format) {
            *format = fallback.into();
        }
    }
}

fn settle_managed(managed: &mut ManagedConnection) {
    let known_source = |source: &String| ClaimSource::parse(source).is_some();
    let source = stripped(managed.pending_delivery_ack_source.take()).filter(known_source);
    let delivery = stripped(managed.pending_delivery_ack_delivery_id.take());
    let credential = stripped(managed.pending_delivery_ack_managed_credential_ref.take());
    let expires = stripped(managed.pending_delivery_ack_expires_at.take());
    if source.is_some() && delivery.is_some() && credential.is_some() {
        managed.pending_delivery_ack_source = source;
        managed.pending_delivery_ack_delivery_id = delivery;
        managed.pending_delivery_ack_managed_credential_ref = credential;
        managed.pending_delivery_ack_expires_at = expires;
    }
    let operation = stripped(managed.pending_managed_operation_id.take())
        .filter(|id| id.starts_with("ph-mop-v1_"));
    let source = stripped(managed.pending_managed_operation_source.take()).filter(known_source);
    let installation = stripped(managed.pending_managed_operation_installation_id.take());
    let state = stripped(managed.pending_managed_operation_state.take());
    let known_state = state
        .as_deref()
        .is_none_or(|state| OPERATION_STATES.contains(&state));
    if operation.is_some() && source.is_some() && installation.is_some() && known_state {
        managed.pending_managed_operation_id = operation;
        managed.pending_managed_operation_source = source;
        managed.pending_managed_operation_installation_id = installation;
        managed.pending_managed_operation_state = state;
    }
}

pub(crate) fn iso_date(text: &str) -> Option<String> {
    let text = text.trim();
    let digits = |from: usize, to: usize| {
        text.get(from..to)
            .is_some_and(|part| part.bytes().all(|byte| byte.is_ascii_digit()))
    };
    let format = match text.len() {
        10 if digits(0, 4) && digits(5, 7) && digits(8, 10) => "%Y-%m-%d",
        8 if digits(0, 8) => "%Y%m%d",
        10 if text.contains('W') => "%G-W%V-%u",
        8 if text.contains('W') => "%GW%V%u",
        _ => return None,
    };
    Some(
        NaiveDate::parse_from_str(text, format)
            .ok()?
            .format("%Y-%m-%d")
            .to_string(),
    )
}

pub fn valid_chatbox_source_format(format: &str) -> bool {
    format.chars().count() <= 120
        && format
            .split('\n')
            .flat_map(|line| line.split("\\n"))
            .any(|line| line.contains("{translation}") && !quotes_previous(line))
}

pub fn normalize_chatbox_source_format<'a>(format: &'a str, fallback: &'a str) -> &'a str {
    if valid_chatbox_source_format(format) {
        format
    } else {
        fallback
    }
}

fn quotes_previous(line: &str) -> bool {
    line.match_indices("{previous_").any(|(at, start)| {
        let rest = &line[at + start.len()..];
        ["original", "translation"].iter().any(|name| {
            rest.strip_prefix(name).is_some_and(|rest| {
                let seconds = rest.strip_prefix(':').map(|rest| {
                    let digits = rest.trim_start_matches(char::is_numeric);
                    (digits.len() < rest.len(), digits)
                });
                match seconds {
                    Some((counted, rest)) => counted && rest.starts_with('}'),
                    None => rest.starts_with('}'),
                }
            })
        })
    })
}
