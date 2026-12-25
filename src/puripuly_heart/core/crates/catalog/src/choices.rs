use std::borrow::Cow;

use puripuly_settings::{
    CredentialSource, ELEVENLABS_SCRIBE_MODEL, GEMINI_TRANSCRIBE_MODEL, LANGUAGES, LlmProvider,
    OPENROUTER_DEEPSEEK_V4_FLASH_41, OPENROUTER_GEMMA_4_26B, OPENROUTER_GEMMA_4_31B,
    OPENROUTER_GPT_6_LUNA, OPENROUTER_QWEN_35_FLASH, OscMode, OverlayAnchor, OverlaySize,
    OverlayTarget, PeerSourceMode, PhotoCoordinates, PhotoRoute, QwenRegion, RealtimeProfile,
    Settings, SttProvider, TranslationModel, VoiceRoute, WASAPI_COMPATIBILITY,
};
use puripuly_view::{Devices, Gpu, LOCALES, LoopbackTarget, ModelState, loopback_value};
use serde_json::{Map, Value, json};

use crate::fields::{
    CLOUD_FREE_TIER, FIELDS, FREE_FORM, Kind, MAX_VOCABULARY_TERMS, WASAPI, actual_host_api, names,
};
use crate::local::{GpuState, recognition_choices};
use crate::names::{accepted, secret_names};
use crate::status::{Base, audio_devices};

const BACKENDS: [&str; 2] = ["cpu", "gpu"];
const OPENROUTER_ALIASES: [&str; 7] = [
    "gemma4_26b_31b_managed",
    "gemma4_26b_31b_byok",
    "qwen35_flash_managed",
    "qwen35_flash_byok",
    "deepseek_v4_flash_41_managed",
    "deepseek_v4_flash_41_byok",
    "gpt_6_luna_byok",
];

#[derive(Clone, Copy, Debug, Default)]
pub struct Offered<'a> {
    pub devices: Option<&'a Devices>,
    pub targets: &'a [LoopbackTarget],
    pub extension_ids: &'a [&'a str],
    pub extension_secrets: &'a [&'a str],
    pub extension_errors: usize,
    pub models: &'a [ModelState],
    pub gpu: Option<&'a GpuState>,
}

pub fn settings_choices(base: Base<'_>, settings: &Settings, offered: Offered<'_>) -> Value {
    let audio = audio(settings, offered);
    let intent = &settings.intent;
    let recognition = gpus(
        &intent.stt.gpu_device_id,
        offered.devices.and_then(|d| d.recognition_gpus.as_deref()),
    );
    let translation = gpus(
        &intent.translation.gpu_device_id,
        offered.devices.and_then(|d| d.translation_gpus.as_deref()),
    );
    let mut extension_ids = offered.extension_ids.to_vec();
    extension_ids.sort_unstable();
    let extension_choices = [&[""], &extension_ids[..]].concat();
    let connections: Map<String, Value> = TranslationModel::ALL
        .iter()
        .map(|model| (model.as_str().to_owned(), json!(model.connections())))
        .collect();
    let choices = json!({
        "locale": LOCALES,
        "languages": languages(&intent.languages.source_language),
        "peer_expected_languages": language_codes().collect::<Vec<_>>(),
        "stt.provider": SttProvider::ALL,
        "peer_stt.provider": SttProvider::ALL,
        "stt.cloud_free_tier_providers": CLOUD_FREE_TIER,
        "stt.custom.realtime_profile": RealtimeProfile::ALL,
        "translation.model": TranslationModel::ALL,
        "translation.self_voice_route": VoiceRoute::ALL,
        "translation.peer_voice_route": VoiceRoute::ALL,
        "translation.connection": connections,
        "translation.previous_llm_model": TranslationModel::ALL,
        "translation.connection_history": connections,
        "translation.qwen.region": QwenRegion::ALL,
        "translation.http_extension_id": extension_choices,
        "stt.gpu_device_id": recognition,
        "translation.gpu_device_id": translation,
        "audio.input_host_api": audio["input_host_apis"],
        "audio.input_device": audio["input_devices"],
        "audio.output_device": audio["output_devices"],
        "overlay.target": OverlayTarget::ALL,
        "photo.route": PhotoRoute::ALL,
        "photo.coordinates": PhotoCoordinates::ALL,
        "overlay.desktop_size": OverlaySize::ALL,
        "osc.connection.mode": OscMode::ALL,
    });
    let field_types: Map<String, Value> = FIELDS
        .iter()
        .map(|(name, kind)| ((*name).to_owned(), kind.as_str().into()))
        .collect();
    let calibration = [
        "offset_x",
        "offset_y",
        "distance",
        "text_scale",
        "background_alpha",
    ];
    let targets = &audio["capture_targets"];
    let recognition_models = recognition_choices(offered.models);
    let looked = offered.gpu.is_some_and(|gpu| gpu.looked);
    let look_failure = offered.gpu.and_then(|gpu| gpu.look_failure);
    base.answer(json!({
        "fields": names(),
        "field_types": field_types,
        "field_schemas": field_schemas(&choices),
        "command_choices": {
            "capture.set.channel": ["self", "peer"],
            "provider.apply.channel": ["self", "peer", "both"],
            "models.backend": BACKENDS,
            "auth.provider": accepted("auth.login", "provider"),
            "overlay.calibration.action": accepted("overlay.calibrate", "action"),
            "overlay.calibration.fields": {
                "anchor": OverlayAnchor::ALL,
                "numeric": calibration,
            },
            "secrets.names":
                secret_names(offered.extension_secrets.iter().copied()).collect::<Vec<_>>(),
            "audio.target.options": targets,
            "models.install.ids": recognition_models,
        },
        "free_form_fields": FREE_FORM,
        "choices": choices,
        "providers": {
            "stt": SttProvider::ALL,
            "llm": LlmProvider::ALL,
            "translation_models": choices["translation.connection"],
            "qwen_llm_models": ["qwen3.5-flash", "qwen3.8-flash"],
            "openrouter_models": [
                OPENROUTER_GEMMA_4_26B,
                OPENROUTER_GEMMA_4_31B,
                OPENROUTER_QWEN_35_FLASH,
                OPENROUTER_DEEPSEEK_V4_FLASH_41,
                OPENROUTER_GPT_6_LUNA,
            ],
            "openrouter_selection_aliases": OPENROUTER_ALIASES,
            "openrouter_credential_sources": CredentialSource::ALL,
            "deepseek_llm_models": ["deepseek-flash"],
            "local_llm_backends": ["ollama"],
        },
        "audio": audio,
        "gpu": {
            "backends": BACKENDS,
            "devices": choices["stt.gpu_device_id"],
            "discovery": {
                "attempted": looked,
                "failed": look_failure.is_some(),
                "state": look_failure,
            },
        },
        "models": {
            "local_asr": recognition_models,
            "local_asr_owner_available": !offered.models.is_empty(),
            "stt": {
                "deepgram": ["nova-3"],
                "gemini_transcribe": [GEMINI_TRANSCRIBE_MODEL],
                "elevenlabs_scribe": [ELEVENLABS_SCRIBE_MODEL],
                "qwen_audio": ["qwen-audio-3.1-asr-flash-streaming"],
                "soniox": ["stt-rt-v6"],
            },
        },
        "extensions": {
            "translation_http_ids": extension_ids,
            "load_error_count": offered.extension_errors,
        },
        "overlay": {
            "targets": OverlayTarget::ALL,
            "desktop_sizes": OverlaySize::ALL,
            "calibration_fields": {
                "anchor": OverlayAnchor::ALL,
                "offset_x": { "type": "number" },
                "offset_y": { "type": "number" },
                "distance": { "type": "number", "exclusiveMinimum": 0 },
                "text_scale": { "type": "number", "exclusiveMinimum": 0 },
                "background_alpha": { "type": "number", "minimum": 0, "maximum": 1 },
            },
        },
        "osc_modes": OscMode::ALL,
        "hardware_status": {
            "audio_errors": audio["errors"],
            "gpu_discovery_attempted": looked,
            "gpu_discovery_failed": look_failure.is_some(),
            "extension_load_error_count": offered.extension_errors,
        },
    }))
}

fn language_codes() -> impl Iterator<Item = &'static str> {
    let mut languages: Vec<_> = LANGUAGES.iter().collect();
    languages.sort_unstable_by_key(|language| language.name);
    languages.into_iter().map(|language| language.code)
}

fn languages(primary: &str) -> Value {
    json!({
        "codes": language_codes().collect::<Vec<_>>(),
        "secondary_source_codes":
            language_codes().filter(|code| *code != primary).collect::<Vec<_>>(),
        "secondary_source_unset": "",
        "secondary_target_unset": "",
        "peer_source_modes": PeerSourceMode::ALL,
    })
}

fn option(value: &str, available: bool) -> Value {
    json!({ "value": value, "available": available })
}

fn listed(options: &[Value], value: &str) -> bool {
    options.iter().any(|option| option["value"] == value)
}

fn gpus(selected: &str, found: Option<&[Gpu]>) -> Vec<Value> {
    let found = found.unwrap_or_default();
    let mut options = vec![option("auto", true)];
    options.extend(
        found
            .iter()
            .map(|gpu| json!({ "value": gpu.id, "display_name": gpu.name, "available": true })),
    );
    if !listed(&options, selected) {
        let physical = selected.strip_prefix("vulkan:").unwrap_or(selected);
        let available = listed(&options[1..], physical);
        options.push(option(selected, available));
    }
    options
}

fn audio(settings: &Settings, offered: Offered<'_>) -> Map<String, Value> {
    let empty = Devices::default();
    let devices = offered.devices.unwrap_or(&empty);
    let intent = &settings.intent;
    let known = |api: &str| devices.host_apis.iter().any(|known| known == api);
    let compatible = known(WASAPI);

    let selected = intent.audio.input_host_api.as_str();
    let mut host_apis: Vec<Cow<'_, str>> = vec!["".into()];
    host_apis.extend(devices.host_apis.iter().map(|api| Cow::from(api.as_str())));
    if compatible {
        host_apis.push(WASAPI_COMPATIBILITY.into());
    }
    if !host_apis.iter().any(|api| api == selected) {
        host_apis.push(selected.into());
    }
    let host_apis: Vec<Value> = host_apis
        .iter()
        .map(|api| {
            let available =
                api.is_empty() || known(api) || (api == WASAPI_COMPATIBILITY && compatible);
            option(api, available)
        })
        .collect();

    let actual = actual_host_api(selected);
    let microphone = |name: &str, host_api: &str, available: bool| json!({ "value": name, "host_api": host_api, "available": available });
    let mut inputs: Vec<Value> = devices
        .microphones
        .iter()
        .map(|found| {
            let available = actual.is_empty() || found.host_api == actual;
            microphone(&found.name, &found.host_api, available)
        })
        .collect();
    let input = intent.audio.input_device.as_str();
    if !input.is_empty() && !listed(&inputs, input) {
        inputs.push(microphone(input, selected, false));
    }

    let mut audio = audio_devices(settings, offered.devices);
    let mut outputs = vec![option("", true)];
    if let Some(Value::Array(names)) = audio.get("loopback_outputs") {
        outputs.extend(
            names
                .iter()
                .filter_map(Value::as_str)
                .map(|name| option(name, true)),
        );
    }
    let output = intent.desktop_audio.output_device.as_str();
    if !listed(&outputs, output) {
        outputs.push(option(output, false));
    }

    let mut targets: Vec<Value> = offered
        .targets
        .iter()
        .map(|target| option(&target.value, target.selectable))
        .collect();
    let target = loopback_value(&intent.desktop_audio.capture_target);
    if !listed(&targets, &target) {
        targets.push(option(&target, false));
    }
    audio.insert("input_host_apis".into(), host_apis.into());
    audio.insert("input_devices".into(), inputs.into());
    audio.insert("output_devices".into(), outputs.into());
    audio.insert("capture_targets".into(), targets.into());
    audio.insert("selected_capture_target".into(), target.into());
    audio
}

fn field_schemas(choices: &Value) -> Map<String, Value> {
    let mut schemas: Map<String, Value> = FIELDS
        .iter()
        .map(|(name, kind)| {
            let mut schema =
                json!({ "type": kind.as_str(), "free_form": FREE_FORM.contains(name) });
            if choices.get(*name).is_some() {
                schema["choices"] = format!("/choices/{name}").into();
            }
            if *kind == Kind::OptionalText {
                schema["nullable"] = true.into();
            }
            ((*name).to_owned(), schema)
        })
        .collect();
    let language = json!({ "type": "string", "choices": "/choices/languages/codes" });
    let optional = json!({
        "type": "string",
        "choices": "/choices/languages/codes",
        "empty_allowed": true,
    });
    let port = json!({ "type": "integer", "minimum": 1, "maximum": 65535 });
    let share = json!({ "type": "number", "minimum": 0, "maximum": 1 });
    let threshold = json!({ "type": "number", "minimum": 0.1, "maximum": 1 });
    let duration = json!({ "type": "integer", "minimum": 0 });
    let number = json!({ "type": "number" });
    let positive = json!({ "type": "number", "exclusiveMinimum": 0 });
    let exact = [
        (
            "peer_expected_languages",
            json!({
                "type": "array<string>",
                "items": "/choices/peer_expected_languages",
                "empty_allowed": true,
            }),
        ),
        (
            "stt.cloud_free_tier_providers",
            json!({
                "type": "array<string>",
                "items": "/choices/stt.cloud_free_tier_providers",
                "min_items": 1,
                "unique": true,
            }),
        ),
        (
            "languages",
            json!({
                "type": "object",
                "required": [],
                "properties": {
                    "source": language,
                    "secondary_source": optional,
                    "target": language,
                    "secondary_target": optional,
                    "peer_source": optional,
                    "peer_target": optional,
                    "peer_source_mode": {
                        "type": "string",
                        "choices": "/choices/languages/peer_source_modes",
                    },
                },
            }),
        ),
        (
            "custom_vocabulary",
            json!({
                "type": "object",
                "required": ["source_language", "terms"],
                "properties": {
                    "source_language": language,
                    "terms": {
                        "type": "array<string>",
                        "free_form": true,
                        "max_items": MAX_VOCABULARY_TERMS,
                    },
                },
            }),
        ),
        (
            "translation.connection_history",
            json!({
                "type": "object",
                "key_choices": "/choices/translation.model",
                "value_choices_by_key": "/choices/translation.connection",
            }),
        ),
        (
            "osc.connection",
            json!({
                "type": "object",
                "required": ["mode", "receive_port"],
                "properties": {
                    "mode": { "type": "string", "choices": "/choices/osc.connection.mode" },
                    "send_port": port,
                    "receive_port": port,
                },
            }),
        ),
        ("overlay.background_alpha", share.clone()),
        ("self_vad.speech_threshold", threshold.clone()),
        ("peer_vad.speech_threshold", threshold),
        ("peer_vad.hangover_ms", duration.clone()),
        ("peer_vad.pre_roll_ms", duration),
        (
            "overlay.calibration",
            json!({
                "type": "object",
                "required": [
                    "anchor",
                    "offset_x",
                    "offset_y",
                    "distance",
                    "text_scale",
                    "background_alpha",
                ],
                "properties": {
                    "anchor": {
                        "type": "string",
                        "choices": "/overlay/calibration_fields/anchor",
                    },
                    "offset_x": number,
                    "offset_y": number,
                    "distance": positive,
                    "text_scale": positive,
                    "background_alpha": share,
                },
            }),
        ),
    ];
    schemas.extend(exact.map(|(name, schema)| (name.to_owned(), schema)));
    schemas
}
