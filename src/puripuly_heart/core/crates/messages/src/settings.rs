use serde_json::json;

use crate::schema::{Definitions, Described, Object, described, with_rules};

defined_names! {
    enum PhotoSelection {
        Luna = "luna",
        Gemini = "gemini",
        Custom = "custom",
    }
    enum ChatboxSource {
        On = "on",
        Off = "off",
        Custom = "custom",
    }
    enum OverlayMode {
        Steamvr = "steamvr",
        SteamvrCompatibility = "steamvr_compatibility",
        Desktop = "desktop",
    }
    enum VoiceHand {
        Left = "left",
        Right = "right",
    }
}

inline_names! {
    enum OscConnectionMode {
        Automatic = "automatic",
        Manual = "manual",
        Off = "off",
    }
}

objects! {
    struct OscConnection {
        mode: OscConnectionMode,
        send_port: u16 ["minimum": 1, "maximum": 65535],
        receive_port: u16 ["minimum": 1, "maximum": 65535],
    }
    struct Calibration {
        anchor: String,
        distance: f64,
        offset_x: f64,
        offset_y: f64,
        text_scale: f64,
    }
}

macro_rules! settings {
    ($($field:ident = $name:literal: $kind:ty $([$($rule:tt)*])?,)*) => {
        pub const SETTING_NAMES: &[&str] = &[$($name),*];

        #[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct SettingsValues {
            $(#[serde(rename = $name)] pub $field: $kind,)*
        }

        #[derive(Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct SettingsChanges {
            $(#[serde(rename = $name, skip_serializing_if = "Option::is_none")] pub $field: Option<$kind>,)*
        }

        impl std::fmt::Debug for SettingsValues {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("SettingsValues")
            }
        }

        impl std::fmt::Debug for SettingsChanges {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.debug_tuple("SettingsChanges").field(&self.names()).finish()
            }
        }

        impl SettingsValues {
            pub fn apply(&mut self, changes: SettingsChanges) {
                $(if let Some(value) = changes.$field {
                    self.$field = value;
                })*
            }
        }

        impl SettingsChanges {
            pub fn names(&self) -> Vec<&'static str> {
                [$((self.$field.is_some(), $name)),*]
                    .into_iter()
                    .filter_map(|(set, name)| set.then_some(name))
                    .collect()
            }
        }

        impl Described for SettingsChanges {
            fn describe(definitions: &mut Definitions) -> serde_json::Value {
                definitions.define("SettingsChanges", |definitions| {
                    let mut object = Object::new(Some(
                        "Only the settings to change. Every setting not named keeps its value.",
                    ));
                    $(object.optional(
                        $name,
                        with_rules(<$kind>::describe(definitions), json!({ $($($rule)*)? })),
                    );)*
                    object.finish()
                })
            }
        }
    };
}

settings! {
    audio_input_device = "audio.input_device": String ["maxLength": 4096],
    audio_input_host_api = "audio.input_host_api": String ["maxLength": 4096],
    audio_loopback_target = "audio.loopback_target": String ["maxLength": 4096],
    chatbox_activation_notice_enabled = "chatbox.activation_notice.enabled": bool,
    chatbox_custom_format = "chatbox.custom_format": String ["maxLength": 4096],
    chatbox_source = "chatbox.source": ChatboxSource,
    clipboard_enabled = "clipboard.enabled": bool,
    languages_peer_source = "languages.peer_source": String ["maxLength": 4096],
    languages_peer_target = "languages.peer_target": String ["maxLength": 4096],
    languages_secondary_source = "languages.secondary_source": String ["maxLength": 4096],
    languages_secondary_target = "languages.secondary_target": String ["maxLength": 4096],
    languages_source = "languages.source": String ["maxLength": 4096],
    languages_target = "languages.target": String ["maxLength": 4096],
    local_llm_base_url = "local_llm.base_url": String ["maxLength": 4096],
    local_llm_extra_body_json = "local_llm.extra_body_json": String ["maxLength": 65536],
    local_llm_model = "local_llm.model": String ["maxLength": 4096],
    locale = "locale": String ["maxLength": 4096],
    osc_connection = "osc.connection": OscConnection,
    overlay_background_alpha = "overlay.background_alpha": f64 ["minimum": 0, "maximum": 1],
    overlay_calibration = "overlay.calibration": Calibration,
    overlay_desktop_size = "overlay.desktop_size": String ["maxLength": 4096],
    overlay_mode = "overlay.mode": OverlayMode,
    overlay_peer_original_enabled = "overlay.peer_original.enabled": bool,
    overlay_swap_caption_languages = "overlay.swap_caption_languages": bool,
    overlay_translation_enabled = "overlay.translation.enabled": bool,
    peer_expected_languages = "peer_expected_languages": Vec<String> ["items": {"type": "string", "maxLength": 4096}, "maxItems": 1000],
    peer_vad_hangover_ms = "peer_vad.hangover_ms": u32 ["minimum": 0, "maximum": 60000],
    peer_vad_pre_roll_ms = "peer_vad.pre_roll_ms": u32 ["minimum": 0, "maximum": 60000],
    peer_vad_speech_threshold = "peer_vad.speech_threshold": f64 ["minimum": 0, "maximum": 1],
    photo_base_url = "photo.base_url": String ["maxLength": 4096],
    photo_coordinates = "photo.coordinates": String ["maxLength": 4096],
    photo_delete_translated = "photo.delete_translated": bool,
    photo_enabled = "photo.enabled": bool,
    photo_extra_body_json = "photo.extra_body_json": String ["maxLength": 65536],
    photo_gemini_fallback = "photo.gemini_fallback": String ["maxLength": 4096],
    photo_model = "photo.model": String ["maxLength": 4096],
    photo_route = "photo.route": String ["maxLength": 4096],
    photo_selection = "photo.selection": PhotoSelection,
    prompt_text = "prompt.text": String ["maxLength": 65536],
    readings_japanese_furigana = "readings.japanese_furigana": bool,
    readings_korean_romanization = "readings.korean_romanization": bool,
    readings_mandarin_pinyin = "readings.mandarin_pinyin": bool,
    recognition_peer = "recognition.peer": String ["maxLength": 4096],
    recognition_self = "recognition.self": String ["maxLength": 4096],
    self_vad_speech_threshold = "self_vad.speech_threshold": f64 ["minimum": 0, "maximum": 1],
    stt_cloud_free_tier_providers = "stt.cloud_free_tier_providers": Vec<String> ["items": {"type": "string", "maxLength": 4096}, "maxItems": 1000],
    stt_custom_endpoint = "stt.custom.endpoint": String ["maxLength": 4096],
    stt_custom_extra_json = "stt.custom.extra_json": String ["maxLength": 65536],
    stt_custom_model = "stt.custom.model": String ["maxLength": 4096],
    stt_custom_realtime_profile = "stt.custom.realtime_profile": String ["maxLength": 4096],
    stt_gpu_device_id = "stt.gpu_device_id": String ["maxLength": 4096],
    stt_speaker_diarization = "stt.speaker_diarization": bool,
    telemetry_enabled = "telemetry.enabled": bool,
    translation_connection = "translation.connection": String ["maxLength": 4096],
    translation_gpu_device_id = "translation.gpu_device_id": String ["maxLength": 4096],
    translation_http_extension_id = "translation.http_extension_id": String ["maxLength": 4096],
    translation_qwen_api_host = "translation.qwen.api_host": String ["maxLength": 4096],
    translation_qwen_region = "translation.qwen.region": String ["maxLength": 4096],
    translation_selection = "translation.selection": String ["maxLength": 4096],
    vocabulary_terms = "vocabulary.terms": Vec<String> ["items": {"type": "string", "maxLength": 4096}, "maxItems": 1000],
    voice_input_enabled = "voice_input.enabled": bool,
    voice_input_guide_seen = "voice_input.guide_seen": bool,
    voice_input_hand = "voice_input.hand": VoiceHand,
    voice_input_haptics = "voice_input.haptics": bool,
    voice_input_sound_muted = "voice_input.sound_muted": bool,
    voice_input_sound_volume = "voice_input.sound_volume": u32 ["minimum": 0, "maximum": 100],
    vrc_mic_intercept_enabled = "vrc_mic_intercept.enabled": bool,
}

impl Described for SettingsValues {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        definitions.define("SettingsValues", |definitions| {
            described(
                Some(
                    "Every setting. One listed in withheld is empty because it holds private data.",
                ),
                json!({
                    "allOf": [SettingsChanges::describe(definitions)],
                    "required": SETTING_NAMES,
                }),
            )
        })
    }
}
