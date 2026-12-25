use puripuly_base::Channel;
use puripuly_messages::{
    Calibration, ChatboxSource, OscConnection, OscConnectionMode, OverlayMode, PhotoSelection,
    SettingsValues, VoiceHand,
};
use puripuly_settings::{
    Connection, CustomSttMode, DEFAULT_CHATBOX_CUSTOM_FORMAT, DEFAULT_CHATBOX_SOURCE_FORMAT,
    EndpointMode, Hand, Osc, OscMode, OverlayTarget, PeerSourceMode, PhotoRoute, Settings,
    SttProvider, TranslationModel, VoiceRoute, contains_private_transport_value,
    normalize_chatbox_source_format, private_options, resolve_prompt, to_text,
};
use serde_json::{Map, Value};

use crate::loopback::loopback_value;

pub(crate) const AUTOMATIC: &str = "auto";
pub(crate) const DIRECT_VOICE: &str = "gemini-4-live-translate";
pub(crate) const GEMMA_CPU: &str = "managed_gemma_cpu";
pub(crate) const GEMMA_GPU: &str = "managed_gemma_gpu";

#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    pub values: SettingsValues,
    pub withheld: Vec<&'static str>,
}

pub(crate) struct LanguageValues<'a> {
    pub source: &'a str,
    pub secondary_source: &'a str,
    pub target: &'a str,
    pub secondary_target: &'a str,
    pub peer_source: &'a str,
    pub peer_target: &'a str,
}

pub fn recognition_choice(settings: &Settings, channel: Channel) -> &str {
    if settings.uses_direct_voice(channel) {
        return VoiceRoute::GeminiLiveTranslate.as_str();
    }
    let provider = match channel {
        Channel::Own => &settings.intent.stt.provider,
        Channel::Peer => &settings.intent.peer_stt.provider,
    };
    match (provider, &settings.intent.stt.custom.mode) {
        (SttProvider::Custom, CustomSttMode::Realtime) => SttProvider::CustomRealtime.as_str(),
        (SttProvider::Custom, _) => SttProvider::CustomOffline.as_str(),
        _ => provider.as_str(),
    }
}

pub fn translation_choice(settings: &Settings) -> &str {
    if settings.uses_direct_voice(Channel::Own) {
        return VoiceRoute::GeminiLiveTranslate.as_str();
    }
    let translation = &settings.intent.translation;
    match (&translation.model, &translation.connection) {
        (TranslationModel::ManagedGemma, Connection::Gpu) => GEMMA_GPU,
        (TranslationModel::ManagedGemma, _) => GEMMA_CPU,
        (model, _) => model.as_str(),
    }
}

pub(crate) fn language_values(settings: &Settings) -> LanguageValues<'_> {
    let languages = &settings.intent.languages;
    LanguageValues {
        source: &languages.source_language,
        secondary_source: settings.effective_secondary_source_language(),
        target: &languages.target_language,
        secondary_target: &languages.secondary_target_language,
        peer_source: match languages.peer_source_mode {
            PeerSourceMode::Auto => AUTOMATIC,
            PeerSourceMode::Manual => languages.effective_peer_source(),
        },
        peer_target: languages.effective_peer_target(),
    }
}

pub(crate) fn photo_selection(route: PhotoRoute) -> PhotoSelection {
    match route {
        PhotoRoute::Gemini => PhotoSelection::Gemini,
        PhotoRoute::Custom => PhotoSelection::Custom,
        PhotoRoute::Managed | PhotoRoute::Chatgpt | PhotoRoute::Openai => PhotoSelection::Luna,
    }
}

pub(crate) fn chatbox_source(osc: &Osc) -> ChatboxSource {
    let format =
        normalize_chatbox_source_format(&osc.chatbox_source_format, DEFAULT_CHATBOX_SOURCE_FORMAT);
    if !osc.chatbox_include_source {
        ChatboxSource::Off
    } else if format == DEFAULT_CHATBOX_SOURCE_FORMAT {
        ChatboxSource::On
    } else {
        ChatboxSource::Custom
    }
}

pub(crate) fn withheld(settings: &Settings) -> Vec<&'static str> {
    let intent = &settings.intent;
    let custom = &intent.stt.custom;
    [
        (
            "local_llm.base_url",
            contains_private_transport_value(&intent.local_llm.base_url),
        ),
        (
            "local_llm.extra_body_json",
            private_options(&intent.local_llm.extra_body),
        ),
        (
            "photo.base_url",
            contains_private_transport_value(&intent.photo.base_url),
        ),
        (
            "photo.extra_body_json",
            private_options(&intent.photo.extra_body),
        ),
        (
            "stt.custom.endpoint",
            contains_private_transport_value(&custom.endpoint),
        ),
        ("stt.custom.extra_json", private_options(&custom.extra)),
    ]
    .into_iter()
    .filter_map(|(name, private)| private.then_some(name))
    .collect()
}

pub fn project_settings(settings: &Settings) -> Projection {
    let withheld = withheld(settings);
    let shown = |name: &str, value: &str| {
        if withheld.contains(&name) {
            String::new()
        } else {
            value.to_owned()
        }
    };
    let options = |name: &str, value: &Map<String, Value>| {
        if withheld.contains(&name) {
            String::new()
        } else {
            to_text(&Value::Object(value.clone()))
        }
    };
    let intent = &settings.intent;
    let languages = language_values(settings);
    let (stt, translation, photo, osc) =
        (&intent.stt, &intent.translation, &intent.photo, &intent.osc);
    let (overlay, desktop, voice) = (
        &intent.overlay,
        &intent.overlay.desktop_flet,
        &intent.voice_input,
    );
    let endpoint = translation.qwen.endpoint(translation.qwen.region);
    let values = SettingsValues {
        audio_input_device: intent.audio.input_device.clone(),
        audio_input_host_api: intent.audio.input_host_api.clone(),
        audio_loopback_target: loopback_value(&intent.desktop_audio.capture_target),
        chatbox_activation_notice_enabled: osc.activation_notice_enabled,
        chatbox_custom_format: normalize_chatbox_source_format(
            &osc.chatbox_custom_format,
            DEFAULT_CHATBOX_CUSTOM_FORMAT,
        )
        .to_owned(),
        chatbox_source: chatbox_source(osc),
        clipboard_enabled: intent.clipboard.auto_translate_enabled,
        languages_peer_source: languages.peer_source.to_owned(),
        languages_peer_target: languages.peer_target.to_owned(),
        languages_secondary_source: languages.secondary_source.to_owned(),
        languages_secondary_target: languages.secondary_target.to_owned(),
        languages_source: languages.source.to_owned(),
        languages_target: languages.target.to_owned(),
        local_llm_base_url: shown("local_llm.base_url", &intent.local_llm.base_url),
        local_llm_extra_body_json: options(
            "local_llm.extra_body_json",
            &intent.local_llm.extra_body,
        ),
        local_llm_model: intent.local_llm.model.clone(),
        locale: intent.ui.locale.clone(),
        osc_connection: OscConnection {
            mode: match osc.connection_mode {
                OscMode::Automatic => OscConnectionMode::Automatic,
                OscMode::Manual => OscConnectionMode::Manual,
                OscMode::Off => OscConnectionMode::Off,
            },
            send_port: osc.send_port,
            receive_port: osc.receive_port,
        },
        overlay_background_alpha: desktop.visual.background_alpha,
        overlay_calibration: Calibration {
            anchor: overlay.calibration.anchor.as_str().to_owned(),
            distance: overlay.calibration.distance,
            offset_x: overlay.calibration.offset_x,
            offset_y: overlay.calibration.offset_y,
            text_scale: overlay.calibration.text_scale,
        },
        overlay_desktop_size: desktop.size_preset.as_str().to_owned(),
        overlay_mode: if overlay.target == OverlayTarget::Desktop {
            OverlayMode::Desktop
        } else if overlay.vr_compatibility_mode {
            OverlayMode::SteamvrCompatibility
        } else {
            OverlayMode::Steamvr
        },
        overlay_peer_original_enabled: overlay.show_peer_original,
        overlay_swap_caption_languages: desktop.swap_caption_languages,
        overlay_translation_enabled: overlay.show_translation,
        peer_expected_languages: intent.languages.peer_expected_languages.clone(),
        peer_vad_hangover_ms: whole(intent.desktop_audio.vad_hangover_ms),
        peer_vad_pre_roll_ms: whole(intent.desktop_audio.vad_pre_roll_ms),
        peer_vad_speech_threshold: intent.desktop_audio.vad_speech_threshold,
        photo_base_url: shown("photo.base_url", &photo.base_url),
        photo_coordinates: photo.coordinates.as_str().to_owned(),
        photo_delete_translated: photo.delete_translated,
        photo_enabled: photo.enabled,
        photo_extra_body_json: options("photo.extra_body_json", &photo.extra_body),
        photo_gemini_fallback: photo.gemini_fallback.as_str().to_owned(),
        photo_model: photo.model.clone(),
        photo_route: photo.route.as_str().to_owned(),
        photo_selection: photo_selection(photo.route),
        prompt_text: resolve_prompt(intent.prompts.system_prompt_override.as_deref(), None)
            .to_owned(),
        readings_japanese_furigana: intent.readings.japanese_furigana,
        readings_korean_romanization: intent.readings.korean_romanization,
        readings_mandarin_pinyin: intent.readings.mandarin_pinyin,
        recognition_peer: recognition_choice(settings, Channel::Peer).to_owned(),
        recognition_self: recognition_choice(settings, Channel::Own).to_owned(),
        self_vad_speech_threshold: stt.vad_speech_threshold,
        stt_cloud_free_tier_providers: stt
            .cloud_free_tier_providers
            .iter()
            .map(|provider| provider.as_str().to_owned())
            .collect(),
        stt_custom_endpoint: shown("stt.custom.endpoint", &stt.custom.endpoint),
        stt_custom_extra_json: options("stt.custom.extra_json", &stt.custom.extra),
        stt_custom_model: stt.custom.model.clone(),
        stt_custom_realtime_profile: stt.custom.realtime_profile.as_str().to_owned(),
        stt_gpu_device_id: stt.gpu_device_id.clone(),
        stt_speaker_diarization: if intent.peer_stt.provider == SttProvider::ElevenlabsScribe {
            stt.elevenlabs_scribe.enable_speaker_diarization
        } else {
            stt.soniox.enable_speaker_diarization
        },
        telemetry_enabled: intent.telemetry.enabled,
        translation_connection: translation.connection.as_str().to_owned(),
        translation_gpu_device_id: translation.gpu_device_id.clone(),
        translation_http_extension_id: translation.http_extension_id.clone().unwrap_or_default(),
        translation_qwen_api_host: match endpoint.endpoint_mode {
            EndpointMode::WorkspaceDedicated => endpoint.api_host.clone(),
            EndpointMode::LegacyShared => String::new(),
        },
        translation_qwen_region: translation.qwen.region.as_str().to_owned(),
        translation_selection: translation_choice(settings).to_owned(),
        vocabulary_terms: stt
            .custom_terms
            .get(&intent.languages.source_language)
            .cloned()
            .unwrap_or_default(),
        voice_input_enabled: voice.enabled,
        voice_input_guide_seen: voice.guide_seen,
        voice_input_hand: match voice.hand {
            Hand::Left => VoiceHand::Left,
            Hand::Right => VoiceHand::Right,
        },
        voice_input_haptics: voice.haptics,
        voice_input_sound_muted: voice.sound_muted,
        voice_input_sound_volume: whole(voice.sound_volume),
        vrc_mic_intercept_enabled: osc.vrc_mic_intercept,
    };
    Projection { values, withheld }
}

fn whole(value: i64) -> u32 {
    value.clamp(0, i64::from(u32::MAX)) as u32
}
