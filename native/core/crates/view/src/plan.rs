use puripuly_base::Channel;
use puripuly_messages::{
    Calibration, ChatboxSource, Message, OscConnection, OscConnectionMode, OverlayMode,
    PhotoSelection, SettingsChanges, VoiceHand,
};
use puripuly_settings::{
    CONNECTION_PRIORITY, Connection, DEFAULT_CHATBOX_CUSTOM_FORMAT, DEFAULT_CHATBOX_SOURCE_FORMAT,
    Hand, Intent, Invalid, OscMode, OverlayAnchor, OverlaySize, OverlayTarget, PeerSourceMode,
    PhotoCoordinates, PhotoFallback, PhotoRoute, QwenRegion, RESERVED_LLM_OPTIONS, RealtimeProfile,
    SENSITIVE_LLM_OPTIONS, Settings, SttProvider, TranslationModel, VoiceRoute, default_extra_body,
    language_info, llm_provider, normalize_chatbox_source_format, normalize_local_llm_base_url,
    normalize_prompt_override, parse_photo_extra_body, photo_endpoint, valid_chatbox_source_format,
    workspace_api_host_region,
};
use serde_json::{Map, Value};

use crate::custom_stt;
use crate::evidence::Evidence;
use crate::project::{
    AUTOMATIC, DIRECT_VOICE, GEMMA_CPU, GEMMA_GPU, chatbox_source, photo_selection, withheld,
};

pub(crate) const MAX_TERMS: u32 = 100;
pub(crate) const MAX_FORMAT_LENGTH: u32 = 120;
const RECENT_LANGUAGES: usize = 3;
const PROVIDER_FIELDS: [&str; 18] = [
    "recognition.self",
    "recognition.peer",
    "stt.cloud_free_tier_providers",
    "stt.speaker_diarization",
    "stt.gpu_device_id",
    "stt.custom.endpoint",
    "stt.custom.model",
    "stt.custom.extra_json",
    "stt.custom.realtime_profile",
    "translation.selection",
    "translation.connection",
    "translation.gpu_device_id",
    "translation.http_extension_id",
    "translation.qwen.region",
    "translation.qwen.api_host",
    "local_llm.base_url",
    "local_llm.model",
    "local_llm.extra_body_json",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Rejection {
    pub field: &'static str,
    pub reason: Message,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub settings: Settings,
    pub loopback_target: Option<String>,
    pub fields: Vec<&'static str>,
    pub changed: bool,
    pub provider_changed: bool,
    pub provider_only: bool,
}

pub fn connected(evidence: &Evidence, model: &TranslationModel, connection: &Connection) -> bool {
    match connection {
        Connection::Managed | Connection::ManagedChina => evidence.accounts.managed,
        Connection::Chatgpt => evidence.accounts.chatgpt,
        _ => llm_provider(model, connection)
            .is_some_and(|provider| evidence.keys.usable(&format!("{provider}_api_key"))),
    }
}

pub fn plan_settings(
    settings: &Settings,
    mut changes: SettingsChanges,
    swap: Option<Channel>,
    evidence: &Evidence,
) -> Result<Plan, Rejection> {
    keep_withheld(settings, &mut changes);
    let fields = changes.names();
    let provider = |field: &&str| PROVIDER_FIELDS.contains(field);
    let provider_changed = fields.iter().any(provider);
    let provider_only = !fields.is_empty() && fields.iter().all(provider);
    let loopback_target = changes.audio_loopback_target.take();
    let mut draft = Draft {
        settings: settings.clone(),
        evidence,
    };
    draft.apply(changes)?;
    if let Some(channel) = swap {
        draft.swap_languages(channel);
    }
    Ok(Plan {
        changed: draft.settings != *settings,
        settings: draft.settings,
        loopback_target,
        fields,
        provider_changed,
        provider_only,
    })
}

fn keep_withheld(settings: &Settings, changes: &mut SettingsChanges) {
    for name in withheld(settings) {
        let change = match name {
            "local_llm.base_url" => &mut changes.local_llm_base_url,
            "local_llm.extra_body_json" => &mut changes.local_llm_extra_body_json,
            "photo.base_url" => &mut changes.photo_base_url,
            "photo.extra_body_json" => &mut changes.photo_extra_body_json,
            "stt.custom.endpoint" => &mut changes.stt_custom_endpoint,
            _ => &mut changes.stt_custom_extra_json,
        };
        if change.as_ref().is_some_and(|value| value.trim().is_empty()) {
            *change = None;
        }
    }
}

fn reject(field: &'static str, reason: Message) -> Rejection {
    Rejection { field, reason }
}

fn refused(field: &'static str, id: &str) -> Rejection {
    reject(field, Message::new(id))
}

fn unlisted(field: &'static str) -> Rejection {
    refused(field, "settings.rejected.choice")
}

fn language(field: &'static str, code: String) -> Result<String, Rejection> {
    if language_info(&code).is_some() {
        Ok(code)
    } else {
        Err(refused(field, "settings.rejected.language"))
    }
}

fn recent_languages<'a>(codes: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut recent: Vec<String> = Vec::with_capacity(RECENT_LANGUAGES);
    for code in codes {
        let code = code.trim();
        if !code.is_empty() && !recent.iter().any(|known| known == code) {
            recent.push(code.to_owned());
            if recent.len() == RECENT_LANGUAGES {
                break;
            }
        }
    }
    recent
}

struct Draft<'a> {
    settings: Settings,
    evidence: &'a Evidence,
}

impl Draft<'_> {
    fn edit(
        &mut self,
        field: &'static str,
        change: impl FnOnce(&mut Intent),
    ) -> Result<(), Rejection> {
        change(&mut self.settings.intent);
        self.settle(field)
    }

    fn settle(&mut self, field: &'static str) -> Result<(), Rejection> {
        self.settings.settle();
        self.settings.check().map_err(|Invalid(_)| unlisted(field))
    }

    fn apply(&mut self, changes: SettingsChanges) -> Result<(), Rejection> {
        if let Some(value) = changes.locale {
            self.edit("locale", |intent| intent.ui.locale = value)?;
        }
        if let Some(value) = changes.recognition_self {
            self.recognition("recognition.self", Channel::Own, &value)?;
        }
        if let Some(value) = changes.recognition_peer {
            self.recognition("recognition.peer", Channel::Peer, &value)?;
        }
        if let Some(value) = changes.translation_selection {
            self.translation_selection(&value)?;
        }
        if let Some(value) = changes.translation_connection {
            self.translation_connection(&value)?;
        }
        if let Some(value) = changes.stt_cloud_free_tier_providers {
            const FIELD: &str = "stt.cloud_free_tier_providers";
            let chosen = value
                .iter()
                .map(|name| {
                    SttProvider::ALL
                        .iter()
                        .find(|provider| provider.as_str() == name)
                        .cloned()
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| unlisted(FIELD))?;
            self.edit(FIELD, |intent| {
                intent.stt.cloud_free_tier_providers = chosen
            })?;
        }
        if let Some(value) = changes.stt_speaker_diarization {
            self.edit("stt.speaker_diarization", |intent| {
                intent.stt.soniox.enable_speaker_diarization = value;
                intent.stt.elevenlabs_scribe.enable_speaker_diarization = value;
            })?;
        }
        if let Some(value) = changes.stt_gpu_device_id {
            self.edit("stt.gpu_device_id", |intent| {
                intent.stt.gpu_device_id = value
            })?;
        }
        if let Some(value) = changes.stt_custom_endpoint {
            self.edit("stt.custom.endpoint", |intent| {
                intent.stt.custom.endpoint = value.trim().to_owned();
            })?;
        }
        if let Some(value) = changes.stt_custom_model {
            self.edit("stt.custom.model", |intent| {
                intent.stt.custom.model = value.trim().to_owned();
            })?;
        }
        if let Some(value) = changes.stt_custom_extra_json {
            let extra = custom_recognition_options(&value)?;
            self.edit("stt.custom.extra_json", |intent| {
                intent.stt.custom.extra = extra
            })?;
        }
        if let Some(value) = changes.stt_custom_realtime_profile {
            const FIELD: &str = "stt.custom.realtime_profile";
            let profile = RealtimeProfile::parse(&value).ok_or_else(|| unlisted(FIELD))?;
            self.edit(FIELD, |intent| intent.stt.custom.realtime_profile = profile)?;
        }
        if let Some(value) = changes.vocabulary_terms {
            self.vocabulary(value)?;
        }
        if let Some(value) = changes.peer_expected_languages {
            self.expected_languages(value)?;
        }
        if let Some(value) = changes.translation_gpu_device_id {
            self.edit("translation.gpu_device_id", |intent| {
                intent.translation.gpu_device_id = value;
            })?;
        }
        if let Some(value) = changes.translation_http_extension_id {
            self.edit("translation.http_extension_id", |intent| {
                intent.translation.http_extension_id = Some(value);
            })?;
        }
        if let Some(value) = changes.translation_qwen_region {
            const FIELD: &str = "translation.qwen.region";
            let region = QwenRegion::parse(&value).ok_or_else(|| unlisted(FIELD))?;
            self.edit(FIELD, |intent| intent.translation.qwen.region = region)?;
        }
        if let Some(value) = changes.translation_qwen_api_host {
            self.qwen_api_host(&value)?;
        }
        if let Some(value) = changes.prompt_text {
            self.edit("prompt.text", |intent| {
                intent.prompts.system_prompt_override =
                    normalize_prompt_override(&value).map(str::to_owned);
            })?;
        }
        if let Some(value) = changes.local_llm_base_url {
            const FIELD: &str = "local_llm.base_url";
            let url = normalize_local_llm_base_url(&value)
                .map_err(|_| refused(FIELD, "settings.local_llm.base_url.invalid"))?;
            self.edit(FIELD, |intent| intent.local_llm.base_url = url)?;
        }
        if let Some(value) = changes.local_llm_model {
            const FIELD: &str = "local_llm.model";
            let model = value.trim();
            if model.is_empty() {
                return Err(refused(FIELD, "settings.local_llm.model.required"));
            }
            self.edit(FIELD, |intent| intent.local_llm.model = model.to_owned())?;
        }
        if let Some(value) = changes.local_llm_extra_body_json {
            let body = local_translation_options(&value)?;
            self.edit("local_llm.extra_body_json", |intent| {
                intent.local_llm.extra_body = body
            })?;
        }
        if let Some(value) = changes.photo_enabled {
            self.edit("photo.enabled", |intent| intent.photo.enabled = value)?;
        }
        if let Some(value) = changes.photo_selection
            && photo_selection(self.settings.intent.photo.route) != value
        {
            self.edit("photo.selection", |intent| {
                intent.photo.route = photo_routes(value)[0]
            })?;
        }
        if let Some(value) = changes.photo_route {
            const FIELD: &str = "photo.route";
            let route = PhotoRoute::parse(&value).ok_or_else(|| unlisted(FIELD))?;
            self.edit(FIELD, |intent| intent.photo.route = route)?;
        }
        if let Some(value) = changes.photo_gemini_fallback {
            const FIELD: &str = "photo.gemini_fallback";
            let fallback = PhotoFallback::parse(&value).ok_or_else(|| unlisted(FIELD))?;
            self.edit(FIELD, |intent| intent.photo.gemini_fallback = fallback)?;
        }
        if let Some(value) = changes.photo_base_url {
            const FIELD: &str = "photo.base_url";
            let url = value.trim();
            if !url.is_empty() && photo_endpoint(url).is_err() {
                return Err(refused(FIELD, "settings.local_llm.base_url.invalid"));
            }
            self.edit(FIELD, |intent| intent.photo.base_url = url.to_owned())?;
        }
        if let Some(value) = changes.photo_model {
            self.edit("photo.model", |intent| {
                intent.photo.model = value.trim().to_owned()
            })?;
        }
        if let Some(value) = changes.photo_extra_body_json {
            const FIELD: &str = "photo.extra_body_json";
            let body = parse_photo_extra_body(&value)
                .map_err(|_| refused(FIELD, "settings.photo.invalid_body"))?;
            self.edit(FIELD, |intent| intent.photo.extra_body = body)?;
        }
        if let Some(value) = changes.photo_coordinates {
            const FIELD: &str = "photo.coordinates";
            let coordinates = PhotoCoordinates::from(value.as_str());
            if matches!(coordinates, PhotoCoordinates::Other(_)) {
                return Err(unlisted(FIELD));
            }
            self.edit(FIELD, |intent| intent.photo.coordinates = coordinates)?;
        }
        if let Some(value) = changes.photo_delete_translated {
            self.edit("photo.delete_translated", |intent| {
                intent.photo.delete_translated = value
            })?;
        }
        if let Some(value) = changes.chatbox_custom_format {
            self.chatbox_format(value)?;
        }
        if let Some(value) = changes.chatbox_source {
            self.edit("chatbox.source", |intent| {
                let osc = &mut intent.osc;
                if value == ChatboxSource::Custom {
                    osc.chatbox_source_format = normalize_chatbox_source_format(
                        &osc.chatbox_custom_format,
                        DEFAULT_CHATBOX_CUSTOM_FORMAT,
                    )
                    .to_owned();
                } else if value == ChatboxSource::On {
                    osc.chatbox_source_format = DEFAULT_CHATBOX_SOURCE_FORMAT.to_owned();
                }
                osc.chatbox_include_source = value != ChatboxSource::Off;
            })?;
        }
        if let Some(value) = changes.chatbox_activation_notice_enabled {
            self.edit("chatbox.activation_notice.enabled", |intent| {
                intent.osc.activation_notice_enabled = value;
            })?;
        }
        if let Some(value) = changes.vrc_mic_intercept_enabled {
            self.edit("vrc_mic_intercept.enabled", |intent| {
                intent.osc.vrc_mic_intercept = value
            })?;
        }
        if let Some(value) = changes.clipboard_enabled {
            self.edit("clipboard.enabled", |intent| {
                intent.clipboard.auto_translate_enabled = value;
            })?;
        }
        if let Some(value) = changes.telemetry_enabled {
            self.settings.set_telemetry(value);
        }
        if let Some(value) = changes.osc_connection {
            self.edit("osc.connection", |intent| connect_osc(intent, &value))?;
        }
        if let Some(value) = changes.readings_japanese_furigana {
            self.edit("readings.japanese_furigana", |intent| {
                intent.readings.japanese_furigana = value;
            })?;
        }
        if let Some(value) = changes.readings_korean_romanization {
            self.edit("readings.korean_romanization", |intent| {
                intent.readings.korean_romanization = value;
            })?;
        }
        if let Some(value) = changes.readings_mandarin_pinyin {
            self.edit("readings.mandarin_pinyin", |intent| {
                intent.readings.mandarin_pinyin = value;
            })?;
        }
        if let Some(value) = changes.overlay_mode {
            self.edit("overlay.mode", |intent| {
                intent.overlay.target = match value {
                    OverlayMode::Desktop => OverlayTarget::Desktop,
                    OverlayMode::Steamvr | OverlayMode::SteamvrCompatibility => {
                        OverlayTarget::SteamVr
                    }
                };
                intent.overlay.vr_compatibility_mode = value == OverlayMode::SteamvrCompatibility;
            })?;
        }
        if let Some(value) = changes.overlay_translation_enabled {
            self.edit("overlay.translation.enabled", |intent| {
                intent.overlay.show_translation = value;
            })?;
        }
        if let Some(value) = changes.overlay_peer_original_enabled {
            self.edit("overlay.peer_original.enabled", |intent| {
                intent.overlay.show_peer_original = value;
            })?;
        }
        if let Some(value) = changes.overlay_background_alpha {
            self.edit("overlay.background_alpha", |intent| {
                intent.overlay.desktop_flet.visual.background_alpha = value;
            })?;
        }
        if let Some(value) = changes.overlay_swap_caption_languages {
            self.edit("overlay.swap_caption_languages", |intent| {
                intent.overlay.desktop_flet.swap_caption_languages = value;
            })?;
        }
        if let Some(value) = changes.overlay_desktop_size {
            self.edit("overlay.desktop_size", |intent| {
                intent.overlay.desktop_flet.size_preset = OverlaySize::from(value.as_str());
            })?;
        }
        if let Some(value) = changes.overlay_calibration {
            self.calibration(&value)?;
        }
        if let Some(value) = changes.self_vad_speech_threshold {
            const FIELD: &str = "self_vad.speech_threshold";
            let threshold = speech_threshold(FIELD, value)?;
            self.edit(FIELD, |intent| intent.stt.vad_speech_threshold = threshold)?;
        }
        if let Some(value) = changes.peer_vad_speech_threshold {
            const FIELD: &str = "peer_vad.speech_threshold";
            let threshold = speech_threshold(FIELD, value)?;
            self.edit(FIELD, |intent| {
                intent.desktop_audio.vad_speech_threshold = threshold
            })?;
        }
        if let Some(value) = changes.peer_vad_hangover_ms {
            self.edit("peer_vad.hangover_ms", |intent| {
                intent.desktop_audio.vad_hangover_ms = i64::from(value);
            })?;
        }
        if let Some(value) = changes.peer_vad_pre_roll_ms {
            self.edit("peer_vad.pre_roll_ms", |intent| {
                intent.desktop_audio.vad_pre_roll_ms = i64::from(value);
            })?;
        }
        if let Some(value) = changes.audio_input_host_api {
            self.edit("audio.input_host_api", |intent| {
                intent.audio.input_host_api = value
            })?;
        }
        if let Some(value) = changes.audio_input_device {
            self.edit("audio.input_device", |intent| {
                intent.audio.input_device = value
            })?;
        }
        self.voice_input(VoiceChanges {
            enabled: changes.voice_input_enabled,
            hand: changes.voice_input_hand,
            sound_volume: changes.voice_input_sound_volume,
            sound_muted: changes.voice_input_sound_muted,
            haptics: changes.voice_input_haptics,
            guide_seen: changes.voice_input_guide_seen,
        })?;
        self.languages(LanguageChanges {
            source: changes.languages_source,
            secondary_source: changes.languages_secondary_source,
            target: changes.languages_target,
            secondary_target: changes.languages_secondary_target,
            peer_source: changes.languages_peer_source,
            peer_target: changes.languages_peer_target,
        })
    }

    fn voice_route(&mut self, field: &'static str, route: VoiceRoute) -> Result<(), Rejection> {
        let translation = &mut self.settings.intent.translation;
        let own = translation.self_voice_route != route;
        if own {
            translation.set_self_voice_route(route);
        }
        translation.peer_voice_route = route;
        if own {
            self.settings.materialize_translation();
        }
        self.settle(field)
    }

    fn recognition(
        &mut self,
        field: &'static str,
        channel: Channel,
        value: &str,
    ) -> Result<(), Rejection> {
        if value == DIRECT_VOICE {
            return self.voice_route(field, VoiceRoute::GeminiLiveTranslate);
        }
        let provider = SttProvider::from(value);
        if matches!(provider, SttProvider::Other(_)) {
            return Err(unlisted(field));
        }
        self.voice_route(field, VoiceRoute::AsrLlm)?;
        self.edit(field, |intent| match channel {
            Channel::Own => intent.stt.provider = provider,
            Channel::Peer => intent.peer_stt.provider = provider,
        })
    }

    fn translation_selection(&mut self, value: &str) -> Result<(), Rejection> {
        const FIELD: &str = "translation.selection";
        if value == DIRECT_VOICE {
            return self.voice_route(FIELD, VoiceRoute::GeminiLiveTranslate);
        }
        let (model, connection) = match value {
            GEMMA_CPU => (TranslationModel::ManagedGemma, Some(Connection::Cpu)),
            GEMMA_GPU => (TranslationModel::ManagedGemma, Some(Connection::Gpu)),
            _ => (TranslationModel::from(value), None),
        };
        let supported = model.connections();
        let default = model.default_connection().ok_or_else(|| unlisted(FIELD))?;
        self.voice_route(FIELD, VoiceRoute::AsrLlm)?;
        if let Some(connection) = connection {
            return self.translate_with(FIELD, model, connection);
        }
        let translation = &self.settings.intent.translation;
        if translation.model == model {
            return Ok(());
        }
        let wanted = translation
            .connection_history
            .get(&model)
            .filter(|saved| supported.contains(saved))
            .cloned()
            .unwrap_or(default);
        let working = std::iter::once(&wanted)
            .chain(CONNECTION_PRIORITY)
            .chain(supported)
            .find(|candidate| {
                supported.contains(candidate) && connected(self.evidence, &model, candidate)
            })
            .cloned();
        self.translate_with(FIELD, model, working.unwrap_or(wanted))
    }

    fn translation_connection(&mut self, value: &str) -> Result<(), Rejection> {
        const FIELD: &str = "translation.connection";
        let model = self.settings.intent.translation.model.clone();
        let connection = Connection::from(value);
        if !model.connections().contains(&connection) {
            return Err(unlisted(FIELD));
        }
        self.translate_with(FIELD, model, connection)
    }

    fn translate_with(
        &mut self,
        field: &'static str,
        model: TranslationModel,
        connection: Connection,
    ) -> Result<(), Rejection> {
        let translation = &mut self.settings.intent.translation;
        if translation.model == model && translation.connection == connection {
            return Ok(());
        }
        translation.previous_llm_model = match (&model, &translation.model) {
            (TranslationModel::CustomHttp, TranslationModel::CustomHttp) => {
                translation.previous_llm_model.take()
            }
            (TranslationModel::CustomHttp, current) => Some(current.clone()),
            _ => None,
        };
        translation
            .connection_history
            .insert(model.clone(), connection.clone());
        translation.model = model;
        translation.connection = connection;
        translation.materialize();
        self.settle(field)
    }

    fn qwen_api_host(&mut self, value: &str) -> Result<(), Rejection> {
        const FIELD: &str = "translation.qwen.api_host";
        let value = value.trim();
        let (region, host) = if value.is_empty() {
            (self.settings.intent.translation.qwen.region, String::new())
        } else {
            workspace_api_host_region(value)
                .ok_or_else(|| refused(FIELD, "settings.qwen_api_host.invalid"))?
        };
        self.settings.intent.translation.qwen.region = region;
        self.settings
            .set_qwen_api_host(region, &host)
            .map_err(|_| unlisted(FIELD))?;
        self.settle(FIELD)
    }

    fn vocabulary(&mut self, terms: Vec<String>) -> Result<(), Rejection> {
        const FIELD: &str = "vocabulary.terms";
        let mut kept: Vec<String> = Vec::with_capacity(terms.len());
        for term in &terms {
            let term = term.trim();
            if !term.is_empty() && !kept.iter().any(|known| known == term) {
                kept.push(term.to_owned());
            }
        }
        if kept.len() > MAX_TERMS as usize {
            let reason = Message::new("settings.rejected.vocabulary_limit")
                .with("max_terms", i64::from(MAX_TERMS));
            return Err(reject(FIELD, reason));
        }
        self.edit(FIELD, |intent| {
            let stt = &mut intent.stt;
            stt.custom_terms
                .insert(intent.languages.source_language.clone(), kept);
            stt.custom_vocabulary_enabled =
                stt.custom_terms.values().any(|terms| !terms.is_empty());
        })
    }

    fn expected_languages(&mut self, codes: Vec<String>) -> Result<(), Rejection> {
        const FIELD: &str = "peer_expected_languages";
        let mut chosen: Vec<String> = Vec::with_capacity(codes.len());
        for code in codes {
            let code = language(FIELD, code)?;
            if !chosen.contains(&code) {
                chosen.push(code);
            }
        }
        self.edit(FIELD, |intent| {
            let languages = &mut intent.languages;
            let added = chosen
                .iter()
                .filter(|code| !languages.peer_expected_languages.contains(code));
            let recent = recent_languages(
                added
                    .chain(&languages.recent_source_languages)
                    .chain(&languages.recent_target_languages),
            );
            if !recent.is_empty() {
                languages.recent_source_languages.clone_from(&recent);
                languages.recent_target_languages = recent;
            }
            languages.peer_expected_languages = chosen;
        })
    }

    fn chatbox_format(&mut self, value: String) -> Result<(), Rejection> {
        const FIELD: &str = "chatbox.custom_format";
        if value.chars().count() > MAX_FORMAT_LENGTH as usize {
            return Err(refused(FIELD, "settings.chatbox_source.format_too_long"));
        }
        if !valid_chatbox_source_format(&value) {
            return Err(refused(FIELD, "settings.chatbox_source.format_invalid"));
        }
        self.edit(FIELD, |intent| {
            if chatbox_source(&intent.osc) == ChatboxSource::Custom {
                intent.osc.chatbox_source_format.clone_from(&value);
            }
            intent.osc.chatbox_custom_format = value;
        })
    }

    fn calibration(&mut self, value: &Calibration) -> Result<(), Rejection> {
        const FIELD: &str = "overlay.calibration";
        let anchor = OverlayAnchor::parse(&value.anchor).ok_or_else(|| unlisted(FIELD))?;
        self.edit(FIELD, |intent| {
            let calibration = &mut intent.overlay.calibration;
            calibration.anchor = anchor;
            calibration.distance = value.distance;
            calibration.offset_x = value.offset_x;
            calibration.offset_y = value.offset_y;
            calibration.text_scale = value.text_scale;
        })
    }

    fn voice_input(&mut self, changes: VoiceChanges) -> Result<(), Rejection> {
        const FIELD: &str = "voice_input.enabled";
        if changes == VoiceChanges::default() {
            return Ok(());
        }
        let voice = &mut self.settings.intent.voice_input;
        let enabled = changes.enabled.unwrap_or(voice.enabled);
        let guide_seen = changes.guide_seen.unwrap_or(voice.guide_seen);
        if enabled && !guide_seen {
            return Err(refused(FIELD, "settings.rejected.voice_guide"));
        }
        voice.enabled = enabled;
        voice.guide_seen = guide_seen;
        if let Some(hand) = changes.hand {
            voice.hand = match hand {
                VoiceHand::Left => Hand::Left,
                VoiceHand::Right => Hand::Right,
            };
        }
        if let Some(muted) = changes.sound_muted {
            voice.sound_muted = muted;
        }
        if let Some(haptics) = changes.haptics {
            voice.haptics = haptics;
        }
        if let Some(volume) = changes.sound_volume {
            voice.sound_volume = i64::from(volume);
        }
        self.settle("voice_input.sound_volume")
    }

    fn languages(&mut self, changes: LanguageChanges) -> Result<(), Rejection> {
        if changes == LanguageChanges::default() {
            return Ok(());
        }
        let offered = self.settings.self_secondary_source_languages();
        let languages = &mut self.settings.intent.languages;
        let mut chosen = Vec::with_capacity(6);
        if let Some(code) = changes.source {
            let code = language("languages.source", code)?;
            if languages.secondary_source_language == code {
                languages.secondary_source_language.clear();
            }
            languages.source_language.clone_from(&code);
            chosen.push(code);
        }
        if let Some(code) = changes.target {
            let code = language("languages.target", code)?;
            if languages.secondary_target_language == code {
                languages.secondary_target_language.clear();
            }
            languages.target_language.clone_from(&code);
            chosen.push(code);
        }
        if let Some(mut code) = changes.secondary_source {
            const FIELD: &str = "languages.secondary_source";
            if !code.is_empty() {
                code = language(FIELD, code)?;
                let source = languages.source_language.as_str();
                if code == source || !offered.contains(&source) || !offered.contains(&code.as_str())
                {
                    return Err(refused(FIELD, "settings.rejected.secondary_source"));
                }
                chosen.push(code.clone());
            }
            languages.secondary_source_language = code;
        }
        if let Some(mut code) = changes.secondary_target {
            if !code.is_empty() {
                code = language("languages.secondary_target", code)?;
                chosen.push(code.clone());
            }
            if code == languages.target_language {
                code.clear();
            }
            languages.secondary_target_language = code;
        }
        if let Some(code) = changes.peer_source {
            if code == AUTOMATIC {
                languages.peer_source_mode = PeerSourceMode::Auto;
            } else {
                let code = language("languages.peer_source", code)?;
                languages.peer_source_mode = PeerSourceMode::Manual;
                languages.peer_source_language = if code == languages.source_language {
                    String::new()
                } else {
                    code.clone()
                };
                chosen.push(code);
            }
        }
        if let Some(code) = changes.peer_target {
            let code = language("languages.peer_target", code)?;
            languages.peer_target_language = if code == languages.target_language {
                String::new()
            } else {
                code.clone()
            };
            chosen.push(code);
        }
        self.remember_languages(&chosen);
        self.settle("languages.target")
    }

    fn remember_languages(&mut self, chosen: &[String]) {
        let languages = &mut self.settings.intent.languages;
        let recent = recent_languages(
            chosen
                .iter()
                .chain(&languages.recent_source_languages)
                .chain(&languages.recent_target_languages),
        );
        languages.recent_source_languages.clone_from(&recent);
        languages.recent_target_languages = recent;
    }

    fn swap_languages(&mut self, channel: Channel) {
        let languages = &mut self.settings.intent.languages;
        match channel {
            Channel::Own => {
                std::mem::swap(
                    &mut languages.source_language,
                    &mut languages.target_language,
                );
                if languages.secondary_source_language == languages.source_language {
                    languages.secondary_source_language.clear();
                }
                if languages.secondary_target_language == languages.target_language {
                    languages.secondary_target_language.clear();
                }
            }
            Channel::Peer => {
                let source = languages.effective_peer_target().to_owned();
                languages.peer_target_language = languages.effective_peer_source().to_owned();
                languages.peer_source_language = source;
            }
        }
        self.remember_languages(&[]);
        self.settings.settle();
    }
}

#[derive(Default, PartialEq)]
struct VoiceChanges {
    enabled: Option<bool>,
    hand: Option<VoiceHand>,
    sound_volume: Option<u32>,
    sound_muted: Option<bool>,
    haptics: Option<bool>,
    guide_seen: Option<bool>,
}

#[derive(Default, PartialEq)]
struct LanguageChanges {
    source: Option<String>,
    secondary_source: Option<String>,
    target: Option<String>,
    secondary_target: Option<String>,
    peer_source: Option<String>,
    peer_target: Option<String>,
}

pub(crate) fn photo_routes(selection: PhotoSelection) -> &'static [PhotoRoute] {
    match selection {
        PhotoSelection::Luna => &[PhotoRoute::Managed, PhotoRoute::Chatgpt, PhotoRoute::Openai],
        PhotoSelection::Gemini => &[PhotoRoute::Gemini],
        PhotoSelection::Custom => &[PhotoRoute::Custom],
    }
}

fn connect_osc(intent: &mut Intent, value: &OscConnection) {
    let osc = &mut intent.osc;
    osc.connection_mode = match value.mode {
        OscConnectionMode::Automatic => OscMode::Automatic,
        OscConnectionMode::Manual => OscMode::Manual,
        OscConnectionMode::Off => OscMode::Off,
    };
    osc.port = value.send_port;
    osc.send_port = value.send_port;
    osc.receive_port = value.receive_port;
}

fn speech_threshold(field: &'static str, value: f64) -> Result<f64, Rejection> {
    if (0.1..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(unlisted(field))
    }
}

fn json_object(
    field: &'static str,
    text: &str,
    prefix: &str,
) -> Result<Map<String, Value>, Rejection> {
    match serde_json::from_str(text) {
        Ok(Value::Object(values)) => Ok(values),
        Ok(_) => Err(refused(field, &format!("{prefix}.must_be_object"))),
        Err(_) => Err(refused(field, &format!("{prefix}.invalid_json"))),
    }
}

fn local_translation_options(text: &str) -> Result<Map<String, Value>, Rejection> {
    const FIELD: &str = "local_llm.extra_body_json";
    const PREFIX: &str = "settings.local_llm.extra_body";
    if text.trim().is_empty() {
        return Ok(default_extra_body());
    }
    let options = json_object(FIELD, text, PREFIX)?;
    for (kind, names) in [
        ("reserved_key", &RESERVED_LLM_OPTIONS[..]),
        ("sensitive_key", &SENSITIVE_LLM_OPTIONS[..]),
    ] {
        let found = names
            .iter()
            .find(|name| options.keys().any(|key| key.to_lowercase() == **name));
        if let Some(name) = found {
            let reason = Message::new(format!("{PREFIX}.{kind}")).with("key", *name);
            return Err(reject(FIELD, reason));
        }
    }
    Ok(options)
}

fn custom_recognition_options(text: &str) -> Result<Map<String, Value>, Rejection> {
    const FIELD: &str = "stt.custom.extra_json";
    const PREFIX: &str = "settings.custom_stt.extra";
    if text.trim().is_empty() {
        return Ok(Map::new());
    }
    custom_stt::normalize_options(json_object(FIELD, text, PREFIX)?).map_err(|problem| {
        reject(
            FIELD,
            Message::new(format!("{PREFIX}.rejected_key")).with("key", problem),
        )
    })
}
