use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value, json};

use crate::capture::CaptureTarget;
use crate::ids::*;
use crate::presets::Presets;

pub const SETTINGS_VERSION: i64 = 62;
pub const DEFAULT_BROKER_BASE_URL: &str = "https://puripuly-broker.salee.sarl";
pub const OPENROUTER_DEEPSEEK_V4_FLASH_41: &str = "deepseek/deepseek-v4.1-flash-1214";
pub const OPENROUTER_GEMMA_4_26B: &str = "google/gemma-4-26b-a4b-it";
pub const OPENROUTER_GEMMA_4_31B: &str = "google/gemma-4-31b-it";
pub const OPENROUTER_GPT_6_LUNA: &str = "openai/gpt-6-luna";
pub const OPENROUTER_QWEN_35_FLASH: &str = "qwen/qwen3.5-flash-02-23";
pub const OPENAI_GPT_6_LUNA: &str = "gpt-6-luna";
pub const GEMINI_TRANSCRIBE_MODEL: &str = "gemini-transcribe-live-1";
pub const ELEVENLABS_SCRIBE_MODEL: &str = "scribe_v3_live";
pub const DEFAULT_VAD_HANGOVER_MS: i64 = 400;
pub const VAD_ONSET_MIN: f64 = 0.1;
pub const WASAPI_COMPATIBILITY: &str = "Windows WASAPI (Compatibility Mode)";
pub const OSC_SEND_PORT: u16 = 9000;
pub const OSC_RECEIVE_PORT: u16 = 9001;
pub const DEFAULT_CHATBOX_SOURCE_FORMAT: &str = "{original} ({translation})";
pub const DEFAULT_CHATBOX_CUSTOM_FORMAT: &str =
    r"{previous_original:10} ({previous_translation})\n\n{original}\n{translation}";

macro_rules! section {
    ($name:ident { $($field:ident : $kind:ty = $default:expr),+ $(,)? }) => {
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(default)]
        pub struct $name {
            $(pub $field: $kind,)+
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $($field: $default,)+ }
            }
        }
    };
}

pub(crate) use section;

section!(QwenEndpoint {
    endpoint_mode: EndpointMode = EndpointMode::LegacyShared,
    api_host: String = String::new(),
    revision: u64 = 0,
});

section!(QwenTranslation {
    region: QwenRegion = QwenRegion::Beijing,
    llm_model: String = "qwen3.8-flash".into(),
    beijing: QwenEndpoint = QwenEndpoint::default(),
    singapore: QwenEndpoint = QwenEndpoint::default(),
});

section!(DeepseekTranslation {
    llm_model: String = "deepseek-flash".into(),
});

section!(Translation {
    model: TranslationModel = TranslationModel::Gemma4,
    connection: Connection = Connection::Managed,
    http_extension_id: Option<String> = None,
    previous_llm_model: Option<TranslationModel> = None,
    connection_history: IndexMap<TranslationModel, Connection> =
        IndexMap::from([(TranslationModel::Gemma4, Connection::Managed)]),
    concurrency_limit: i64 = 10,
    openrouter_broker_base_url: String = DEFAULT_BROKER_BASE_URL.into(),
    openrouter_routing_mode: String = "latency".into(),
    openrouter_model: String = OPENROUTER_GEMMA_4_26B.into(),
    openrouter_selected_source: CredentialSource = CredentialSource::Managed,
    openrouter_selection_alias: Option<String> = Some("gemma4_26b_31b_managed".into()),
    openrouter_provider_routing: String = "gemma4_26b_31b_latency".into(),
    deepseek: DeepseekTranslation = DeepseekTranslation::default(),
    qwen: QwenTranslation = QwenTranslation::default(),
    gpu_device_id: String = "auto".into(),
    self_voice_route: VoiceRoute = VoiceRoute::AsrLlm,
    peer_voice_route: VoiceRoute = VoiceRoute::AsrLlm,
});

pub fn default_extra_body() -> Map<String, Value> {
    Map::from_iter([
        ("reasoning_effort".to_owned(), json!("none")),
        ("temperature".to_owned(), json!(0.6)),
    ])
}

section!(LocalLlm {
    backend: String = "ollama".into(),
    base_url: String = "http://127.0.0.1:11434/v1".into(),
    model: String = "llama3.1:8b".into(),
    extra_body: Map<String, Value> = default_extra_body(),
});

section!(DeepgramStt {
    model: String = "nova-3".into(),
});

section!(GeminiTranscribeStt {
    model: String = GEMINI_TRANSCRIBE_MODEL.into(),
});

section!(ElevenlabsScribeStt {
    model: String = ELEVENLABS_SCRIBE_MODEL.into(),
    enable_speaker_diarization: bool = false,
});

section!(SonioxStt {
    model: String = "stt-rt-v6".into(),
    endpoint: String = "wss://stt-rt.soniox.com/transcribe-websocket".into(),
    keepalive_interval_s: f64 = 10.0,
    trailing_silence_ms: i64 = 100,
    enable_speaker_diarization: bool = false,
});

section!(CustomStt {
    mode: CustomSttMode = CustomSttMode::Offline,
    compatibility: CustomSttCompatibility = CustomSttCompatibility::OpenaiTranscription,
    endpoint: String = String::new(),
    model: String = String::new(),
    extra: Map<String, Value> = Map::new(),
    realtime_profile: RealtimeProfile = RealtimeProfile::Legacy,
});

section!(Stt {
    provider: SttProvider = SttProvider::LocalCpuAuto,
    drain_timeout_s: f64 = 2.0,
    vad_speech_threshold: f64 = 0.3,
    low_latency_mode: bool = true,
    low_latency_vad_hangover_ms: i64 = DEFAULT_VAD_HANGOVER_MS,
    low_latency_merge_gap_ms: i64 = 600,
    low_latency_spec_retry_max: i64 = 10,
    custom_vocabulary_enabled: bool = true,
    custom_terms: IndexMap<String, Vec<String>> = IndexMap::new(),
    gpu_device_id: String = "auto".into(),
    cloud_free_tier_providers: Vec<SttProvider> = vec![SttProvider::GeminiTranscribe],
    deepgram: DeepgramStt = DeepgramStt::default(),
    gemini_transcribe: GeminiTranscribeStt = GeminiTranscribeStt::default(),
    elevenlabs_scribe: ElevenlabsScribeStt = ElevenlabsScribeStt::default(),
    soniox: SonioxStt = SonioxStt::default(),
    custom: CustomStt = CustomStt::default(),
});

section!(PeerStt {
    provider: SttProvider = SttProvider::LocalCpuAuto,
});

fn peer_source_mode<'de, D: Deserializer<'de>>(source: D) -> Result<PeerSourceMode, D::Error> {
    let text = String::deserialize(source)?;
    Ok(PeerSourceMode::parse(text.trim()).unwrap_or(PeerSourceMode::Manual))
}

fn recent_languages() -> Vec<String> {
    vec!["en".into(), "zh-CN".into(), "ja".into()]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Languages {
    pub source_language: String,
    pub target_language: String,
    pub secondary_target_language: String,
    pub secondary_source_language: String,
    pub peer_source_language: String,
    pub peer_target_language: String,
    #[serde(deserialize_with = "peer_source_mode")]
    pub peer_source_mode: PeerSourceMode,
    pub peer_expected_languages: Vec<String>,
    pub recent_source_languages: Vec<String>,
    pub recent_target_languages: Vec<String>,
}

impl Default for Languages {
    fn default() -> Self {
        Self {
            source_language: "ko".into(),
            target_language: "en".into(),
            secondary_target_language: String::new(),
            secondary_source_language: String::new(),
            peer_source_language: "en".into(),
            peer_target_language: "ko".into(),
            peer_source_mode: PeerSourceMode::Manual,
            peer_expected_languages: Vec::new(),
            recent_source_languages: recent_languages(),
            recent_target_languages: recent_languages(),
        }
    }
}

impl Languages {
    pub fn effective_peer_source(&self) -> &str {
        if self.peer_source_language.is_empty() {
            &self.source_language
        } else {
            &self.peer_source_language
        }
    }

    pub fn effective_peer_target(&self) -> &str {
        if self.peer_target_language.is_empty() {
            &self.target_language
        } else {
            &self.peer_target_language
        }
    }
}

section!(Audio {
    ring_buffer_ms: i64 = 500,
    input_host_api: String = WASAPI_COMPATIBILITY.into(),
    input_device: String = String::new(),
});

section!(DesktopAudio {
    output_device: String = String::new(),
    capture_target: CaptureTarget = CaptureTarget::DefaultOutput,
    vad_speech_threshold: f64 = 0.4,
    vad_hangover_ms: i64 = 500,
    vad_pre_roll_ms: i64 = 500,
});

section!(Calibration {
    anchor: OverlayAnchor = OverlayAnchor::HeadLocked,
    offset_x: f64 = 0.0,
    offset_y: f64 = -0.45,
    distance: f64 = 1.1,
    text_scale: f64 = 1.0,
    background_alpha: f64 = 0.24,
});

section!(DesktopOverlayPosition {
    x: Option<Number> = None,
    y: Option<Number> = None,
});

section!(DesktopOverlayVisual {
    background_alpha: f64 = 0.6,
});

section!(DesktopOverlay {
    size_preset: OverlaySize = OverlaySize::Medium,
    position: DesktopOverlayPosition = DesktopOverlayPosition::default(),
    swap_caption_languages: bool = false,
    visual: DesktopOverlayVisual = DesktopOverlayVisual::default(),
});

section!(Overlay {
    target: OverlayTarget = OverlayTarget::SteamVr,
    show_translation: bool = true,
    show_peer_original: bool = true,
    vr_compatibility_mode: bool = false,
    calibration: Calibration = Calibration::default(),
    desktop_flet: DesktopOverlay = DesktopOverlay::default(),
});

section!(Readings {
    japanese_furigana: bool = false,
    korean_romanization: bool = false,
    mandarin_pinyin: bool = false,
});

fn port<'de, D: Deserializer<'de>>(source: D) -> Result<u16, D::Error> {
    Ok(u16::try_from(i64::deserialize(source)?).unwrap_or(0))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Osc {
    pub connection_mode: OscMode,
    pub host: String,
    #[serde(deserialize_with = "port")]
    pub port: u16,
    #[serde(deserialize_with = "port")]
    pub send_port: u16,
    #[serde(deserialize_with = "port")]
    pub receive_port: u16,
    pub chatbox_address: String,
    pub chatbox_send: bool,
    pub chatbox_clear: bool,
    pub chatbox_max_chars: i64,
    pub vrc_mic_intercept: bool,
    pub chatbox_include_source: bool,
    pub chatbox_source_format: String,
    pub chatbox_custom_format: String,
    pub activation_notice_enabled: bool,
}

impl Default for Osc {
    fn default() -> Self {
        Self {
            connection_mode: OscMode::Automatic,
            host: "127.0.0.1".into(),
            port: OSC_SEND_PORT,
            send_port: OSC_SEND_PORT,
            receive_port: OSC_RECEIVE_PORT,
            chatbox_address: "/chatbox/input".into(),
            chatbox_send: true,
            chatbox_clear: false,
            chatbox_max_chars: 144,
            vrc_mic_intercept: false,
            chatbox_include_source: false,
            chatbox_source_format: DEFAULT_CHATBOX_SOURCE_FORMAT.into(),
            chatbox_custom_format: DEFAULT_CHATBOX_CUSTOM_FORMAT.into(),
            activation_notice_enabled: true,
        }
    }
}

section!(SecretsLocation {
    backend: SecretsBackend = SecretsBackend::Keyring,
    encrypted_file_path: String = "secrets.json".into(),
});

section!(Ui {
    locale: String = "en".into(),
});

section!(Clipboard {
    auto_translate_enabled: bool = false,
});

section!(PeerSharing {
    enabled: bool = false,
});

section!(IntegratedContext {
    enabled: bool = true,
});

section!(Telemetry {
    enabled: bool = true,
});

section!(Prompts {
    system_prompt_override: Option<String> = None,
});

section!(Photo {
    enabled: bool = true,
    route: PhotoRoute = PhotoRoute::Managed,
    delete_translated: bool = false,
    base_url: String = "http://127.0.0.1:11434/v1".into(),
    model: String = String::new(),
    extra_body: Map<String, Value> = Map::new(),
    coordinates: PhotoCoordinates = PhotoCoordinates::Auto,
    gemini_fallback: PhotoFallback = PhotoFallback::Managed,
});

section!(VoiceInput {
    enabled: bool = false,
    hand: Hand = Hand::Left,
    sound_volume: i64 = 70,
    sound_muted: bool = false,
    haptics: bool = false,
    guide_seen: bool = false,
});

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Intent {
    pub translation: Translation,
    pub local_llm: LocalLlm,
    pub stt: Stt,
    pub peer_stt: PeerStt,
    pub languages: Languages,
    pub audio: Audio,
    pub desktop_audio: DesktopAudio,
    pub overlay: Overlay,
    pub readings: Readings,
    pub osc: Osc,
    pub secrets: SecretsLocation,
    pub ui: Ui,
    pub clipboard: Clipboard,
    pub peer_sharing: PeerSharing,
    pub integrated_context: IntegratedContext,
    pub telemetry: Telemetry,
    pub prompts: Prompts,
    pub photo: Photo,
    pub presets: Presets,
    pub voice_input: VoiceInput,
}
