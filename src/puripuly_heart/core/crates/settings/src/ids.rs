use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

macro_rules! open_id {
    ($name:ident { $($variant:ident = $text:literal $(| $retired:literal)*),+ $(,)? }) => {
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name {
            $($variant,)+
            Other(String),
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub fn as_str(&self) -> &str {
                match self {
                    $(Self::$variant => $text,)+
                    Self::Other(text) => text,
                }
            }
        }

        impl From<&str> for $name {
            fn from(text: &str) -> Self {
                match text {
                    $($text $(| $retired)* => Self::$variant,)+
                    _ => Self::Other(text.to_owned()),
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                Ok(Self::from(String::deserialize(deserializer)?.as_str()))
            }
        }
    };
}

macro_rules! closed_id {
    ($name:ident { $($variant:ident = $text:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        pub enum $name {
            $(#[serde(rename = $text)] $variant,)+
        }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $text,)+
                }
            }

            pub fn parse(text: &str) -> Option<Self> {
                match text {
                    $($text => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }
    };
}

open_id!(TranslationModel {
    IndexTranslate35b = "index_translate_35b",
    IndexTranslate9b = "index_translate_9b",
    Gemma4 = "gemma4_26b_31b",
    DeepseekV4Flash41 = "deepseek_v4_flash_41",
    Gpt6Luna = "gpt_6_luna",
    Qwen38Flash = "qwen38_flash",
    ManagedGemma = "managed_gemma",
    ManagedGemma26b = "managed_gemma_26b",
    LocalLlm = "local_llm",
    CustomHttp = "custom_http",
});

open_id!(Connection {
    PublicApi = "public_api",
    Managed = "managed",
    ManagedChina = "managed_china",
    Chatgpt = "chatgpt",
    Openrouter = "openrouter",
    OpenrouterKorea = "openrouter_korea",
    OfficialByok = "official_byok",
    Ollama = "ollama",
    Cpu = "cpu",
    Gpu = "gpu",
    CustomHttp = "custom_http",
});

open_id!(SttProvider {
    LocalCpuAuto = "local_cpu_auto" | "local_orukeet" | "local_parakeet_v3" | "local_qwen",
    LocalCohereNano = "local_cohere_nano",
    LocalGigaam = "local_gigaam",
    LocalFunAsrNano = "local_fun_asr_nano",
    LocalTinyAsr = "local_tinyasr",
    LocalKanariaJapanese = "local_kanaria_ja",
    LocalQwenGpu = "local_qwen_gpu",
    LocalCohereGpu = "local_cohere_gpu",
    Deepgram = "deepgram",
    GeminiTranscribe = "gemini_transcribe",
    ElevenlabsScribe = "elevenlabs_scribe",
    QwenAudio = "qwen_audio",
    Soniox = "soniox",
    RollingFree = "rolling_free",
    Custom = "custom",
    CustomOffline = "custom_offline",
    CustomRealtime = "custom_realtime",
});

open_id!(CustomSttMode {
    Offline = "offline",
    Realtime = "realtime",
});

open_id!(CustomSttCompatibility {
    OpenaiTranscription = "openai_transcription",
    OpenaiRealtime = "openai_realtime",
});

open_id!(CredentialSource {
    None = "none",
    Managed = "managed",
    Byok = "byok",
});

open_id!(OverlayTarget {
    SteamVr = "steamvr",
    Desktop = "desktop",
});

open_id!(OverlaySize {
    Tiny = "tiny",
    XSmall = "xsmall",
    Small = "small",
    Medium = "medium",
    Large = "large",
    XLarge = "xlarge",
});

open_id!(SecretsBackend {
    Keyring = "keyring",
    EncryptedFile = "encrypted_file",
});

open_id!(PhotoCoordinates {
    Auto = "auto",
    NormalizedXyxy = "normalized_xyxy",
    NormalizedYxyx = "normalized_yxyx",
    PixelXyxy = "pixel_xyxy",
});

closed_id!(VoiceRoute {
    AsrLlm = "asr_llm",
    GeminiLiveTranslate = "gemini-4-live-translate",
});

closed_id!(QwenRegion {
    Beijing = "beijing",
    Singapore = "singapore",
});

closed_id!(EndpointMode {
    LegacyShared = "legacy_shared",
    WorkspaceDedicated = "workspace_dedicated",
});

closed_id!(RealtimeProfile {
    Legacy = "legacy",
    Official = "official",
});

closed_id!(PeerSourceMode {
    Manual = "manual",
    Auto = "auto",
});

closed_id!(OscMode {
    Automatic = "automatic",
    Manual = "manual",
    Off = "off",
});

closed_id!(OverlayAnchor {
    HeadLocked = "head_locked",
    SpatialLocked = "spatial_locked",
});

closed_id!(PhotoRoute {
    Managed = "managed",
    Chatgpt = "chatgpt",
    Openai = "openai",
    Gemini = "gemini",
    Custom = "custom",
});

closed_id!(PhotoFallback {
    Managed = "managed",
    FlashLite = "flash-lite",
});

closed_id!(Hand {
    Left = "left",
    Right = "right",
});

closed_id!(DiscordChannel {
    Stable = "stable",
    Ptb = "ptb",
    Canary = "canary",
});

closed_id!(ClaimSource {
    Discord = "discord",
    Qq = "qq",
});

closed_id!(LlmProvider {
    IndexTranslate = "index_translate",
    Openai = "openai",
    Chatgpt = "chatgpt",
    Openrouter = "openrouter",
    Qwen = "qwen",
    Deepseek = "deepseek",
    ManagedGemma = "managed_gemma",
    LocalLlm = "local_llm",
});

closed_id!(VerifiedProvider {
    Deepgram = "deepgram",
    Gemini = "gemini",
    ElevenlabsScribe = "elevenlabs_scribe",
    Soniox = "soniox",
    Openrouter = "openrouter",
    Openai = "openai",
    Deepseek = "deepseek",
    AlibabaBeijing = "alibaba_beijing",
    AlibabaSingapore = "alibaba_singapore",
});

closed_id!(CheckOutcome {
    Verified = "verified",
    Failed = "failed",
    Skipped = "skipped",
});
