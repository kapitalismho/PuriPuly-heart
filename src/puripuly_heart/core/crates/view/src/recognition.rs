use puripuly_base::Channel;
use puripuly_base::speech::{COHERE_LANGUAGES as COHERE, cpu_provider};
use puripuly_settings::{Settings, SttProvider};

use crate::models;

const DEEPGRAM: &[&str] = &[
    "bg", "ca", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hi", "hu", "id", "it", "ja",
    "ko", "lt", "lv", "ms", "nl", "no", "pl", "pt", "ro", "ru", "sk", "sv", "tr", "uk", "vi",
    "zh-CN", "zh-TW",
];
const GEMINI: &[&str] = &[
    "ar", "cs", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "id", "it", "ja", "ko", "nl",
    "no", "pl", "pt", "ru", "sv", "th", "tr", "uk", "vi", "zh",
];
const QWEN_AUDIO: &[&str] = &[
    "zh", "ko", "ja", "en", "vi", "th", "id", "ms", "tl", "hi", "ar", "fr", "de", "es", "pt", "ru",
    "it", "nl", "sv", "da", "fi", "no", "el", "pl", "cs", "hu", "ro", "bg", "hr", "sk",
];
const QWEN_LOCAL: &[&str] = &[
    "zh", "ko", "ja", "en", "de", "ru", "fr", "pt", "ar", "it", "es", "hi", "id", "th", "tr", "uk",
    "vi", "cs", "da", "fi", "ms", "no", "pl", "sv",
];
const GIGAAM: &[&str] = &["ru", "en"];
const FUN_ASR: &[&str] = &["zh"];
const KANARIA: &[&str] = &["ja"];

const LOCAL: [(&str, &str, &[&str]); 5] = [
    ("local_fun_asr_nano", models::FUN_ASR_NANO, FUN_ASR),
    ("local_kanaria_ja", models::KANARIA, KANARIA),
    ("local_cohere_nano", models::COHERE_NANO, COHERE),
    ("local_gigaam", models::GIGAAM, GIGAAM),
    ("local_cohere_gpu", models::COHERE_GPU, COHERE),
];

pub const GPU_PROVIDERS: [&str; 2] = ["local_qwen_gpu", "local_cohere_gpu"];

pub fn is_local(provider: &str) -> bool {
    provider.starts_with("local_")
}

pub fn supports(provider: &str, language: &str) -> bool {
    let base = base(language);
    let base = base.as_str();
    match provider {
        "deepgram" => DEEPGRAM.contains(&language) || DEEPGRAM.contains(&base),
        "gemini_transcribe" => GEMINI.contains(&base),
        "qwen_audio" => QWEN_AUDIO.contains(&base),
        "local_tinyasr" => models::tinyasr_model_for_language(language).is_some(),
        "local_qwen_gpu" => QWEN_LOCAL.contains(&base),
        "local_cpu_auto" => cpu_provider(base).is_some(),
        _ => LOCAL
            .iter()
            .find(|(name, _, _)| *name == provider)
            .is_none_or(|(_, _, languages)| languages.contains(&base)),
    }
}

pub fn uses_hotword_model(provider: &str, language: &str) -> bool {
    match provider {
        "local_cpu_auto" => cpu_provider(&base(language)) == Some("local_kanaria_ja"),
        "local_kanaria_ja" => supports(provider, language),
        _ => false,
    }
}

pub fn required_model(provider: &str, language: &str) -> Option<&'static str> {
    let provider = if provider == "local_cpu_auto" {
        cpu_provider(&base(language))?
    } else {
        provider
    };
    match provider {
        "local_tinyasr" => models::tinyasr_model_for_language(language),
        "local_qwen_gpu" => Some(models::QWEN_GPU),
        _ => LOCAL
            .iter()
            .find(|(name, _, _)| *name == provider)
            .map(|(_, model, _)| *model),
    }
}

pub fn heard_language(settings: &Settings, channel: Channel) -> &str {
    let languages = &settings.intent.languages;
    match channel {
        Channel::Own => &languages.source_language,
        Channel::Peer => languages.effective_peer_source(),
    }
}

pub fn needed_model(settings: &Settings, channel: Channel) -> Option<&'static str> {
    if settings.uses_direct_voice(channel) {
        return None;
    }
    let provider = match channel {
        Channel::Own => &settings.intent.stt.provider,
        Channel::Peer => &settings.intent.peer_stt.provider,
    };
    required_model(provider.as_str(), heard_language(settings, channel))
}

pub fn detects_language(provider: &str, rolling: &[SttProvider]) -> bool {
    match provider {
        "local_qwen_gpu" | "soniox" | "gemini_transcribe" | "elevenlabs_scribe" | "qwen_audio" => {
            true
        }
        "rolling_free" => {
            rolling.is_empty()
                || rolling.contains(&SttProvider::GeminiTranscribe)
                || rolling.contains(&SttProvider::ElevenlabsScribe)
        }
        _ => false,
    }
}

fn base(language: &str) -> String {
    language
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}
