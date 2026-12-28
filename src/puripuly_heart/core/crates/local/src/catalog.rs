use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_base::speech::SourceLanguage;
use unicode_normalization::UnicodeNormalization;

const COHERE: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];
const INVENTED_BY_QWEN: [&str; 2] = ["leşme", "acia"];
const VOICED_MARK: char = '\u{3099}';

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Place {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Model {
    Tiny(&'static str),
    FunAsrNano,
    Kanaria,
    CohereNano,
    GigaAm,
    QwenGpu,
    CohereGpu,
}

impl Model {
    pub const ALL: [Self; 6] = [
        Self::FunAsrNano,
        Self::Kanaria,
        Self::CohereNano,
        Self::GigaAm,
        Self::QwenGpu,
        Self::CohereGpu,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::FunAsrNano => "fun-asr-nano-2512-q8-0-transcribe-cpu",
            Self::Tiny(lang) => match lang {
                "zh-Hans" | "zh-Hant" => "tinyasr-zh",
                "en" | "es" | "it" | "pt" => "tinyasr-en-es-it-pt",
                "ja" => "tinyasr-ja",
                "ko" => "tinyasr-ko",
                "fr" | "de" => "tinyasr-fr-de",
                "ru" | "uk" => "tinyasr-en-ru-uk",
                "nl" | "sv" | "no" | "da" => "tinyasr-nl-sv-no-da-is-af",
                "pl" | "cs" | "sk" => "tinyasr-pl-cs-sk",
                "hu" | "fi" | "et" => "tinyasr-hu-fi-et",
                "id" | "ms" => "tinyasr-id-ms",
                "lt" | "lv" => "tinyasr-lt-lv",
                "ar" => "tinyasr-ar",
                "bg" => "tinyasr-bg-sr-hr-bs-sl-mk",
                "el" => "tinyasr-el",
                "hi" => "tinyasr-hi-mr-ur",
                "ro" => "tinyasr-ro-sq",
                "th" => "tinyasr-th-lo",
                "tr" => "tinyasr-tr-az",
                "vi" => "tinyasr-vi",
                _ => "tinyasr-zh",
            },
            Self::Kanaria => "kanaria-v1.0-ja-q8",
            Self::CohereNano => "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
            Self::GigaAm => "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu",
            Self::QwenGpu => "qwen3-asr-1.7b-q6-k-transcribe-vulkan",
            Self::CohereGpu => "cohere-transcribe-2.0-q6-k-transcribe-vulkan",
        }
    }

    pub fn from_package_id(id: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|model| model.id() == id)
            .or_else(|| match id {
                "tinyasr-zh" => Some(Self::Tiny("zh-Hans")),
                "tinyasr-en-es-it-pt" => Some(Self::Tiny("en")),
                "tinyasr-ja" => Some(Self::Tiny("ja")),
                "tinyasr-ko" => Some(Self::Tiny("ko")),
                "tinyasr-fr-de" => Some(Self::Tiny("fr")),
                "tinyasr-en-ru-uk" => Some(Self::Tiny("ru")),
                "tinyasr-nl-sv-no-da-is-af" => Some(Self::Tiny("nl")),
                "tinyasr-pl-cs-sk" => Some(Self::Tiny("pl")),
                "tinyasr-hu-fi-et" => Some(Self::Tiny("hu")),
                "tinyasr-id-ms" => Some(Self::Tiny("id")),
                "tinyasr-lt-lv" => Some(Self::Tiny("lt")),
                "tinyasr-ar" => Some(Self::Tiny("ar")),
                "tinyasr-bg-sr-hr-bs-sl-mk" => Some(Self::Tiny("bg")),
                "tinyasr-el" => Some(Self::Tiny("el")),
                "tinyasr-hi-mr-ur" => Some(Self::Tiny("hi")),
                "tinyasr-ro-sq" => Some(Self::Tiny("ro")),
                "tinyasr-th-lo" => Some(Self::Tiny("th")),
                "tinyasr-tr-az" => Some(Self::Tiny("tr")),
                "tinyasr-vi" => Some(Self::Tiny("vi")),
                _ => None,
            })
    }

    pub fn place(self) -> Place {
        match self {
            Self::QwenGpu | Self::CohereGpu => Place::Gpu,
            _ => Place::Cpu,
        }
    }

    pub fn chosen(provider: &str, language: &str) -> Option<Self> {
        match provider {
            "local_cpu_auto" => {
                let language = primary(language);
                [
                    Self::FunAsrNano,
                    Self::Kanaria,
                    Self::CohereNano,
                    Self::GigaAm,
                ]
                .into_iter()
                .find(|model| model.knows(&language))
            }
            "local_fun_asr_nano" => Some(Self::FunAsrNano),
            "local_tinyasr" => match primary(language).as_str() {
                "zh" if language.eq_ignore_ascii_case("zh-TW")
                    || language.eq_ignore_ascii_case("zh-Hant") =>
                {
                    Some(Self::Tiny("zh-Hant"))
                }
                "zh" => Some(Self::Tiny("zh-Hans")),
                "en" => Some(Self::Tiny("en")),
                "es" => Some(Self::Tiny("es")),
                "it" => Some(Self::Tiny("it")),
                "pt" => Some(Self::Tiny("pt")),
                "ja" => Some(Self::Tiny("ja")),
                "ko" => Some(Self::Tiny("ko")),
                "fr" => Some(Self::Tiny("fr")),
                "de" => Some(Self::Tiny("de")),
                "ru" => Some(Self::Tiny("ru")),
                "uk" => Some(Self::Tiny("uk")),
                "nl" => Some(Self::Tiny("nl")),
                "sv" => Some(Self::Tiny("sv")),
                "no" => Some(Self::Tiny("no")),
                "da" => Some(Self::Tiny("da")),
                "pl" => Some(Self::Tiny("pl")),
                "cs" => Some(Self::Tiny("cs")),
                "sk" => Some(Self::Tiny("sk")),
                "hu" => Some(Self::Tiny("hu")),
                "fi" => Some(Self::Tiny("fi")),
                "et" => Some(Self::Tiny("et")),
                "id" => Some(Self::Tiny("id")),
                "ms" => Some(Self::Tiny("ms")),
                "lt" => Some(Self::Tiny("lt")),
                "lv" => Some(Self::Tiny("lv")),
                "ar" => Some(Self::Tiny("ar")),
                "bg" => Some(Self::Tiny("bg")),
                "el" => Some(Self::Tiny("el")),
                "hi" => Some(Self::Tiny("hi")),
                "ro" => Some(Self::Tiny("ro")),
                "th" => Some(Self::Tiny("th")),
                "tr" => Some(Self::Tiny("tr")),
                "vi" => Some(Self::Tiny("vi")),
                _ => None,
            },
            "local_kanaria_ja" => Some(Self::Kanaria),
            "local_cohere_nano" => Some(Self::CohereNano),
            "local_gigaam" => Some(Self::GigaAm),
            "local_qwen_gpu" => Some(Self::QwenGpu),
            "local_cohere_gpu" => Some(Self::CohereGpu),
            _ => None,
        }
        .filter(|model| *model == Self::QwenGpu || model.knows(&primary(language)))
    }

    fn knows(self, language: &str) -> bool {
        match self {
            Self::FunAsrNano => language == "zh",
            Self::Tiny(code) => language == primary(code),
            Self::Kanaria => language == "ja",
            Self::GigaAm => matches!(language, "ru" | "en"),
            Self::CohereNano | Self::CohereGpu | Self::QwenGpu => COHERE.contains(&language),
        }
    }

    pub fn cancels(self) -> bool {
        !matches!(self, Self::Kanaria | Self::Tiny(_))
    }

    pub fn invented(self, text: &str) -> bool {
        self == Self::QwenGpu && INVENTED_BY_QWEN.contains(&text)
    }
}

pub fn source(language: &SourceLanguage) -> (&str, bool) {
    match language {
        SourceLanguage::Fixed(language) => (language, false),
        SourceLanguage::Detected { expected } => {
            (expected.first().map_or("", |language| language), true)
        }
    }
}

pub fn primary(language: &str) -> String {
    let language = language.trim();
    language
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_lowercase()
}

pub fn hint(model: Model, language: &str, detects: bool) -> Option<Arc<str>> {
    match model {
        Model::CohereNano | Model::CohereGpu => {
            Some(primary(language)).filter(|code| !code.is_empty())
        }
        Model::GigaAm => None,
        _ if detects => None,
        _ => {
            let base = language.trim().split('-').next().unwrap_or_default();
            Some(base.to_lowercase())
                .filter(|code| matches!(code.as_str(), "en" | "ja" | "ko" | "zh"))
        }
    }
    .map(Arc::from)
}

pub fn joins(model: Model, channel: Channel, detects: bool, hint: Option<&str>) -> bool {
    match model.place() {
        Place::Cpu => model == Model::Kanaria,
        Place::Gpu => {
            channel == Channel::Own && !detects && hint.is_some_and(|language| language != "ja")
        }
    }
}

pub fn readings(term: &str) -> Vec<String> {
    let mut reading = String::new();
    for letter in term.nfkc() {
        match letter {
            'ァ'..='ヶ' | 'ヽ'..='ヾ' => reading.extend(hiragana(letter, 0x60)),
            'ぁ'..='ゖ' | '\u{3099}'..='ゞ' | 'ー' => reading.push(letter),
            'ヷ'..='ヺ' => {
                reading.extend(hiragana(letter, 0x68));
                reading.push(VOICED_MARK);
            }
            _ => return Vec::new(),
        }
    }
    if reading.is_empty() {
        Vec::new()
    } else {
        vec![reading]
    }
}

fn hiragana(katakana: char, distance: u32) -> Option<char> {
    char::from_u32(u32::from(katakana) - distance)
}

#[cfg(test)]
mod tiny_tests {
    use super::*;

    #[test]
    fn tiny_languages_are_separate_and_opt_in() {
        for (source, code, pack) in [
            ("zh-CN", "zh-Hans", "tinyasr-zh"),
            ("zh-TW", "zh-Hant", "tinyasr-zh"),
            ("en-US", "en", "tinyasr-en-es-it-pt"),
            ("es", "es", "tinyasr-en-es-it-pt"),
            ("it", "it", "tinyasr-en-es-it-pt"),
            ("pt", "pt", "tinyasr-en-es-it-pt"),
            ("ja", "ja", "tinyasr-ja"),
            ("ko", "ko", "tinyasr-ko"),
            ("fr", "fr", "tinyasr-fr-de"),
            ("de", "de", "tinyasr-fr-de"),
            ("ru", "ru", "tinyasr-en-ru-uk"),
            ("uk", "uk", "tinyasr-en-ru-uk"),
        ] {
            let model = Model::chosen("local_tinyasr", source);
            assert_eq!(model, Some(Model::Tiny(code)));
            assert_eq!(model.unwrap().id(), pack);
            assert_ne!(model, Model::chosen("local_cpu_auto", source));
            assert!(Model::from_package_id(pack).is_some());
        }
        assert_eq!(Model::chosen("local_tinyasr", "ca"), None);
    }
}
