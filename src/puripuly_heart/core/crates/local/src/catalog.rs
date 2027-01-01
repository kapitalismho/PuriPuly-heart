use std::sync::Arc;

use puripuly_base::speech::{COHERE_LANGUAGES, SourceLanguage, cpu_provider};
use puripuly_base::tinyasr::Pack;
use puripuly_base::{Channel, tinyasr};
use unicode_normalization::UnicodeNormalization;

const INVENTED_BY_QWEN: [&str; 2] = ["leşme", "acia"];
const VOICED_MARK: char = '\u{3099}';

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Place {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Model {
    Tiny(Pack, &'static str),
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
            Self::Tiny(pack, _) => pack.info().id,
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
            .or_else(|| {
                let pack = *Pack::ALL.iter().find(|pack| pack.info().id == id)?;
                Some(Self::Tiny(pack, pack.info().languages[0]))
            })
    }

    pub fn place(self) -> Place {
        match self {
            Self::QwenGpu | Self::CohereGpu => Place::Gpu,
            _ => Place::Cpu,
        }
    }

    pub fn chosen(provider: &str, language: &str) -> Option<Self> {
        let code = primary(language);
        let provider = if provider == "local_cpu_auto" {
            cpu_provider(&code)?
        } else {
            provider
        };
        match provider {
            "local_fun_asr_nano" => Some(Self::FunAsrNano),
            "local_tinyasr" => {
                return tinyasr::resolve(language).map(|(pack, code)| Self::Tiny(pack, code));
            }
            "local_kanaria_ja" => Some(Self::Kanaria),
            "local_cohere_nano" => Some(Self::CohereNano),
            "local_gigaam" => Some(Self::GigaAm),
            "local_qwen_gpu" => Some(Self::QwenGpu),
            "local_cohere_gpu" => Some(Self::CohereGpu),
            _ => None,
        }
        .filter(|model| *model == Self::QwenGpu || model.knows(&code))
    }

    fn knows(self, language: &str) -> bool {
        match self {
            Self::FunAsrNano => language == "zh",
            Self::Tiny(_, code) => language == code,
            Self::Kanaria => language == "ja",
            Self::GigaAm => matches!(language, "ru" | "en"),
            Self::CohereNano | Self::CohereGpu | Self::QwenGpu => {
                COHERE_LANGUAGES.contains(&language)
            }
        }
    }

    pub fn cancels(self) -> bool {
        !matches!(self, Self::Kanaria | Self::Tiny(..))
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
    fn tiny_serves_only_its_languages_and_keeps_shared_ones_apart() {
        for (source, code, pack) in [
            ("ko-KR", "ko", "tinyasr-ko"),
            ("id", "id", "tinyasr-id-ms"),
            ("ms", "ms", "tinyasr-id-ms"),
            ("TH_th", "th", "tinyasr-th-lo"),
            ("vi", "vi", "tinyasr-vi"),
        ] {
            let model = Model::chosen("local_tinyasr", source);
            assert!(matches!(model, Some(Model::Tiny(_, lang)) if lang == code));
            assert_eq!(model.unwrap().id(), pack);
            assert_eq!(model, Model::chosen("local_cpu_auto", source));
            assert!(Model::from_package_id(pack).is_some());
        }
        for source in ["en", "ja", "zh-CN", "ca"] {
            assert_eq!(Model::chosen("local_tinyasr", source), None, "{source}");
        }
        assert_eq!(Model::from_package_id("tinyasr-zh"), None);
        for lang in ["ko", "vi"] {
            assert_eq!(
                Model::chosen("local_cohere_nano", lang),
                Some(Model::CohereNano)
            );
        }
        assert_ne!(
            Model::chosen("local_cpu_auto", "id"),
            Model::chosen("local_cpu_auto", "ms")
        );
    }
}
