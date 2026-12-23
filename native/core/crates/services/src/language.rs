use puripuly_base::speech::SourceLanguage;
use puripuly_settings::language_info;

const QWEN_AUDIO: &[&str] = &[
    "ko", "ja", "en", "vi", "th", "id", "ms", "tl", "hi", "ar", "fr", "de", "es", "pt", "ru", "it",
    "nl", "sv", "da", "fi", "no", "el", "pl", "cs", "hu", "ro", "bg", "hr", "sk", "zh",
];

const GEMINI: &[(&str, &str)] = &[
    ("ar", "ar"),
    ("cs", "cs-CZ"),
    ("da", "da-DK"),
    ("de", "de-DE"),
    ("el", "el-GR"),
    ("en", "en-US"),
    ("es", "es-ES"),
    ("fi", "fi-FI"),
    ("fr", "fr-FR"),
    ("he", "he-IL"),
    ("hi", "hi-IN"),
    ("id", "id-ID"),
    ("it", "it-IT"),
    ("ja", "ja-JP"),
    ("ko", "ko-KR"),
    ("nl", "nl-NL"),
    ("no", "nb-NO"),
    ("pl", "pl-PL"),
    ("pt", "pt-BR"),
    ("ru", "ru-RU"),
    ("sv", "sv-SE"),
    ("th", "th-TH"),
    ("tr", "tr-TR"),
    ("uk", "uk-UA"),
    ("vi", "vi-VN"),
    ("zh", "zh-CN"),
];

pub(crate) fn hints(
    source: &SourceLanguage,
    limit: usize,
    name: impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    let languages = match source {
        SourceLanguage::Fixed(language) => std::slice::from_ref(language),
        SourceLanguage::Detected { expected } => expected,
    };
    let mut hints: Vec<String> = Vec::new();
    for hint in languages
        .iter()
        .filter_map(|language| name(language.trim()))
    {
        if hints.len() == limit {
            break;
        }
        if !hints.contains(&hint) {
            hints.push(hint);
        }
    }
    hints
}

fn base(code: &str) -> String {
    code.split('-').next().unwrap_or_default().to_lowercase()
}

pub(crate) fn deepgram(code: &str) -> &'static str {
    language_info(code).map_or("en", |language| language.code)
}

pub(crate) fn soniox(code: &str) -> Option<String> {
    Some(base(deepgram(code)))
}

pub(crate) fn qwen_audio(code: &str) -> Option<String> {
    let base = base(code);
    QWEN_AUDIO.contains(&base.as_str()).then_some(base)
}

pub(crate) fn gemini(code: &str) -> Option<String> {
    let base = base(code);
    let (_, locale) = GEMINI.iter().find(|(language, _)| *language == base)?;
    Some(if code.contains('-') { code } else { locale }.to_owned())
}

pub(crate) fn custom(code: &str) -> Option<String> {
    let primary = code.trim().split(['-', '_']).next()?.to_lowercase();
    let known =
        matches!(primary.len(), 2 | 3) && primary.bytes().all(|byte| byte.is_ascii_lowercase());
    known.then_some(primary)
}
