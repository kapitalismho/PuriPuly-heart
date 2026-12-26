#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Language {
    pub code: &'static str,
    pub name: &'static str,
}

macro_rules! languages {
    ($($code:literal $name:literal),+ $(,)?) => {
        pub const LANGUAGES: &[Language] = &[$(Language { code: $code, name: $name }),+];
    };
}

languages! {
    "ar" "Arabic", "bg" "Bulgarian", "ca" "Catalan", "cs" "Czech", "da" "Danish",
    "de" "German", "el" "Greek", "en" "English", "es" "Spanish", "et" "Estonian",
    "fi" "Finnish", "fr" "French", "hi" "Hindi", "hu" "Hungarian", "id" "Indonesian",
    "it" "Italian", "ja" "Japanese", "ko" "Korean", "lt" "Lithuanian", "lv" "Latvian",
    "ms" "Malay", "nl" "Dutch", "no" "Norwegian", "pl" "Polish", "pt" "Portuguese",
    "ro" "Romanian", "ru" "Russian", "sk" "Slovak", "sv" "Swedish", "th" "Thai",
    "tr" "Turkish", "uk" "Ukrainian", "vi" "Vietnamese",
    "zh-CN" "Chinese (Simplified)", "zh-TW" "Chinese (Traditional)",
}

pub(crate) fn supported(code: &str) -> Option<&'static Language> {
    LANGUAGES.iter().find(|language| language.code == code)
}

pub fn language_info(code: &str) -> Option<&'static Language> {
    supported(code)
        .or_else(|| supported(&code.split('-').next().unwrap_or_default().to_lowercase()))
}
