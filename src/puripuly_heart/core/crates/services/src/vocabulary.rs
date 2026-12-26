use puripuly_base::speech::SourceLanguage;
use puripuly_settings::Stt;

const MOST_TERMS: usize = 100;

pub fn vocabulary(settings: &Stt, source: &SourceLanguage) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    if !settings.custom_vocabulary_enabled {
        return terms;
    }
    let languages = match source {
        SourceLanguage::Fixed(language) => std::slice::from_ref(language),
        SourceLanguage::Detected { expected } => expected,
    };
    for language in languages {
        for term in of_language(settings, language) {
            if !terms.contains(&term) {
                terms.push(term);
            }
        }
    }
    terms
}

fn of_language(settings: &Stt, language: &str) -> Vec<String> {
    let base = || {
        language
            .split('-')
            .next()
            .unwrap_or_default()
            .to_lowercase()
    };
    let stored = settings
        .custom_terms
        .get(language)
        .or_else(|| settings.custom_terms.get(&base()));
    let mut terms: Vec<String> = Vec::new();
    for term in stored.into_iter().flatten().map(|term| term.trim()) {
        if terms.len() == MOST_TERMS {
            break;
        }
        if !term.is_empty() && !terms.iter().any(|known| known == term) {
            terms.push(term.to_owned());
        }
    }
    terms
}
