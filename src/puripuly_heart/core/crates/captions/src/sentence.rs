const ABBREVIATIONS: [&str; 11] = [
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "vs.", "etc.", "e.g.", "i.e.",
];
const VOICE_CHARACTERS: usize = 180;

pub(crate) fn complete(text: &str) -> bool {
    let text = text
        .trim_end()
        .trim_end_matches(|mark| "\"'”’」』】)".contains(mark));
    if text.ends_with(['!', '?', '。', '！', '？']) {
        return true;
    }
    if !text.ends_with('.') || text.ends_with("...") {
        return false;
    }
    let word = text
        .split_whitespace()
        .next_back()
        .unwrap_or_default()
        .to_lowercase();
    let stem = &word[..word.len().saturating_sub(1)];
    !ABBREVIATIONS.contains(&&*word)
        && !stem.contains('.')
        && stem
            .chars()
            .next_back()
            .is_some_and(|last| !last.is_numeric())
        && !(stem.len() == 1 && stem.chars().all(|letter| letter.is_ascii_alphabetic()))
}

pub(crate) fn latest(text: &str) -> String {
    let text = text.trim();
    let count = text.chars().count();
    if count <= VOICE_CHARACTERS {
        return text.to_owned();
    }
    let hidden = count - (VOICE_CHARACTERS - 1);
    std::iter::once('…')
        .chain(text.chars().skip(hidden))
        .collect()
}
