use std::sync::LazyLock;

use regex::Regex;

const MIN_SENTENCE_CHARS: usize = 6;
const TERMINATORS: &str = ".?!。？！…‼⁇⁈⁉．";
const CLOSERS: &str = "\"'”’」』）)]】》";

static SCRIPTS: LazyLock<[(&str, Regex); 2]> = LazyLock::new(|| {
    [
        ("ko", r"\x{ac00}-\x{d7a3}\x{1100}-\x{11ff}\x{3130}-\x{318f}"),
        ("ja", r"\x{3040}-\x{30ff}"),
    ]
    .map(|(language, letters)| {
        let run = format!(r"[{letters}]+(?:[\s,.!?、。！？]*[{letters}]+)*[,.!?、。！？]*\s*");
        (language, Regex::new(&run).expect("the pattern is constant"))
    })
});

fn is_space(character: char) -> bool {
    character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
}

pub(crate) fn blank(text: &str) -> bool {
    text.chars().all(is_space)
}

pub(crate) fn trimmed(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub(crate) fn from_first_word(text: &str) -> &str {
    text.trim_start_matches(is_space)
}

pub(crate) fn first_chars(text: &str, count: usize) -> (&str, &str) {
    let end = text
        .char_indices()
        .nth(count)
        .map_or(text.len(), |(at, _)| at);
    text.split_at(end)
}

pub(crate) fn sentence_ends(text: &str) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(|character| TERMINATORS.contains(character)) {
        let marks = &rest[start..];
        let after = marks.trim_start_matches(|character| TERMINATORS.contains(character));
        let dots_only = marks[..marks.len() - after.len()]
            .bytes()
            .all(|byte| byte == b'.');
        rest = after.trim_start_matches(|character| CLOSERS.contains(character));
        if !dots_only || rest.is_empty() || rest.starts_with(is_space) {
            ends.push(text.len() - rest.len());
        }
    }
    ends
}

pub(crate) fn ends_sentence(text: &str) -> bool {
    let text = text.trim_end_matches(is_space);
    sentence_ends(text).last() == Some(&text.len())
}

pub(crate) fn source_cut(existing: &str, fragment: &str) -> Option<usize> {
    let combined = format!("{existing}{fragment}");
    sentence_ends(&combined)
        .into_iter()
        .find(|end| {
            let letters = combined[..*end].chars().filter(|letter| !is_space(*letter));
            *end > existing.len() && letters.count() >= MIN_SENTENCE_CHARS
        })
        .map(|end| end - existing.len())
}

pub(crate) fn translation_cut(existing: &str, fragment: &str, need: usize) -> Option<usize> {
    let wanted = need.max(sentence_ends(existing).len() + 1);
    let ends = sentence_ends(&format!("{existing}{fragment}"));
    ends.get(wanted - 1)?
        .checked_sub(existing.len())
        .filter(|cut| *cut > 0)
}

pub(crate) fn joiner(left: &str, right: &str) -> &'static str {
    let (Some(last), Some(first)) = (left.chars().next_back(), right.chars().next()) else {
        return "";
    };
    if is_space(last) || is_space(first) || unspaced(last) && unspaced(first) {
        ""
    } else {
        " "
    }
}

fn unspaced(letter: char) -> bool {
    matches!(letter,
        '\u{3000}'..='\u{30ff}'
        | '\u{3400}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{ff00}'..='\u{ffef}')
}

pub(crate) fn family(code: &str) -> String {
    let base = code.split('-').next().unwrap_or_default().to_lowercase();
    if base == "nb" { "no".to_owned() } else { base }
}

pub(crate) fn has_other_script(text: &str, family: &str) -> bool {
    SCRIPTS
        .iter()
        .any(|(language, run)| *language != family && run.is_match(text))
}

pub(crate) fn without_other_scripts(mut text: String, family: &str) -> String {
    for (language, run) in SCRIPTS.iter() {
        if *language != family && run.is_match(&text) {
            text = run.replace_all(&text, "").into_owned();
        }
    }
    text
}
