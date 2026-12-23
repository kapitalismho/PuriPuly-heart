use std::sync::Arc;

use puripuly_base::speech::{LanguageRun, SourceLanguage, Transcript};
use unicode_script::{Script, UnicodeScript};

pub const AUTO: &str = "auto";

const LEADING_MARKS: &str = ",.?!;:";
const DETACHED_MARKS: &str = ",?!、。，？！；：";
const SPACED_MARKS: &str = ".,!?;:";

pub fn is_space(character: char) -> bool {
    character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
}

pub fn trimmed(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub fn has_words(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

pub fn says_the_same(before: &str, after: &str, only_the_end: bool) -> bool {
    if before == after {
        return true;
    }
    let mark = |character: char| is_space(character) || ".,…。，、".contains(character);
    let bare = |text: &'_ str| -> (usize, usize) {
        let end = text.trim_end_matches(mark).len();
        let start = if only_the_end {
            0
        } else {
            end - text[..end].trim_start_matches(mark).len()
        };
        (start, end)
    };
    let (left, right) = (bare(before), bare(after));
    let (left, right) = (&before[left.0..left.1], &after[right.0..right.1]);
    !left.is_empty() && left == right
}

pub fn without_loose_marks(text: &str) -> &str {
    let mut rest = text.trim_start_matches(is_space);
    let mut found = false;
    loop {
        let run = |marks: &str| rest.trim_start_matches(|mark| marks.contains(mark));
        let leading = run(LEADING_MARKS);
        let next = if leading.len() < rest.len() && leading.chars().next().is_none_or(is_space) {
            leading
        } else if run(DETACHED_MARKS).len() < rest.len() {
            run(DETACHED_MARKS)
        } else if let Some(after) = rest.strip_prefix('．')
            && !after.starts_with(is_digit)
        {
            after
        } else {
            return if found { rest } else { text };
        };
        found = true;
        rest = next.trim_start_matches(is_space);
    }
}

fn is_digit(character: char) -> bool {
    character.is_numeric() && !character.is_alphabetic()
}

fn is_unspaced(character: char) -> bool {
    matches!(
        character.script(),
        Script::Bopomofo | Script::Han | Script::Hiragana | Script::Katakana | Script::Thai
    ) || matches!(character, 'ー' | 'ｰ')
}

pub fn needs_space(left: &str, right: &str, streamed: bool) -> bool {
    let mut before = left.chars().rev();
    let (Some(last), Some(first)) = (before.next(), right.chars().next()) else {
        return false;
    };
    if streamed && first == '.' && right[1..].starts_with(char::is_uppercase) {
        return last.is_alphanumeric() || SPACED_MARKS.contains(last);
    }
    if SPACED_MARKS.contains(last) {
        if first.is_alphabetic() {
            return !is_unspaced(first);
        }
        if !is_digit(first) {
            return false;
        }
        let previous = before.next();
        if last == '.' && previous.is_some_and(is_digit) {
            return false;
        }
        let following = right.chars().find(|character| !is_digit(*character));
        return ![previous, following]
            .into_iter()
            .flatten()
            .any(|character| character.is_alphabetic() && is_unspaced(character));
    }
    let words = last.is_alphanumeric() && first.is_alphanumeric();
    if streamed {
        return words && !is_unspaced(last) && !is_unspaced(first);
    }
    words && (last.is_ascii() && first.is_ascii() || left.contains(' ') || right.contains(' '))
}

pub fn heard_languages(source: &SourceLanguage, transcript: &Transcript) -> Arc<[LanguageRun]> {
    let unknown = unknown(source);
    let length = transcript.text.len();
    let whole = |language: &Arc<str>| {
        let run = LanguageRun {
            text: 0..length,
            language: language.clone(),
        };
        Arc::from([run])
    };
    if !covers(
        transcript
            .languages
            .iter()
            .map(|run| (run.text.start, run.text.end)),
        length,
    ) {
        return whole(transcript.detected.as_ref().unwrap_or(&unknown));
    }
    transcript
        .languages
        .iter()
        .map(|run| LanguageRun {
            text: run.text.clone(),
            language: if run.language.is_empty() {
                transcript.detected.clone().unwrap_or(unknown.clone())
            } else {
                run.language.clone()
            },
        })
        .collect()
}

pub fn covers(runs: impl Iterator<Item = (usize, usize)>, length: usize) -> bool {
    let mut end = Some(0);
    for (start, stop) in runs {
        end = end.filter(|end| *end == start).map(|_| stop);
    }
    end == Some(length) && length > 0
}

pub fn cut_languages(runs: &[LanguageRun], start: usize, end: usize) -> Vec<LanguageRun> {
    runs.iter()
        .filter(|run| run.text.start < end && run.text.end > start)
        .map(|run| LanguageRun {
            text: run.text.start.max(start) - start..run.text.end.min(end) - start,
            language: run.language.clone(),
        })
        .collect()
}

pub fn add_language(runs: &mut Vec<LanguageRun>, length: usize, language: &Arc<str>) {
    if length == 0 {
        return;
    }
    let start = runs.last().map_or(0, |run| run.text.end);
    match runs.last_mut() {
        Some(run) if run.language == *language => run.text.end += length,
        _ => runs.push(LanguageRun {
            text: start..start + length,
            language: language.clone(),
        }),
    }
}

pub fn told_languages(mut runs: Vec<LanguageRun>, source: &SourceLanguage) -> Arc<[LanguageRun]> {
    let unknown = unknown(source);
    for run in &mut runs {
        if run.language.is_empty() {
            run.language = unknown.clone();
        }
    }
    let plain = matches!(source, SourceLanguage::Fixed(_));
    if plain && runs.iter().all(|run| run.language == unknown) {
        return Arc::default();
    }
    runs.into()
}

fn unknown(source: &SourceLanguage) -> Arc<str> {
    match source {
        SourceLanguage::Fixed(language) => language.clone(),
        SourceLanguage::Detected { .. } => AUTO.into(),
    }
}
