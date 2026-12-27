use std::ops::Range;

use puripuly_base::speech::LanguageRun;
use unicode_script::{Script, UnicodeScript};

use crate::Language;
use crate::korean::is_syllable;
use crate::service::Languages;

const MAX_CHARACTERS: usize = 8192;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Run {
    pub bytes: Range<usize>,
    pub language: Language,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Evidence {
    Unspecified,
    Known(Language),
    Unread,
}

impl Evidence {
    fn of(tag: &str) -> Self {
        let tag = tag.trim().to_ascii_lowercase().replace('_', "-");
        let mut parts = tag.split('-');
        let primary = parts.next().unwrap_or_default();
        match (primary, parts.next()) {
            ("" | "auto" | "mul" | "und" | "unknown" | "multilingual", _) => Self::Unspecified,
            ("zh", Some("yue" | "nan" | "wuu" | "hak" | "gan" | "hsn")) => Self::Unread,
            ("ja" | "jpn", _) => Self::Known(Language::Japanese),
            ("ko" | "kor", _) => Self::Known(Language::Korean),
            ("zh" | "zho" | "chi" | "cmn", _) => Self::Known(Language::Chinese),
            _ => Self::Unread,
        }
    }

    fn or(self, fallback: Self) -> Self {
        if self == Self::Unspecified {
            fallback
        } else {
            self
        }
    }
}

pub(crate) fn is_han(character: char) -> bool {
    character.script() == Script::Han
}

fn is_kana(character: char) -> bool {
    matches!(character.script(), Script::Hiragana | Script::Katakana)
}

pub(crate) fn resolve(
    text: &str,
    language: &str,
    heard: &[LanguageRun],
    enabled: Languages,
) -> Vec<Run> {
    let mut runs = Vec::new();
    if enabled == Languages::default() || text.chars().nth(MAX_CHARACTERS).is_some() {
        return runs;
    }
    for (bytes, evidence) in evidence(text, Evidence::of(language), heard) {
        let part = &text[bytes.clone()];
        match evidence {
            Evidence::Known(language) => {
                let readable = if language == Language::Korean {
                    is_syllable
                } else {
                    is_han
                };
                if enabled.contains(language) && part.contains(readable) {
                    runs.push(Run { bytes, language });
                }
            }
            Evidence::Unspecified => detect(part, bytes.start, enabled, &mut runs),
            Evidence::Unread => {}
        }
    }
    runs
}

fn evidence(
    text: &str,
    fallback: Evidence,
    heard: &[LanguageRun],
) -> Vec<(Range<usize>, Evidence)> {
    let mut covered = 0;
    let gapless = heard.iter().all(|run| {
        let follows = run.text.start == covered;
        covered = run.text.end;
        follows
    });
    if !gapless || covered != text.len() {
        return vec![(0..text.len(), fallback)];
    }
    let mut parts: Vec<(Range<usize>, Evidence)> = Vec::new();
    for run in heard.iter().filter(|run| !run.text.is_empty()) {
        let current = Evidence::of(&run.language).or(fallback);
        match parts.last_mut() {
            Some((bytes, language)) if *language == current => bytes.end = run.text.end,
            _ => parts.push((run.text.clone(), current)),
        }
    }
    parts
}

fn detect(part: &str, start: usize, enabled: Languages, runs: &mut Vec<Run>) {
    #[derive(PartialEq)]
    enum Class {
        Hangul,
        Japanese,
        Other,
    }
    let class = |character: char| {
        if is_syllable(character) {
            Class::Hangul
        } else if character == 'ー' || is_han(character) || is_kana(character) {
            Class::Japanese
        } else {
            Class::Other
        }
    };
    let mut rest = part;
    while let Some(first) = rest.chars().next() {
        let kind = class(first);
        let length = rest
            .find(|character| class(character) != kind)
            .unwrap_or(rest.len());
        let (token, after) = rest.split_at(length);
        let from = start + part.len() - rest.len();
        let language = match kind {
            Class::Hangul => Some(Language::Korean),
            Class::Japanese if token.contains(is_kana) && token.contains(is_han) => {
                Some(Language::Japanese)
            }
            _ => None,
        };
        if let Some(language) = language.filter(|&language| enabled.contains(language)) {
            runs.push(Run {
                bytes: from..from + length,
                language,
            });
        }
        rest = after;
    }
}
