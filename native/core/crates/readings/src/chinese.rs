use std::ops::Range;
use std::sync::LazyLock;

use pinyin::ToPinyin;

struct Phrase {
    word: &'static str,
    syllables: &'static str,
}

static PHRASES: LazyLock<Vec<Phrase>> = LazyLock::new(|| {
    include_str!("../data/phrases.txt")
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(word, syllables)| Phrase { word, syllables })
        .collect()
});

enum Match {
    Phrase(&'static Phrase),
    Unfinished,
    Nothing,
}

fn longest(text: &str) -> Match {
    let mut candidates = PHRASES.as_slice();
    let mut found = None;
    for (index, character) in text.char_indices() {
        let prefix = &text[..index + character.len_utf8()];
        let from = candidates.partition_point(|phrase| phrase.word < prefix);
        candidates = &candidates[from..];
        let count = candidates.partition_point(|phrase| phrase.word.starts_with(prefix));
        candidates = &candidates[..count];
        match candidates.first() {
            Some(phrase) if phrase.word == prefix => found = Some(phrase),
            Some(_) => {}
            None => return found.map_or(Match::Nothing, Match::Phrase),
        }
    }
    found.map_or(Match::Unfinished, Match::Phrase)
}

fn is_word_character(character: char) -> bool {
    matches!(
        character,
        '〇' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{323af}'
    )
}

pub(crate) fn read(text: &str) -> Vec<(Range<usize>, &'static str)> {
    let mut readings = Vec::new();
    let mut start = 0;
    while let Some(skipped) = text[start..].find(is_word_character) {
        start += skipped;
        let rest = &text[start..];
        let length = rest
            .find(|character| !is_word_character(character))
            .unwrap_or(rest.len());
        read_section(&rest[..length], start, &mut readings);
        start += length;
    }
    readings
}

fn read_section(section: &str, offset: usize, readings: &mut Vec<(Range<usize>, &'static str)>) {
    let mut start = 0;
    while let Some(first) = section[start..].chars().next() {
        let (length, syllables) = match longest(&section[start..]) {
            Match::Phrase(phrase) => (phrase.word.len(), Some(phrase.syllables)),
            Match::Unfinished => (section.len() - start, None),
            Match::Nothing => (first.len_utf8(), None),
        };
        let mut syllables = syllables.map(|syllables| syllables.split(' '));
        for (index, character) in section[start..start + length].char_indices() {
            let syllable = match &mut syllables {
                Some(syllables) => syllables.next(),
                None => character.to_pinyin().map(|pinyin| pinyin.with_tone()),
            };
            let from = offset + start + index;
            readings.extend(syllable.map(|syllable| (from..from + character.len_utf8(), syllable)));
        }
        start += length;
    }
}
