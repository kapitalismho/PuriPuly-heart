use puripuly_base::speech::Boundary;

use crate::text::{is_space, trimmed};

const LONGEST_GAP_MS: u64 = 1_500;
const MERGED_LINES: f64 = 2.0;
const JOINED_LINES: f64 = 4.0;
const LINE_WIDTH: f64 = (4096.0 - 2.0 * (48.0 + 24.0 + 5.0)) / 132.0 * 0.95;
const LONGER_IN_TRANSLATION: f64 = 1.617;
const OPEN_WORDS: &str = " a about am an and are as at because but can could for from had has have \
    her his how if in is its may might must my of on or our shall should so that the their they to \
    was were what when which while who will with would your ";
const KOREAN_ENDINGS: [&str; 32] = [
    "면서", "지만", "는데", "은데", "어서", "아서", "해서", "니까", "으며", "며", "고", "면",
    "도록", "려고", "다가", "거나", "든지", "은", "는", "이", "가", "을", "를", "에", "에서", "의",
    "와", "과", "로", "으로", "도", "만",
];
const ENGLISH_REPLIES: &str =
    " yeah yes yep no nope okay ok right sure mhm uh-huh hmm oh wow really exactly true ";
const KOREAN_REPLIES: &str = " 네 예 응 어 아니 아니요 아뇨 그래 그렇죠 맞아 맞아요 음 아 오 ";
const JAPANESE_REPLIES: &str = " はい うん いいえ ええ そう ";
const EDGES: &str = ".!?。？！,，、:;\"'“”‘’";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Join {
    Merge,
    Continue,
    Apart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cut {
    pub boundary: Boundary,
    pub silence_ms: u64,
    pub unfinished: bool,
    pub length_ms: u64,
}

impl Cut {
    fn mid_sentence(self) -> bool {
        self.boundary == Boundary::Deadline
            || self.boundary == Boundary::Pause && self.length_ms >= 4_000 && self.silence_ms < 500
            || self.unfinished
    }
}

pub struct Meeting<'a> {
    pub before: &'a str,
    pub after: &'a str,
    pub language: &'a str,
    pub gap_ms: Option<u64>,
    pub lines: f64,
    pub cut: Option<Cut>,
}

pub fn join(meeting: &Meeting) -> Join {
    let language = primary(meeting.language);
    let replies = match &*language {
        "en" => ENGLISH_REPLIES,
        "ko" => KOREAN_REPLIES,
        "ja" => JAPANESE_REPLIES,
        _ => "",
    };
    if meeting.gap_ms.is_none_or(|gap| gap > LONGEST_GAP_MS) || only(meeting.after, replies) {
        return Join::Apart;
    }
    let before = meeting.before.trim_end_matches(is_space);
    let after = meeting.after.trim_start_matches(is_space);
    let last = before
        .trim_end_matches(|mark| EDGES.contains(mark))
        .split(is_space)
        .rfind(|word| !word.is_empty())
        .unwrap_or_default()
        .to_lowercase();
    let ends = |marks: &str| before.ends_with(|mark| marks.contains(mark));
    let open = ends("—-…,，、")
        || before.ends_with("...")
        || !ends(".?!。？！")
        || language == "en" && (listed(OPEN_WORDS, &last) || after.starts_with(char::is_lowercase))
        || language == "ko" && KOREAN_ENDINGS.iter().any(|ending| last.ends_with(ending));
    let interrupted = (ends("—–-…,，、:;")
        || before.ends_with("...")
        || meeting.cut.is_some_and(Cut::mid_sentence))
        && !ends("?!？！")
        && meeting.lines <= JOINED_LINES;
    if !open && !interrupted {
        Join::Apart
    } else if meeting.lines <= MERGED_LINES {
        Join::Merge
    } else {
        Join::Continue
    }
}

fn listed(words: &str, word: &str) -> bool {
    !word.is_empty()
        && words
            .match_indices(word)
            .any(|(at, _)| words[..at].ends_with(' ') && words[at + word.len()..].starts_with(' '))
}

fn only(text: &str, replies: &str) -> bool {
    let text = text.to_lowercase();
    let mut words = 0;
    let word = |character: char| character.is_alphanumeric() || character == '_';
    let mut rest = text.trim_matches(|mark| EDGES.contains(mark) || " \t\n".contains(mark));
    while let Some(start) = rest.find(word) {
        rest = &rest[start..];
        let mut end = rest
            .find(|character| !word(character))
            .unwrap_or(rest.len());
        while let Some(more) = rest[end..]
            .strip_prefix('-')
            .filter(|more| more.starts_with(word))
        {
            end = rest.len() - more.len()
                + more
                    .find(|character| !word(character))
                    .unwrap_or(more.len());
        }
        if !listed(replies, &rest[..end]) {
            return false;
        }
        words += 1;
        rest = &rest[end..];
    }
    words > 0
}

fn primary(language: &str) -> String {
    language
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_lowercase()
}

pub fn expected_lines(texts: [&str; 3], source: &str, target: &str, scale_percent: u16) -> f64 {
    let (source, target) = (primary(source), primary(target));
    let ratio = match (&*source, &*target) {
        (source, target) if source == target => 1.0,
        ("en", "ko") => 0.856,
        _ => LONGER_IN_TRANSLATION,
    };
    let width: f64 = texts.iter().flat_map(|text| text.chars()).map(width).sum();
    width / (LINE_WIDTH / f64::from(scale_percent.max(100)) * 100.0) * ratio
}

fn width(character: char) -> f64 {
    match character {
        _ if is_space(character) => 0.32,
        '\u{1f000}'..='\u{1faff}' => 1.15,
        '\u{1100}'..='\u{11ff}'
        | '\u{3040}'..='\u{30ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{ac00}'..='\u{d7af}'
        | '\u{f900}'..='\u{faff}' => 1.0,
        '.' | ',' | ';' | ':' | '!' | '?' | '\'' | '"' | '-' | '–' | '—' | '(' | ')' | '['
        | ']' | '{' | '}' | '·' | '…' => 0.38,
        'i' | 'l' | 'I' | '|' => 0.42,
        _ if character.is_ascii() => 0.62,
        _ => 1.0,
    }
}

pub fn preview_text(text: &str) -> &str {
    let text = trimmed(text);
    let half = text.chars().count().div_ceil(2);
    let mark = |character: char| ".!?。？！,，、;；:：…—".contains(character);
    let mut end = None;
    let mut position = 0;
    let mut characters = text.char_indices().peekable();
    while let Some((at, character)) = characters.next() {
        position += 1;
        if !mark(character) {
            continue;
        }
        let mut stop = at + character.len_utf8();
        while let Some((at, character)) =
            characters.next_if(|(_, character)| ".!?…".contains(*character))
        {
            stop = at + character.len_utf8();
            position += 1;
        }
        if position >= half {
            end = Some(stop);
        }
    }
    end.map_or(text, |end| trimmed(&text[..end]))
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn exported() -> Value {
        let content = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../../protocol/values/conversation/joins.json"
        ));
        serde_json::from_str(content).expect("the exported values are JSON")
    }

    fn text(value: &Value) -> &str {
        value.as_str().expect("the value is a text")
    }

    #[test]
    fn two_pieces_meet_as_in_python() {
        for pair in exported()["pairs"].as_array().expect("pairs are a list") {
            let (before, after) = (text(&pair["before"]), text(&pair["after"]));
            let language = text(&pair["language"]);
            let space = if before.ends_with(' ') { "" } else { " " };
            let scale = pair["scale"].as_u64().expect("the scale is a percentage");
            let lines = expected_lines(
                [before, space, after],
                language,
                text(&pair["target"]),
                u16::try_from(scale).expect("the scale is small"),
            );
            let python = pair["lines"].as_f64().expect("the lines are a number");
            assert!((lines - python).abs() < 1e-9, "{pair}: {lines}");
            let cut = pair["cut"].as_array().map(|cut| Cut {
                boundary: match text(&cut[0]) {
                    "delivery_pause" => Boundary::Pause,
                    "delivery_deadline" => Boundary::Deadline,
                    _ => Boundary::Silence,
                },
                length_ms: cut[1].as_u64().expect("the length is a number"),
                silence_ms: cut[2].as_u64().expect("the pause is a number"),
                unfinished: cut[3] == true,
            });
            let action = join(&Meeting {
                before,
                after,
                language,
                gap_ms: pair["gap"].as_u64(),
                lines,
                cut,
            });
            let expected = match text(&pair["join"]) {
                "merge" => Join::Merge,
                "continuation" => Join::Continue,
                _ => Join::Apart,
            };
            assert_eq!(action, expected, "{pair}");
        }
    }

    #[test]
    fn an_early_piece_ends_where_python_ends_it() {
        for preview in exported()["previews"]
            .as_array()
            .expect("previews are a list")
        {
            assert_eq!(preview_text(text(&preview[0])), text(&preview[1]));
        }
    }
}
