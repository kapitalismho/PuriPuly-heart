use std::sync::{Arc, LazyLock};

use regex::{Captures, Regex};

use crate::wrap::{is_blank, length, trim};

pub const DEFAULT_SOURCE_FORMAT: &str = "{original} ({translation})";
pub const DEFAULT_CUSTOM_FORMAT: &str =
    "{previous_original:10} ({previous_translation})\\n\\n{original}\\n{translation}";
pub const MAX_FORMAT_CHARS: usize = 120;

const TRANSLATION: &str = "{translation}";
const DEFAULT_PREVIOUS_SECONDS: u64 = 10;
const MAX_PREVIOUS_SECONDS: u64 = 60;

static PREVIOUS: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"\{previous_(?:original|translation)(?::(\d+))?\}"));
static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| {
    pattern(r"\{(original|translation|previous_original|previous_translation)(?::\d+)?\}")
});
static DIGIT: LazyLock<Regex> = LazyLock::new(|| pattern(r"\A\d\z"));

fn pattern(text: &str) -> Regex {
    Regex::new(text).expect("constant pattern")
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Retention {
    pub template: Arc<str>,
    pub seconds: u64,
    pub original: Arc<str>,
    pub translation: Arc<str>,
    pub templated: bool,
}

struct Values<'a> {
    original: &'a str,
    translation: &'a str,
    previous: Option<&'a Retention>,
}

impl<'a> Values<'a> {
    fn previous(&self, text: impl Fn(&'a Retention) -> &'a str) -> Option<&'a str> {
        self.previous.map(text).filter(|text| !text.is_empty())
    }
}

fn lines(template: &str) -> Vec<String> {
    template
        .replace("\\n", "\n")
        .split('\n')
        .map(str::to_owned)
        .collect()
}

pub fn valid_source_format(format: &str) -> bool {
    length(format) <= MAX_FORMAT_CHARS
        && lines(format)
            .iter()
            .any(|line| line.contains(TRANSLATION) && !PREVIOUS.is_match(line))
}

fn normalized(format: &str) -> &str {
    if valid_source_format(format) {
        format
    } else {
        DEFAULT_SOURCE_FORMAT
    }
}

fn render(line: &str, values: &Values<'_>) -> Option<String> {
    let mut missing = false;
    let rendered = PLACEHOLDER.replace_all(line, |found: &Captures<'_>| {
        let value = match (&found[1], found[0].contains(':')) {
            ("original", false) => Some(values.original),
            ("translation", false) => Some(values.translation),
            ("previous_original", _) => values.previous(|previous| &previous.original),
            ("previous_translation", _) => values.previous(|previous| &previous.translation),
            _ => return found[0].to_owned(),
        };
        missing |= value.is_none();
        value.unwrap_or_default().to_owned()
    });
    (!missing).then(|| rendered.into_owned())
}

fn join(lines: &[String]) -> String {
    let text = lines.join("\n");
    let lines: Vec<&str> = text.split('\n').collect();
    let Some(start) = lines.iter().position(|line| !is_blank(line)) else {
        return String::new();
    };
    let end = lines
        .iter()
        .rposition(|line| !is_blank(line))
        .map_or(start, |last| last + 1);
    lines[start..end].join("\n")
}

fn fill(format: &str, values: &Values<'_>) -> String {
    let lines: Vec<String> = lines(normalized(format))
        .iter()
        .filter_map(|line| render(line, values))
        .collect();
    join(&lines)
}

pub fn compose(format: &str, original: &str, translation: &str) -> String {
    fill(
        format,
        &Values {
            original,
            translation,
            previous: None,
        },
    )
}

fn is_digit(code: u32) -> bool {
    char::from_u32(code).is_some_and(|character| DIGIT.is_match(character.encode_utf8(&mut [0; 4])))
}

fn digit_value(character: char) -> u64 {
    let code = u32::from(character);
    let first = (0..=code)
        .rev()
        .take_while(|code| is_digit(*code))
        .last()
        .unwrap_or(code);
    u64::from((code - first) % 10)
}

fn seconds(digits: &str) -> u64 {
    digits
        .chars()
        .fold(0, |value: u64, digit| {
            value.saturating_mul(10).saturating_add(digit_value(digit))
        })
        .clamp(1, MAX_PREVIOUS_SECONDS)
}

pub fn retention(
    format: &str,
    original: &Arc<str>,
    translation: Option<&Arc<str>>,
    templated: bool,
) -> Option<Retention> {
    let template = normalized(format);
    PREVIOUS.is_match(template).then(|| Retention {
        template: template.into(),
        seconds: PREVIOUS
            .captures_iter(template)
            .find_map(|found| found.get(1))
            .map_or(DEFAULT_PREVIOUS_SECONDS, |digits| seconds(digits.as_str())),
        original: Arc::clone(original),
        translation: translation.cloned().unwrap_or_else(|| "".into()),
        templated,
    })
}

pub fn stack(current: &Retention, body: &str, previous: &Retention) -> String {
    let values = Values {
        original: &current.original,
        translation: &current.translation,
        previous: Some(previous),
    };
    if current.templated {
        return trim(&fill(&current.template, &values)).to_owned();
    }
    let mut above = Vec::new();
    let mut below = Vec::new();
    let mut body_seen = false;
    for line in lines(&current.template) {
        if !PREVIOUS.is_match(&line) && !is_blank(&line) {
            body_seen = true;
        } else if let Some(rendered) = render(&line, &values) {
            let part = if body_seen { &mut below } else { &mut above };
            part.push(rendered);
        }
    }
    above.push(body.to_owned());
    above.append(&mut below);
    join(&above)
}
