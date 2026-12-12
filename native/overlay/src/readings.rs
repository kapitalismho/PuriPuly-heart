use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::Arc;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub struct ReadingSpan {
    pub start: usize,
    pub end: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheme: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "WireReadings")]
pub struct CaptionReadings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_reading_text: Option<Arc<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_reading_text: Option<Arc<str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_readings: Option<Arc<[ReadingSpan]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_readings: Option<Arc<[ReadingSpan]>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub primary_reading_eligible: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub secondary_reading_eligible: bool,
}

#[derive(Deserialize)]
struct WireReadings {
    primary_reading_text: Option<serde_json::Value>,
    secondary_reading_text: Option<serde_json::Value>,
    primary_readings: Option<serde_json::Value>,
    secondary_readings: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "optional_field")]
    primary_reading_eligible: bool,
    #[serde(default, deserialize_with = "optional_field")]
    secondary_reading_eligible: bool,
}

impl From<WireReadings> for CaptionReadings {
    fn from(wire: WireReadings) -> Self {
        let (primary_reading_text, primary_readings, primary_reading_eligible) = decode_role(
            wire.primary_reading_text,
            wire.primary_readings,
            wire.primary_reading_eligible,
        );
        let (secondary_reading_text, secondary_readings, secondary_reading_eligible) = decode_role(
            wire.secondary_reading_text,
            wire.secondary_readings,
            wire.secondary_reading_eligible,
        );
        Self {
            primary_reading_text,
            primary_readings,
            primary_reading_eligible,
            secondary_reading_text,
            secondary_readings,
            secondary_reading_eligible,
        }
    }
}

fn decode_role(
    alternate: Option<serde_json::Value>,
    spans: Option<serde_json::Value>,
    eligible: bool,
) -> (Option<Arc<str>>, Option<Arc<[ReadingSpan]>>, bool) {
    let alternate = alternate.map(serde_json::from_value).transpose();
    let spans = spans.map(serde_json::from_value).transpose();
    match (alternate, spans) {
        (Ok(None), spans) => (None, spans.unwrap_or_default(), eligible),
        (Ok(text), Ok(spans)) => (text, spans, eligible),
        _ => (None, None, false),
    }
}

fn optional_field<'de, D: Deserializer<'de>, T: Default + DeserializeOwned>(
    d: D,
) -> Result<T, D::Error> {
    Ok(serde_json::from_value(serde_json::Value::deserialize(d)?).unwrap_or_default())
}

impl CaptionReadings {
    pub(crate) fn primary_visible(&self, text: &str) -> bool {
        (self.primary_reading_eligible || self.primary_readings.is_some())
            && !text.trim().is_empty()
    }

    pub(crate) fn secondary_visible(&self, enabled: bool) -> bool {
        enabled && (self.secondary_reading_eligible || self.secondary_readings.is_some())
    }

    pub(crate) fn eligible(&self, primary: &str, secondary_enabled: bool) -> bool {
        self.primary_visible(primary) || self.secondary_visible(secondary_enabled)
    }

    pub(crate) fn primary_source<'a>(&'a self, primary: &'a str) -> &'a str {
        self.primary_reading_text.as_deref().unwrap_or(primary)
    }

    pub(crate) fn secondary_source<'a>(&'a self, secondary: &'a str) -> &'a str {
        self.secondary_reading_text.as_deref().unwrap_or(secondary)
    }

    pub(crate) fn validate(&mut self, primary: &str, secondary: &str, finalized_peer: bool) {
        for (ordinary, alternate, spans, eligible) in [
            (
                primary,
                &mut self.primary_reading_text,
                &mut self.primary_readings,
                &mut self.primary_reading_eligible,
            ),
            (
                secondary,
                &mut self.secondary_reading_text,
                &mut self.secondary_readings,
                &mut self.secondary_reading_eligible,
            ),
        ] {
            if let Some(text) = alternate.as_deref() {
                if !finalized_peer
                    || !compatible_reading_text(ordinary, text)
                    || !validate_spans(text, spans)
                {
                    *spans = None;
                    *eligible = false;
                }
                if !(*eligible || spans.is_some()) || ordinary.trim().is_empty() {
                    *alternate = None;
                }
            } else {
                validate_spans(ordinary, spans);
            }
        }
    }
}

fn compatible_reading_text(ordinary: &str, alternate: &str) -> bool {
    fn normalized(text: &str) -> impl Iterator<Item = u8> + '_ {
        let mut bytes = text.bytes().peekable();
        std::iter::from_fn(move || match bytes.next()? {
            b'\r' => {
                bytes.next_if_eq(&b'\n');
                Some(b'\n')
            }
            byte => Some(byte),
        })
    }
    if alternate.is_empty() {
        return false;
    }
    let mut alt = normalized(alternate).peekable();
    for byte in normalized(ordinary) {
        if alt.next_if_eq(&byte).is_none() && byte != b'\n' {
            return false;
        }
    }
    alt.next_if_eq(&b'\n');
    alt.next().is_none()
}

fn validate_spans(source: &str, annotation: &mut Option<Arc<[ReadingSpan]>>) -> bool {
    let Some(spans) = annotation.as_deref() else {
        return true;
    };
    let coverage = aligned_coverage(source, spans);
    if coverage != Some(true) {
        *annotation = None;
    }
    coverage.is_some()
}

fn aligned_coverage(source: &str, spans: &[ReadingSpan]) -> Option<bool> {
    let mut graphemes = source.graphemes(true);
    let mut tail = source;
    let mut offset = 0;
    let mut has_reading = false;
    for span in spans {
        let remainder = tail.strip_prefix(&span.text)?;
        if span.text.is_empty() || span.start != offset || !valid_reading(span) {
            return None;
        }
        let mut bytes = 0;
        while bytes < span.text.len() {
            let cluster = graphemes.next()?;
            bytes += cluster.len();
            offset += cluster.chars().count();
        }
        if bytes != span.text.len() || offset != span.end {
            return None;
        }
        tail = remainder;
        has_reading |= span.reading.is_some();
    }
    tail.is_empty().then_some(has_reading)
}

fn valid_reading(span: &ReadingSpan) -> bool {
    match (
        span.language.as_deref(),
        span.scheme.as_deref(),
        span.reading.as_deref(),
    ) {
        (None, None, None) => true,
        (Some("ja"), Some("furigana"), Some(s)) => {
            !s.is_empty()
                && s.chars()
                    .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ー'))
        }
        (Some("ko"), Some("rr"), Some(s)) => romanized(s.chars(), false),
        (Some("zh"), Some("pinyin"), Some(s)) => romanized(s.nfd(), true),
        _ => false,
    }
}

fn romanized(chars: impl Iterator<Item = char>, tone_marks: bool) -> bool {
    let mut in_word = false;
    for c in chars {
        if c.is_ascii_alphabetic() {
            in_word = true;
        } else if in_word && matches!(c, ' ' | '\'' | '’' | '-') {
            in_word = false;
        } else if !(in_word
            && tone_marks
            && matches!(
                c,
                '\u{300}' | '\u{301}' | '\u{302}' | '\u{304}' | '\u{308}' | '\u{30c}'
            ))
        {
            return false;
        }
    }
    in_word
}
