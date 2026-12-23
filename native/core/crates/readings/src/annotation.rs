use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Language {
    #[serde(rename = "ja")]
    Japanese,
    #[serde(rename = "ko")]
    Korean,
    #[serde(rename = "zh")]
    Chinese,
}

impl Language {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Japanese => "ja",
            Self::Korean => "ko",
            Self::Chinese => "zh",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Reading {
    pub text: Box<str>,
    pub language: Language,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub text: Box<str>,
    pub reading: Option<Reading>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Annotation {
    text: Arc<str>,
    spans: Vec<Span>,
}

pub(crate) struct Token {
    pub bytes: Range<usize>,
    pub reading: Box<str>,
    pub language: Language,
}

impl Annotation {
    pub fn plain(text: Arc<str>) -> Self {
        Self::assemble(text, Vec::new())
    }

    pub(crate) fn assemble(text: Arc<str>, tokens: Vec<Token>) -> Self {
        let mut spans = Vec::with_capacity(tokens.len() * 2 + 1);
        let (mut byte, mut offset) = (0, 0);
        let mut push = |range: Range<usize>, reading: Option<Reading>| {
            if !range.is_empty() {
                let piece = &text[range];
                let start = offset;
                offset += piece.chars().count();
                spans.push(Span {
                    start,
                    end: offset,
                    text: piece.into(),
                    reading,
                });
            }
        };
        for token in tokens {
            push(byte..token.bytes.start, None);
            byte = token.bytes.end;
            push(
                token.bytes,
                Some(Reading {
                    text: token.reading,
                    language: token.language,
                }),
            );
        }
        push(byte..text.len(), None);
        Self { text, spans }
    }

    pub fn text(&self) -> &Arc<str> {
        &self.text
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }
}
