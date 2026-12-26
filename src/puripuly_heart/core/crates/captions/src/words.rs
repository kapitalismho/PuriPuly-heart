use std::ops::Range;
use std::sync::Arc;

use puripuly_base::Text;
use puripuly_base::speech::LanguageRun;
use puripuly_messages::renderer::ReadingSpan;
use unicode_script::{Script, UnicodeScript};

use crate::fragments::Fragment;
use crate::status::{Guide, Line};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Words {
    pub text: Arc<str>,
    pub language: Arc<str>,
    pub guide: Guide,
    pub read_as: Option<Arc<str>>,
}

pub(crate) struct Said {
    pub line: Line,
    pub whole: Text,
    pub heard: Arc<[LanguageRun]>,
    pub shown: Arc<str>,
    pub range: Range<usize>,
    pub left_out: Vec<Range<usize>>,
    pub settled: bool,
}

impl Words {
    pub fn none() -> Self {
        Self {
            text: "".into(),
            language: "".into(),
            guide: Guide::None,
            read_as: None,
        }
    }
}

impl Said {
    pub fn all(line: Line, text: &Text, heard: &Arc<[LanguageRun]>, settled: bool) -> Option<Self> {
        let inner = text.text.trim();
        if inner.is_empty() {
            return None;
        }
        let start = text.text.len() - text.text.trim_start().len();
        let range = start..start + inner.len();
        Some(Self {
            line,
            shown: if range.len() == text.text.len() {
                text.text.clone()
            } else {
                inner.into()
            },
            whole: text.clone(),
            heard: heard.clone(),
            range,
            left_out: Vec::new(),
            settled,
        })
    }

    pub fn part(
        line: Line,
        text: &Text,
        heard: &Arc<[LanguageRun]>,
        settled: bool,
        fragment: &Fragment,
    ) -> Self {
        Self {
            line,
            whole: text.clone(),
            heard: heard.clone(),
            shown: fragment.text.clone(),
            range: fragment.range.clone(),
            left_out: fragment.left_out.clone(),
            settled,
        }
    }

    pub fn on_one_line(self) -> Self {
        if !self.shown.contains(['\n', '\r']) {
            return self;
        }
        let words: Vec<_> = self.shown.split_whitespace().collect();
        Self {
            shown: words.join(" ").into(),
            settled: false,
            ..self
        }
    }

    pub fn words(self, guide: &Guide) -> Words {
        let whole = &*self.whole.text;
        let kept = self.kept();
        let guide = match guide {
            _ if !kept
                .iter()
                .any(|part| whole[part.clone()].contains(readable))
                && self.range != (0..whole.len()) =>
            {
                Guide::None
            }
            Guide::Ready(spans) if self.range != (0..whole.len()) || kept.len() > 1 => {
                Guide::Ready(cut(whole, spans, &kept))
            }
            other => other.clone(),
        };
        let guide = match guide {
            Guide::Ready(spans) if spans.iter().all(|span| span.reading.is_none()) => {
                Guide::Pending
            }
            other => other,
        };
        let as_shown = match kept.as_slice() {
            [part] => whole[part.clone()] == *self.shown,
            _ => false,
        };
        Words {
            read_as: (!as_shown && guide != Guide::None).then(|| {
                let read: String = kept.iter().map(|part| &whole[part.clone()]).collect();
                read.into()
            }),
            guide,
            text: self.shown,
            language: self.whole.language,
        }
    }

    fn kept(&self) -> Vec<Range<usize>> {
        let mut start = self.range.start;
        let mut kept = Vec::with_capacity(self.left_out.len() + 1);
        for gap in &self.left_out {
            if start < gap.start {
                kept.push(start..gap.start);
            }
            start = gap.end;
        }
        kept.push(start..self.range.end);
        kept
    }
}

fn cut(whole: &str, spans: &[ReadingSpan], kept: &[Range<usize>]) -> Arc<[ReadingSpan]> {
    let mut offset = 0;
    let mut parts = Vec::new();
    for part in kept {
        let start = whole[..part.start].chars().count();
        let end = start + whole[part.clone()].chars().count();
        for span in spans {
            let (left, right) = (span.start.max(start), span.end.min(end));
            if left >= right {
                continue;
            }
            let entire = left == span.start && right == span.end;
            parts.push(ReadingSpan {
                start: left - start + offset,
                end: right - start + offset,
                text: if entire {
                    span.text.clone()
                } else {
                    let skipped = span.text.chars().skip(left - span.start);
                    skipped.take(right - left).collect()
                },
                reading: span.reading.clone().filter(|_| entire),
                language: span.language.clone().filter(|_| entire),
                scheme: span.scheme.filter(|_| entire),
            });
        }
        offset += end - start;
    }
    parts.into()
}

fn readable(character: char) -> bool {
    ('가'..='힣').contains(&character) || character.script() == Script::Han
}
