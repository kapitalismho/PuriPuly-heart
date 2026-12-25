use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use puripuly_base::speech::{SegmentId, Speaker, SpeakerRun};
use puripuly_recognition::News;
use serde_json::Value;

use crate::scribe::PROVIDER;

const REMEMBERED: usize = 32;
const MOST_RUNS: usize = 256;
const MOST_NAMES: usize = 4096;
const LONGEST_NAME: usize = 128;

#[derive(Clone, Debug)]
struct Said {
    segment: SegmentId,
    index: u64,
    raw: String,
    runs: Option<Arc<[SpeakerRun]>>,
}

#[derive(Clone, Debug)]
pub(crate) struct Speakers {
    session: Arc<str>,
    said: VecDeque<Said>,
    merged: HashMap<Arc<str>, Arc<str>>,
    overflowed: bool,
}

impl Speakers {
    pub(crate) fn new(session: &str) -> Self {
        Self {
            session: session.into(),
            said: VecDeque::new(),
            merged: HashMap::new(),
            overflowed: false,
        }
    }

    pub(crate) fn remember(&mut self, segment: SegmentId, index: u64, raw: String) {
        if self.overflowed {
            return;
        }
        self.said.push_back(Said {
            segment,
            index,
            raw,
            runs: None,
        });
        if self.said.len() > REMEMBERED {
            self.said.pop_front();
        }
    }

    pub(crate) fn told(&mut self, message: &Value) -> Option<News> {
        let index = message["segment_index"].as_u64()?;
        let place = self.said.iter().position(|said| said.index == index)?;
        let said = &self.said[place];
        if said.runs.is_some() || message["text"].as_str() != Some(&said.raw) {
            return None;
        }
        let runs: Arc<[SpeakerRun]> = self.runs(&said.raw, message["words"].as_array()?)?.into();
        let said = &mut self.said[place];
        said.runs = Some(Arc::clone(&runs));
        Some(News::SpeakersRevised {
            segment: said.segment,
            speakers: runs,
        })
    }

    fn runs(&self, raw: &str, words: &[Value]) -> Option<Vec<SpeakerRun>> {
        let start = raw.len() - raw.trim_start().len();
        let end = raw.trim_end().len();
        let mut runs: Vec<SpeakerRun> = Vec::new();
        let mut offset = 0;
        for word in words {
            let text = word["text"].as_str()?;
            if !raw[offset..].starts_with(text) {
                return None;
            }
            let label = match &word["speaker_id"] {
                Value::Null => None,
                name => Some(self.current(&named(name)?)),
            };
            let (from, to) = (offset.max(start), (offset + text.len()).min(end));
            offset += text.len();
            if from >= to {
                continue;
            }
            let speaker = label.map(|label| self.speaker(label));
            match runs.last_mut() {
                Some(last) if last.speaker == speaker => last.text.end = to - start,
                _ => runs.push(SpeakerRun {
                    text: from - start..to - start,
                    speaker,
                    spoken_ms: None,
                    overlaps: false,
                }),
            }
        }
        (offset == raw.len() && (1..=MOST_RUNS).contains(&runs.len())).then_some(runs)
    }

    pub(crate) fn merge(&mut self, message: &Value) -> Vec<News> {
        let names = (
            named(&message["from_speaker_id"]),
            named(&message["to_speaker_id"]),
        );
        let (Some(from), Some(into)) = names else {
            return Vec::new();
        };
        let (from, into) = (self.current(&from), self.current(&into));
        if from == into || self.overflowed {
            return Vec::new();
        }
        if self.merged.len() == MOST_NAMES {
            self.overflowed = true;
            self.said.clear();
            return Vec::new();
        }
        self.merged.insert(Arc::clone(&from), Arc::clone(&into));
        let (from, into) = (self.speaker(from), self.speaker(into));
        let mut news = Vec::new();
        for said in &mut self.said {
            let Some(runs) = &mut said.runs else {
                continue;
            };
            if !runs.iter().any(|run| run.speaker.as_ref() == Some(&from)) {
                continue;
            }
            for run in Arc::make_mut(runs) {
                if run.speaker.as_ref() == Some(&from) {
                    run.speaker = Some(into.clone());
                }
            }
            news.push(News::SpeakersRevised {
                segment: said.segment,
                speakers: Arc::clone(runs),
            });
        }
        news.push(News::SpeakersMerged { from, into });
        news
    }

    fn current(&self, name: &Arc<str>) -> Arc<str> {
        let mut name = name;
        while let Some(into) = self.merged.get(name) {
            name = into;
        }
        Arc::clone(name)
    }

    fn speaker(&self, label: Arc<str>) -> Speaker {
        Speaker {
            service: PROVIDER.into(),
            scope: Arc::clone(&self.session),
            label,
        }
    }
}

fn named(name: &Value) -> Option<Arc<str>> {
    let name = name.as_str()?;
    (!name.trim().is_empty() && name.chars().count() <= LONGEST_NAME).then(|| name.into())
}
