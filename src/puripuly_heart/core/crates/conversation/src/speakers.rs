use std::sync::Arc;

use puripuly_base::Voice;
use puripuly_base::speech::{LanguageRun, Speaker, Transcript};

use crate::text::{covers, has_words};

const COLORS: u8 = 4;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Mark {
    Undivided,
    Known(Speaker),
    Missing,
    Mixed,
    Malformed,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Said {
    pub length: usize,
    pub speaker: Option<Speaker>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Group {
    pub start: usize,
    pub end: usize,
    pub language: Option<Arc<str>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Colors {
    scope: Option<(Arc<str>, Arc<str>)>,
    past: Option<(Arc<str>, Arc<str>)>,
    speakers: Vec<(Speaker, u8)>,
    used: Vec<u8>,
    reserved: Vec<u8>,
}

impl Mark {
    pub fn of(text: &str, said: &[Said]) -> Self {
        if said.iter().map(|part| part.length).sum::<usize>() != text.len() {
            return Self::Malformed;
        }
        let mut found: Option<&Speaker> = None;
        let mut start = 0;
        for part in said {
            let words = &text[start..start + part.length];
            start += part.length;
            let Some(speaker) = part.speaker.as_ref().filter(|_| has_words(words)) else {
                continue;
            };
            if found.is_some_and(|found| found != speaker) {
                return Self::Mixed;
            }
            found = Some(speaker);
        }
        found.map_or(Self::Missing, |speaker| Self::Known(speaker.clone()))
    }

    pub fn speaker(&self) -> Option<&Speaker> {
        match self {
            Self::Known(speaker) => Some(speaker),
            _ => None,
        }
    }

    pub fn joins(&self, next: &Self) -> bool {
        match (self, next) {
            (Self::Known(before), Self::Known(after)) => before == after,
            (Self::Known(_) | Self::Missing, Self::Known(_) | Self::Missing) => true,
            _ => false,
        }
    }
}

pub fn said(transcript: &Transcript) -> Vec<Said> {
    let ranges = transcript
        .speakers
        .iter()
        .map(|run| (run.text.start, run.text.end));
    if !covers(ranges, transcript.text.len()) {
        return Vec::new();
    }
    transcript
        .speakers
        .iter()
        .map(|run| Said {
            length: run.text.len(),
            speaker: run.speaker.clone(),
        })
        .collect()
}

pub fn cut_said(said: &[Said], start: usize, end: usize) -> Vec<Said> {
    let mut offset = 0;
    said.iter()
        .filter_map(|part| {
            let (from, to) = (offset, offset + part.length);
            offset = to;
            (from < end && to > start).then(|| Said {
                length: to.min(end) - from.max(start),
                speaker: part.speaker.clone(),
            })
        })
        .collect()
}

pub fn groups(text: &str, languages: &[LanguageRun], said: &[Said], joins: bool) -> Vec<Group> {
    struct Part<'a> {
        group: Group,
        speaker: Option<&'a Speaker>,
    }
    let whole = [LanguageRun {
        text: 0..text.len(),
        language: Arc::default(),
    }];
    let ranges = languages.iter().map(|run| (run.text.start, run.text.end));
    let languages = if covers(ranges, text.len()) {
        languages
    } else {
        &whole
    };
    let mut parts: Vec<Part> = Vec::new();
    let mut speakers = said.iter();
    let mut speaker = speakers.next();
    let mut until = speaker.map_or(text.len(), |part| part.length);
    for run in languages {
        let mut start = run.text.start;
        while start < run.text.end {
            while start >= until {
                speaker = speakers.next();
                until += speaker.map_or(text.len(), |part| part.length);
            }
            let end = run.text.end.min(until);
            let language = (!run.language.is_empty()).then(|| run.language.clone());
            let who = speaker.and_then(|part| part.speaker.as_ref());
            match parts.last_mut() {
                Some(last) if last.group.language == language && last.speaker == who => {
                    last.group.end = end;
                }
                _ => parts.push(Part {
                    group: Group {
                        start,
                        end,
                        language,
                    },
                    speaker: who,
                }),
            }
            start = end;
        }
    }
    let mut spoken: Vec<Part> = Vec::new();
    for mut part in parts {
        if !has_words(&text[part.group.start..part.group.end]) {
            if let Some(last) = spoken.last_mut() {
                last.group.end = part.group.end;
            }
            continue;
        }
        part.group.start = spoken.last().map_or(0, |last| last.group.end);
        match spoken.last_mut() {
            Some(last)
                if joins
                    && !said.is_empty()
                    && last.group.language == part.group.language
                    && (last.speaker == part.speaker
                        || last.speaker.is_none()
                        || part.speaker.is_none()) =>
            {
                last.group.end = part.group.end;
                last.speaker = last.speaker.or(part.speaker);
            }
            _ => spoken.push(part),
        }
    }
    spoken.into_iter().map(|part| part.group).collect()
}

impl Colors {
    pub fn voice(&mut self, mark: &Mark, late: bool) -> Voice {
        let speaker = match mark {
            Mark::Undivided => return Voice::Undivided,
            Mark::Known(speaker) => speaker.clone(),
            _ => return Voice::Unclear,
        };
        let scope = Some((speaker.service.clone(), speaker.scope.clone()));
        if self.scope != scope {
            if late && self.past == scope {
                return Voice::Known {
                    speaker,
                    color: None,
                };
            }
            *self = Self {
                past: self.scope.take(),
                scope,
                reserved: std::mem::take(&mut self.reserved),
                ..Self::default()
            };
        }
        let known = self.speakers.iter().find(|(known, _)| *known == speaker);
        let color = known.map(|(_, color)| *color).or_else(|| {
            let taken = |color: &u8| self.used.contains(color) || self.reserved.contains(color);
            let color = (0..COLORS).find(|color| !taken(color))?;
            self.used.push(color);
            self.speakers.push((speaker.clone(), color));
            Some(color)
        });
        Voice::Known { speaker, color }
    }

    pub fn reserve(&mut self, colors: Vec<u8>) {
        self.speakers.retain(|(_, color)| !colors.contains(color));
        self.reserved = colors;
    }

    pub fn merge(&mut self, from: &Speaker, into: &Speaker) {
        let Some(index) = self.speakers.iter().position(|(known, _)| known == from) else {
            return;
        };
        let (_, color) = self.speakers.remove(index);
        if !self.speakers.iter().any(|(known, _)| known == into) {
            self.speakers.push((into.clone(), color));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_never_has_the_color_of_a_connected_person() {
        let mut colors = Colors::default();
        let color = |colors: &mut Colors, label: &str| {
            let speaker = Speaker {
                service: "service".into(),
                scope: "scope".into(),
                label: label.into(),
            };
            match colors.voice(&Mark::Known(speaker), false) {
                Voice::Known { color, .. } => color,
                voice => panic!("{voice:?}"),
            }
        };
        assert_eq!(color(&mut colors, "one"), Some(0));
        assert_eq!(color(&mut colors, "two"), Some(1));
        colors.reserve(vec![1, 2]);
        assert_eq!(color(&mut colors, "one"), Some(0));
        assert_eq!(color(&mut colors, "two"), Some(3));
        assert_eq!(color(&mut colors, "three"), None);
        colors.reserve(Vec::new());
        assert_eq!(color(&mut colors, "three"), Some(2));
    }
}
