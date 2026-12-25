use std::sync::Arc;

use puripuly_base::speech::{PEER_SHARING, Speaker};
use puripuly_base::{TurnId, Voice};
use puripuly_messages::renderer::SpeakerStyle;

const PALETTE: [SpeakerStyle; 4] = [
    SpeakerStyle::Gold,
    SpeakerStyle::Cyan,
    SpeakerStyle::Coral,
    SpeakerStyle::Blue,
];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Group {
    service: Arc<str>,
    scope: Arc<str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Paint {
    pub style: Option<SpeakerStyle>,
    crowded: bool,
    waited_in: Option<Group>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Painter {
    newest: Option<(TurnId, Group)>,
}

impl Group {
    fn of(speaker: &Speaker) -> Self {
        Self {
            service: speaker.service.clone(),
            scope: speaker.scope.clone(),
        }
    }
}

impl Paint {
    pub fn revise(&mut self, before: &Voice, after: &Voice) {
        if before != after && *after != Voice::Undivided {
            self.style = None;
        }
    }

    fn colored(&self) -> bool {
        self.style.is_some_and(|style| style != SpeakerStyle::Gray)
    }
}

fn recognized(voice: &Voice) -> Option<&Speaker> {
    match voice {
        Voice::Known { speaker, .. } => {
            Some(speaker).filter(|known| *known.service != *PEER_SHARING)
        }
        _ => None,
    }
}

impl Painter {
    pub fn paint(&mut self, shown: &mut [(TurnId, &Voice, &mut Paint)]) {
        for (place, voice, _) in shown.iter() {
            if let Some(speaker) = recognized(voice)
                && self
                    .newest
                    .as_ref()
                    .is_none_or(|(newest, _)| *newest < *place)
            {
                self.newest = Some((*place, Group::of(speaker)));
            }
        }
        let newest = self.newest.as_ref().map(|(_, group)| group);
        let earlier_colours = shown.iter().any(|(_, voice, paint)| {
            recognized(voice).is_some_and(|speaker| Some(&Group::of(speaker)) != newest)
                && paint.colored()
        });
        for (_, voice, paint) in shown {
            if paint.style.is_some() {
                continue;
            }
            paint.crowded = false;
            paint.style = Some(match voice {
                Voice::Undivided => SpeakerStyle::Gold,
                Voice::Unclear => SpeakerStyle::Gray,
                Voice::Known { speaker, color } => {
                    let group = Group::of(speaker);
                    let hands_over = Some(&group) != newest
                        || paint.waited_in.as_ref() == Some(&group)
                        || earlier_colours;
                    if hands_over && recognized(voice).is_some() {
                        paint.waited_in = Some(group);
                        SpeakerStyle::Gray
                    } else {
                        paint.crowded = color.is_none() && recognized(voice).is_some();
                        color
                            .and_then(|color| PALETTE.get(usize::from(color)).copied())
                            .unwrap_or(SpeakerStyle::Gray)
                    }
                }
            });
        }
    }
}

pub(crate) fn divided(upper: (&Voice, &Paint), lower: (&Voice, &Paint)) -> bool {
    match (upper, lower) {
        (
            (Voice::Known { speaker: upper, .. }, above),
            (Voice::Known { speaker: lower, .. }, below),
        ) => {
            above.crowded
                && below.crowded
                && Group::of(upper) == Group::of(lower)
                && upper.label != lower.label
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice(service: &str, scope: &str, label: &str, color: Option<u8>) -> Voice {
        let speaker = Speaker {
            service: service.into(),
            scope: scope.into(),
            label: label.into(),
        };
        Voice::Known { speaker, color }
    }

    #[test]
    fn people_who_share_keep_their_colors_beside_recognized_speakers() {
        let voices = [
            voice(PEER_SHARING, "a.1", "peer 1", Some(1)),
            voice("soniox", "stream 1", "1", Some(0)),
            voice(PEER_SHARING, "b.1", "peer 2", Some(2)),
            voice("soniox", "stream 1", "2", Some(3)),
            voice(PEER_SHARING, "a.2", "peer 1", Some(1)),
        ];
        let mut paints = vec![Paint::default(); voices.len()];
        let places = voices.iter().zip(&mut paints).enumerate();
        let mut shown: Vec<_> = places
            .map(|(place, (voice, paint))| (TurnId(place as u64), voice, paint))
            .collect();
        Painter::default().paint(&mut shown);
        let styles: Vec<_> = paints.iter().map(|paint| paint.style).collect();
        let expected = [
            SpeakerStyle::Cyan,
            SpeakerStyle::Gold,
            SpeakerStyle::Coral,
            SpeakerStyle::Blue,
            SpeakerStyle::Cyan,
        ];
        assert_eq!(styles, expected.map(Some));
    }
}
