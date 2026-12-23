use std::sync::Arc;

use puripuly_base::speech::Speaker;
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

impl Painter {
    pub fn paint(&mut self, shown: &mut [(TurnId, &Voice, &mut Paint)]) {
        for (place, voice, _) in shown.iter() {
            if let Voice::Known { speaker, .. } = voice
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
            matches!(voice, Voice::Known { speaker, .. } if Some(&Group::of(speaker)) != newest)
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
                    if Some(&group) != newest
                        || paint.waited_in.as_ref() == Some(&group)
                        || earlier_colours
                    {
                        paint.waited_in = Some(group);
                        SpeakerStyle::Gray
                    } else {
                        paint.crowded = color.is_none();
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
