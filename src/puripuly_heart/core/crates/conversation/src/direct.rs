use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, Origin, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};

use crate::machine::{Effect, Shared};
use crate::text::trimmed;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Voice {
    id: VoiceId,
    channel: Channel,
    turn: TurnId,
    place: TurnId,
    language: Arc<str>,
    targets: Arc<[Arc<str>]>,
    source: Arc<str>,
    translations: Arc<[Arc<str>]>,
    started: Time,
    shown: bool,
    over: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Voices(Vec<Voice>);

impl Voices {
    pub fn voiced(&mut self, shared: &mut Shared, channel: Channel, voiced: Voiced) {
        match voiced {
            Voiced::Began {
                voice,
                continues,
                source,
                targets,
                at,
            } => {
                let before = self
                    .0
                    .iter()
                    .rfind(|known| known.channel == channel && Some(known.id) == continues);
                let turn = shared.next_turn();
                let place = before.map_or(turn, |before| before.place);
                self.0.retain(|known| {
                    known.channel != channel || !known.over || Some(known.id) == continues
                });
                self.0.push(Voice {
                    id: voice,
                    channel,
                    turn,
                    place,
                    language: source,
                    targets,
                    source: Arc::default(),
                    translations: Arc::default(),
                    started: at,
                    shown: false,
                    over: false,
                });
            }
            Voiced::Text {
                voice,
                source,
                translations,
                ..
            } => {
                if let Some(known) = self.open(channel, voice) {
                    known.source = source;
                    known.translations = translations;
                    if known.says_something() {
                        known.shown = true;
                        shared.tell(Effect::Turn(known.turn(TurnPhase::Open)));
                    }
                }
            }
            Voiced::Ended { voice, end, .. } => {
                let Some(known) = self.open(channel, voice) else {
                    return;
                };
                known.over = true;
                if end == VoiceEnd::Complete && known.says_something() {
                    shared.tell(Effect::Turn(known.turn(TurnPhase::Complete)));
                } else if known.shown {
                    shared.tell(Effect::Withdrawn(known.turn));
                }
            }
        }
    }

    pub fn stopped(&mut self, shared: &mut Shared, stopped: impl Fn(Channel) -> bool) {
        self.0.retain(|known| {
            if !stopped(known.channel) {
                return true;
            }
            if known.shown && !known.over {
                shared.tell(Effect::Withdrawn(known.turn));
            }
            false
        });
    }

    fn open(&mut self, channel: Channel, voice: VoiceId) -> Option<&mut Voice> {
        self.0
            .iter_mut()
            .find(|known| known.channel == channel && known.id == voice && !known.over)
    }
}

impl Voice {
    fn says_something(&self) -> bool {
        let mut texts = self.translations.iter().chain([&self.source]);
        texts.any(|text| !trimmed(text).is_empty())
    }

    fn turn(&self, phase: TurnPhase) -> Arc<Turn> {
        let translated = |index: usize| {
            self.translations
                .get(index)
                .filter(|text| !trimmed(text).is_empty())
        };
        let missing = if phase == TurnPhase::Open {
            TargetState::Pending
        } else {
            TargetState::Failed
        };
        let targets = self
            .targets
            .iter()
            .enumerate()
            .map(|(index, language)| Target {
                language: language.clone(),
                state: translated(index)
                    .map_or(missing.clone(), |text| TargetState::Ready(text.clone())),
            });
        Arc::new(Turn {
            id: self.turn,
            place: self.place,
            after: None,
            channel: self.channel,
            origin: Origin::Direct,
            source: Text {
                text: self.source.clone(),
                language: self.language.clone(),
            },
            heard: Arc::default(),
            targets: targets.collect(),
            phase,
            started: self.started,
        })
    }
}
