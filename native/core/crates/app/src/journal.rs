use std::collections::HashMap;

use puripuly_base::{Channel, TargetState, Turn, TurnId, TurnPhase};
use puripuly_catalog::turn_identity;
use puripuly_conversation::{Request, Ticket};
use puripuly_host::{ConversationLine, Log, Spoken};
use puripuly_settings::language_info;

pub struct Journal {
    log: Log,
    open: Open,
}

#[derive(Default)]
struct Open(HashMap<TurnId, Told>);

#[derive(Default)]
struct Told {
    asking: Vec<Ticket>,
    asked: bool,
    closed: bool,
    source: bool,
    targets: Vec<usize>,
}

struct Ending(&'static str, Option<&'static str>);

impl Journal {
    pub fn new(log: Log) -> Self {
        Self {
            log,
            open: Open::default(),
        }
    }

    pub fn asked(&mut self, request: &Request) {
        if !self.open.asked(request.turn, request.ticket) {
            return;
        }
        let texts = request.context.iter().map(|entry| &*entry.source.text);
        self.log
            .request_context(&turn_identity(request.turn), texts);
    }

    pub fn ended(&mut self, ticket: Ticket) {
        self.open.ended(ticket);
    }

    pub fn moved(&mut self, turn: &Turn) {
        if turn.phase == TurnPhase::Open {
            return;
        }
        let mut told = self.open.0.remove(&turn.id).unwrap_or_default();
        for (index, target) in turn.targets.iter().enumerate() {
            if target.state == TargetState::Pending || told.targets.contains(&index) {
                continue;
            }
            told.targets.push(index);
            match &target.state {
                TargetState::Ready(text) => {
                    if !told.source {
                        self.source(turn, &mut told, None);
                    }
                    let spoken = Spoken::Translation {
                        language: name(&target.language),
                        text,
                    };
                    self.write(turn, spoken, None);
                }
                state => self.source(turn, &mut told, ending(state, turn.phase)),
            }
        }
        if !turn.settled() {
            told.closed = true;
            self.open.0.insert(turn.id, told);
        } else if !told.source {
            let unasked = ending(&TargetState::SourceOnly, turn.phase);
            self.source(turn, &mut told, unasked);
        }
    }

    pub fn withdrawn(&mut self, turn: TurnId) {
        self.open.0.remove(&turn);
    }

    fn source(&self, turn: &Turn, told: &mut Told, ending: Option<Ending>) {
        let text = (!told.source).then_some(&*turn.source.text);
        told.source = true;
        let spoken = Spoken::Original {
            language: name(&turn.source.language),
            text,
        };
        self.write(turn, spoken, ending);
    }

    fn write(&self, turn: &Turn, spoken: Spoken<'_>, ending: Option<Ending>) {
        let origin = match (turn.typed(), turn.channel) {
            (true, _) => "Manual",
            (false, Channel::Own) => "Mic",
            (false, Channel::Peer) => "Listen",
        };
        self.log.conversation(&ConversationLine {
            channel: turn.channel,
            origin,
            spoken,
            outcome: ending.as_ref().map(|ending| ending.0),
            cause: ending.and_then(|ending| ending.1),
        });
    }
}

impl Open {
    fn asked(&mut self, turn: TurnId, ticket: Ticket) -> bool {
        let told = self.0.entry(turn).or_default();
        told.asking.push(ticket);
        !std::mem::replace(&mut told.asked, true)
    }

    fn ended(&mut self, ticket: Ticket) {
        self.0.retain(|_, told| {
            let before = told.asking.len();
            told.asking.retain(|asked| *asked != ticket);
            told.asking.len() == before || told.closed || !told.asking.is_empty()
        });
    }
}

fn ending(state: &TargetState, phase: TurnPhase) -> Option<Ending> {
    match (state, phase) {
        (TargetState::Pending | TargetState::Ready(_), _) => None,
        (TargetState::Cancelled, _) | (_, TurnPhase::Cancelled) => Some(Ending("cancelled", None)),
        (TargetState::Expired, _) | (_, TurnPhase::Expired) => {
            Some(Ending("expired", Some("translation_timeout")))
        }
        (TargetState::Failed, _) => Some(Ending("failed", Some("provider_error"))),
        (TargetState::SourceOnly, TurnPhase::Failed) => {
            Some(Ending("overloaded", Some("translation_overload")))
        }
        (TargetState::SourceOnly, _) => Some(Ending("source_only", None)),
    }
}

fn name(code: &str) -> &str {
    language_info(code).map_or(code, |language| language.name)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use puripuly_base::Time;
    use puripuly_conversation::{Conversation, Effect, Event, Limits, Service, TypedLine};
    use puripuly_settings::Settings;

    use super::*;
    use crate::convert;

    #[test]
    fn a_line_that_never_appears_is_forgotten_with_its_last_request() {
        let settings = Arc::new(convert::speaking(&Settings::default(), true));
        let mut conversation = Conversation::new(settings, Limits::default());
        let service = Service {
            insists: false,
            slots: None,
        };
        let mut ask = |event| {
            let effects = conversation.on_event(Time::ZERO, event);
            effects.into_iter().find_map(|effect| match effect {
                Effect::Translate(request) => Some(request.ticket),
                _ => None,
            })
        };
        ask(Event::ServiceReplaced(Some(service)));
        let [first, second] = ["one", "two"].map(|text| {
            let line = TypedLine::new(text).expect("text");
            ask(Event::Typed(line)).expect("a request")
        });
        let mut open = Open::default();
        assert!(open.asked(TurnId(1), first));
        assert!(!open.asked(TurnId(1), second));
        open.ended(first);
        assert_eq!(open.0.len(), 1);
        open.ended(second);
        assert_eq!(open.0.len(), 0);
    }
}
