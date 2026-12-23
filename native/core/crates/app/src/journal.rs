use std::collections::HashMap;

use puripuly_base::{Channel, TargetState, Turn, TurnId, TurnPhase};
use puripuly_catalog::turn_identity;
use puripuly_conversation::Request;
use puripuly_host::{ConversationLine, Log, Spoken};
use puripuly_settings::language_info;

pub struct Journal {
    log: Log,
    open: HashMap<TurnId, Told>,
}

#[derive(Default)]
struct Told {
    context: bool,
    source: bool,
    targets: Vec<usize>,
}

struct Ending(&'static str, Option<&'static str>);

impl Journal {
    pub fn new(log: Log) -> Self {
        Self {
            log,
            open: HashMap::new(),
        }
    }

    pub fn asked(&mut self, request: &Request) {
        let told = self.open.entry(request.turn).or_default();
        if std::mem::replace(&mut told.context, true) {
            return;
        }
        let texts = request.context.iter().map(|entry| &*entry.source.text);
        self.log
            .request_context(&turn_identity(request.turn), texts);
    }

    pub fn moved(&mut self, turn: &Turn) {
        if turn.phase == TurnPhase::Open {
            return;
        }
        let mut told = self.open.remove(&turn.id).unwrap_or_default();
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
            self.open.insert(turn.id, told);
        } else if !told.source {
            let unasked = ending(&TargetState::SourceOnly, turn.phase);
            self.source(turn, &mut told, unasked);
        }
    }

    pub fn withdrawn(&mut self, turn: TurnId) {
        self.open.remove(&turn);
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
