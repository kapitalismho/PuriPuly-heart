use puripuly_base::{Channel, Origin, Time, Turn, TurnId, TurnPhase};
use puripuly_messages::OperationStatus;

use crate::app::Done;
use crate::machine::{Answer, Effect, Reply};

pub(crate) const LONGEST_MS: u64 = 60_000;

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
enum Talk {
    #[default]
    Kept,
    Asked(Option<Reply>),
    TurnedOn,
}

#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct Dictation {
    active: bool,
    base: String,
    started: Time,
    spoken: Vec<(TurnId, String)>,
    talk: Talk,
}

fn answer(reply: Reply, done: Done) -> Effect {
    Effect::Answer(reply, Answer::Done(done))
}

impl Dictation {
    pub fn active(&self) -> bool {
        self.active
    }

    pub fn until(&self) -> Option<Time> {
        self.active.then(|| self.started.after(LONGEST_MS))
    }

    pub fn text(&self) -> String {
        let spoken = self.spoken.iter().map(|(_, text)| text.as_str());
        let parts = std::iter::once(self.base.as_str()).chain(spoken);
        let parts: Vec<_> = parts.filter(|part| !part.is_empty()).collect();
        parts.join(" ")
    }

    pub fn start(&mut self, now: Time, reply: Reply, base: &str) -> Vec<Effect> {
        if self.active {
            return vec![answer(reply, Done::new(OperationStatus::Noop))];
        }
        self.active = true;
        self.base = base.trim().to_owned();
        self.started = now;
        self.spoken.clear();
        let asked = matches!(self.talk, Talk::Asked(_));
        self.talk = Talk::Asked(Some(reply));
        match asked {
            true => Vec::new(),
            false => vec![Effect::Talk(true)],
        }
    }

    pub fn stop(&mut self) -> Option<(String, Vec<Effect>)> {
        if !self.active {
            return None;
        }
        self.active = false;
        let effect = match &mut self.talk {
            Talk::Kept => None,
            Talk::Asked(reply) => reply.take().map(|reply| answer(reply, Done::applied())),
            Talk::TurnedOn => {
                self.talk = Talk::Kept;
                Some(Effect::Talk(false))
            }
        };
        Some((self.text(), effect.into_iter().collect()))
    }

    pub fn talking(&mut self, done: Done) -> Vec<Effect> {
        let Talk::Asked(reply) = std::mem::take(&mut self.talk) else {
            return Vec::new();
        };
        let on = match done.status {
            OperationStatus::Applied => true,
            OperationStatus::Noop => false,
            _ => {
                self.active &= reply.is_none();
                let told = reply.map(|reply| answer(reply, done));
                return told.into_iter().chain([Effect::Talk(false)]).collect();
            }
        };
        let told = reply.map(|reply| answer(reply, Done::applied()));
        let mut effects: Vec<_> = told.into_iter().collect();
        if on && self.active {
            self.talk = Talk::TurnedOn;
        } else if on {
            effects.push(Effect::Talk(false));
        }
        effects
    }

    pub fn heard(&mut self, turn: &Turn) {
        let ours = self.active
            && turn.channel == Channel::Own
            && turn.origin == Origin::Spoken
            && turn.started >= self.started
            && turn.phase != TurnPhase::Open;
        if !ours {
            return;
        }
        let text = turn.source.text.trim().to_owned();
        match self.spoken.iter_mut().find(|(id, _)| *id == turn.id) {
            Some((_, spoken)) => *spoken = text,
            None => self.spoken.push((turn.id, text)),
        }
    }
}
