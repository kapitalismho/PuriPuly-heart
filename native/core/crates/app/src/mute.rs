use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Clock, Time};
use puripuly_listening::Switch;
use puripuly_speech::Mute;

#[derive(Clone)]
pub struct MuteSync {
    known: Arc<Mutex<Known>>,
    talk: Switch,
    clock: Clock,
}

struct Known {
    follows: bool,
    receives: bool,
    muted: Option<bool>,
    since: Time,
}

impl MuteSync {
    pub fn new(talk: Switch, follows: bool, clock: Clock) -> Self {
        let known = Known {
            follows,
            receives: false,
            muted: None,
            since: clock.now(),
        };
        Self {
            known: Arc::new(Mutex::new(known)),
            talk,
            clock,
        }
    }

    pub fn follow(&self, follows: bool) {
        self.change(|known| known.follows = follows);
    }

    pub fn receive(&self, receives: bool) {
        self.change(|known| known.receives = receives);
    }

    pub fn muted(&self, muted: Option<bool>) {
        self.change(|known| known.muted = muted);
    }

    fn change(&self, change: impl FnOnce(&mut Known)) {
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let before = known.mute();
        change(&mut known);
        if known.mute() == before {
            return;
        }
        known.since = self.clock.now();
        self.talk.mute(known.mute());
    }
}

impl Known {
    fn mute(&self) -> Mute {
        match self.muted {
            _ if !self.follows || !self.receives => Mute::Open,
            Some(true) => Mute::Muted,
            Some(false) => Mute::Open,
            None => Mute::Unknown { since: self.since },
        }
    }
}
