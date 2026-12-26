use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Clock, Time};
use puripuly_listening::Switch;
use puripuly_speech::Mute;

const MUTES_AFTER_MS: u64 = 400;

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
    closes_from: Time,
}

impl MuteSync {
    pub fn new(talk: Switch, follows: bool, clock: Clock) -> Self {
        let known = Known {
            follows,
            receives: false,
            muted: None,
            since: clock.now(),
            closes_from: Time::ZERO,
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
        let now = self.clock.now();
        self.change(|known| known.told(now, muted));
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
    fn told(&mut self, now: Time, muted: Option<bool>) {
        self.closes_from = if self.mute().closes(now, false) {
            now
        } else {
            now.after(MUTES_AFTER_MS)
        };
        self.muted = muted;
    }

    fn mute(&self) -> Mute {
        match self.muted {
            _ if !self.follows || !self.receives => Mute::Open,
            Some(true) => Mute::Muted {
                from: self.closes_from,
            },
            Some(false) => Mute::Open,
            None => Mute::Unknown { since: self.since },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(muted: Option<bool>) -> Known {
        Known {
            follows: true,
            receives: true,
            muted,
            since: Time(5_000),
            closes_from: Time::ZERO,
        }
    }

    fn closed(known: &Known, at: u64) -> [bool; 2] {
        [false, true].map(|direct| known.mute().closes(Time(at), direct))
    }

    #[test]
    fn a_mute_lets_the_last_word_through_except_for_direct_voice() {
        let mut known = known(Some(false));
        known.told(Time(10_000), Some(true));
        assert_eq!(closed(&known, 10_000), [false, true]);
        assert_eq!(closed(&known, 10_399), [false, true]);
        assert_eq!(closed(&known, 10_400), [true, true]);
        known.told(Time(10_500), Some(false));
        assert_eq!(closed(&known, 10_500), [false, false]);
        known.told(Time(11_000), Some(true));
        known.told(Time(11_100), Some(false));
        assert_eq!(closed(&known, 11_500), [false, false]);
    }

    #[test]
    fn a_microphone_that_is_still_closed_does_not_open_for_a_mute() {
        let mut known = known(None);
        assert_eq!(closed(&known, 5_200), [true, true]);
        known.told(Time(5_200), Some(true));
        assert_eq!(closed(&known, 5_200), [true, true]);
    }
}
