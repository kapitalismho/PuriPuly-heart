use std::sync::Arc;

use puripuly_base::{Channel, Clock, Time};
use puripuly_listening::{Phase, State};
use puripuly_settings::Settings;
use puripuly_vrchat::VrchatHandle;
use tokio::sync::watch;

const TALKS: &str = "PuriPuly ON!";
const TALKS_EVERY_MS: u64 = 300_000;
const LISTENS: &str = "Peer translation is on.\nAudio around me may be captured.";
const LISTENS_IN_RUSSIAN: &str = "Перевод собеседника включён.\nАудио вокруг может быть захвачено.";

pub struct Greetings {
    vrchat: VrchatHandle,
    settings: watch::Receiver<Arc<Settings>>,
    clock: Clock,
    talks: Greeting,
    listens: Greeting,
    said: Option<Time>,
}

#[derive(Default)]
struct Greeting {
    wanted: bool,
    due: bool,
}

impl Greeting {
    fn moved(&mut self, state: &State) {
        self.due = state.wanted && (self.due || !self.wanted);
        self.wanted = state.wanted;
    }

    fn is_said(&mut self, state: &State) -> bool {
        state.phase == Phase::On && std::mem::take(&mut self.due)
    }
}

impl Greetings {
    pub fn new(
        vrchat: VrchatHandle,
        settings: watch::Receiver<Arc<Settings>>,
        clock: Clock,
    ) -> Self {
        Self {
            vrchat,
            settings,
            clock,
            talks: Greeting::default(),
            listens: Greeting::default(),
            said: None,
        }
    }

    pub fn moved(&mut self, channel: Channel, state: &State) {
        let greeting = match channel {
            Channel::Own => &mut self.talks,
            Channel::Peer => &mut self.listens,
        };
        greeting.moved(state);
        if channel == Channel::Peer && greeting.is_said(state) {
            let text = match self.settings.borrow().intent.ui.locale.as_str() {
                "ru" => LISTENS_IN_RUSSIAN,
                _ => LISTENS,
            };
            self.vrchat.disclose(text);
        }
    }

    pub fn connected(&mut self, channel: Channel) {
        if channel != Channel::Own || !std::mem::take(&mut self.talks.due) {
            return;
        }
        let now = self.clock.now();
        let lately = |said: Time| now.since(said) < TALKS_EVERY_MS;
        if !self.settings.borrow().intent.osc.activation_notice_enabled
            || self.said.is_some_and(lately)
        {
            return;
        }
        self.said = Some(now);
        self.vrchat.announce(TALKS);
    }
}

#[cfg(test)]
mod tests {
    use puripuly_listening::Waiting;

    use super::*;

    fn says(greeting: &mut Greeting, wanted: bool, phase: Phase) -> bool {
        let state = State {
            wanted,
            phase,
            ..State::default()
        };
        greeting.moved(&state);
        greeting.is_said(&state)
    }

    #[test]
    fn others_are_told_once_and_only_when_they_are_really_heard() {
        let mut listens = Greeting::default();
        let starting = || Phase::Starting(Waiting::Sound);
        assert!(!says(&mut listens, true, starting()));
        assert!(!says(&mut listens, true, Phase::Failed));
        assert!(!says(&mut listens, true, starting()));
        assert!(says(&mut listens, true, Phase::On));
        assert!(!says(&mut listens, true, starting()));
        assert!(!says(&mut listens, true, Phase::On));
        assert!(!says(&mut listens, false, Phase::Off));
        assert!(!says(&mut listens, true, Phase::Failed));
        assert!(!says(&mut listens, false, Phase::Off));
        assert!(says(&mut listens, true, Phase::On));
    }
}
