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
        greeting.due = state.wanted && (greeting.due || !greeting.wanted);
        greeting.wanted = state.wanted;
        let settled = matches!(state.phase, Phase::On | Phase::Failed);
        if channel == Channel::Peer && settled && std::mem::take(&mut greeting.due) {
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
