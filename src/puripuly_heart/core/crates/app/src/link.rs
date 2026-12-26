use std::sync::Arc;

use puripuly_base::{Channel, Clock};
use puripuly_control::runtime::Notice;
use puripuly_conversation::{Event, Originals};
use puripuly_link::{Link, Listening, Program, Report, Setup};
use puripuly_listening::{Phase, State, Switch};
use puripuly_scene::Sight;
use puripuly_settings::VoiceRoute;
use puripuly_speech::Direct;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::hearing::tell_changes;
use crate::surroundings::Scene;
use crate::turns::Turns;

#[derive(Clone)]
pub struct DirectLink {
    pub link: Link,
    listening: Arc<watch::Sender<Listening>>,
}

pub struct Parties {
    pub talk: Switch,
    pub listen: Switch,
    pub turns: Turns,
    pub scene: Option<Arc<Scene>>,
}

impl DirectLink {
    pub fn start(clock: Clock) -> (Self, UnboundedReceiver<Report>) {
        let program = Program::from_environment();
        let (link, reports) = puripuly_link::start(Setup {
            clock,
            program,
            addresses: puripuly_link::addresses,
        });
        let listening = Arc::new(watch::channel(Listening::default()).0);
        (Self { link, listening }, reports)
    }

    pub fn captures(&self, channel: Channel, state: &State) {
        let live = VoiceRoute::GeminiLiveTranslate.as_str();
        let recognizer = state.provider.as_ref().filter(|used| &***used != live);
        let recognizer = recognizer.filter(|_| state.phase == Phase::On);
        match channel {
            Channel::Own => self.link.talk(recognizer.cloned()),
            Channel::Peer => self.listens(|listening| Listening {
                wanted: state.wanted,
                running: recognizer.is_some(),
                failed: state.phase == Phase::Failed,
                ..listening
            }),
        }
    }

    pub fn originals(&self, originals: Originals) {
        self.listens(|listening| Listening {
            full: originals.full,
            busy: originals.busy,
            ..listening
        });
    }

    pub fn sees(&self, sight: Sight) {
        self.link.room(sight.room, sight.vrchat_required);
    }

    fn listens(&self, change: impl FnOnce(Listening) -> Listening) {
        self.listening.send_if_modified(|known| {
            let now = change(*known);
            let moved = now != *known;
            if moved {
                *known = now;
                self.link.listening(now);
            }
            moved
        });
    }

    pub async fn carry_out(
        self,
        mut reports: UnboundedReceiver<Report>,
        parties: Parties,
        notices: UnboundedSender<Notice>,
    ) {
        let Parties {
            talk,
            listen,
            turns,
            scene,
        } = parties;
        tell_changes(self.link.watch(), notices.clone(), |_| Notice::LinkMoved);
        while let Some(report) = reports.recv().await {
            match report {
                Report::FollowRoom(on) => {
                    if on {
                        self.link.room(None, true);
                    }
                    if let Some(scene) = &scene {
                        scene.follow_room(on);
                    }
                }
                Report::FreshSince(since) => talk.fresh_since(since),
                Report::ShareSegments(shared) => talk.share_segments(shared),
                Report::Direct(direct) => {
                    listen.direct(Direct::Route(direct));
                    turns.happened(Event::Direct(direct));
                }
                Report::RoomLeft(at) => {
                    listen.direct(Direct::RoomLeft(at));
                    turns.happened(Event::RoomLeft);
                }
                Report::Original(original) => {
                    listen.direct(Direct::Received {
                        until: original.spoken_to,
                        estimated: original.estimated,
                    });
                    turns.happened(Event::Original(original));
                }
                Report::Reserved(colors) => turns.happened(Event::Reserved(colors)),
                Report::Speech(speech) => {
                    if notices.send(Notice::LinkSpeech(speech)).is_err() {
                        return;
                    }
                }
            }
        }
    }
}
