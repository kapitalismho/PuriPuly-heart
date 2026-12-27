use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::Duration;

use puripuly_base::speech::{
    Arrival, BLOCK, Heard, Interruption, Position, SegmentId, SoundSource,
};
use puripuly_base::{Channel, Clock, Failure, Time};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::watch;

use crate::hearing::{Hearing, Judge, Level, Numbers};
use crate::held::{Direct, Held};
use crate::mute::Mute;
use crate::settings::Settings;
use crate::silero::Silero;
use crate::smart_turn::SmartTurn;

const LOOK_MS: u64 = 50;
const GAP_MS: u64 = 200;
const QUIET_MS: u64 = 10_000;

#[derive(Debug)]
pub struct Timeline {
    channel: Channel,
    numbers: Numbers,
    clock: Clock,
    reached: Arc<AtomicU64>,
}

pub struct Setup {
    pub source: Box<dyn SoundSource>,
    pub settings: Settings,
    pub mute: Mute,
    pub silero: Silero,
    pub smart_turn: Option<SmartTurn>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Presence {
    #[default]
    Awaited,
    Arriving,
    Missing {
        since: Time,
    },
    Ended(Option<Failure>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EarState {
    pub presence: Presence,
    pub muted: bool,
    pub segment: Option<SegmentId>,
}

enum Request {
    Change(Settings),
    Mute(Mute),
    Share(bool),
    Direct(Direct),
}

pub struct Ear {
    requests: Sender<Request>,
    state: watch::Receiver<EarState>,
    level: watch::Receiver<Level>,
}

impl Ear {
    pub fn change(&self, settings: Settings) {
        let _ = self.requests.send(Request::Change(settings));
    }

    pub fn mute(&self, mute: Mute) {
        let _ = self.requests.send(Request::Mute(mute));
    }

    pub fn share_segments(&self, shared: bool) {
        let _ = self.requests.send(Request::Share(shared));
    }

    pub fn direct(&self, direct: Direct) {
        let _ = self.requests.send(Request::Direct(direct));
    }

    pub fn state(&self) -> watch::Receiver<EarState> {
        self.state.clone()
    }

    pub fn level(&self) -> watch::Receiver<Level> {
        self.level.clone()
    }

    pub async fn stop(self) {
        let mut state = self.state.clone();
        drop(self);
        while state.changed().await.is_ok() {}
    }
}

impl Timeline {
    pub fn new(channel: Channel, numbers: Numbers, clock: Clock) -> Self {
        Self {
            channel,
            numbers,
            clock,
            reached: Arc::default(),
        }
    }

    pub fn listen(&self, setup: Setup) -> std::io::Result<(Ear, UnboundedReceiver<Heard>)> {
        let (requests, inbox) = mpsc::channel();
        let (heard, outbox) = unbounded_channel();
        let (state, watching) = watch::channel(EarState::default());
        let (level, levels) = watch::channel(Level::default());
        let hearing = Hearing::new(
            self.channel,
            setup.settings,
            setup.mute,
            setup.silero,
            Judge::beside(setup.smart_turn),
            self.numbers.clone(),
        );
        let listener = Listener {
            name: match self.channel {
                Channel::Own => "self",
                Channel::Peer => "peer",
            },
            clock: self.clock,
            source: setup.source,
            from: self.resume(),
            reached: self.reached.clone(),
            hearing,
            held: Held::default(),
            requests: inbox,
            heard,
            state,
            level,
            presence: Presence::Awaited,
            last_sound: self.clock.now(),
        };
        thread::Builder::new()
            .name(format!("ear-{}", listener.name))
            .spawn(move || listener.run())?;
        let ear = Ear {
            requests,
            state: watching,
            level: levels,
        };
        Ok((ear, outbox))
    }

    fn resume(&self) -> Position {
        match self.reached.load(Ordering::Acquire) {
            0 => Position(0),
            reached => Position(reached + BLOCK as u64),
        }
    }
}

struct Listener {
    name: &'static str,
    clock: Clock,
    source: Box<dyn SoundSource>,
    from: Position,
    reached: Arc<AtomicU64>,
    hearing: Hearing,
    held: Held,
    requests: Receiver<Request>,
    heard: UnboundedSender<Heard>,
    state: watch::Sender<EarState>,
    level: watch::Sender<Level>,
    presence: Presence,
    last_sound: Time,
}

struct Stopped;

impl Listener {
    fn run(mut self) {
        let result = self.hear_everything();
        drop(self.source);
        let failure = result.err();
        if let Some(failure) = &failure {
            log::warn!("[Capture] ended channel={} {failure}", self.name);
        }
        self.state.send_replace(EarState {
            presence: Presence::Ended(failure),
            muted: false,
            segment: None,
        });
    }

    fn hear_everything(&mut self) -> Result<(), Failure> {
        let heard = self.heard.clone();
        let mut out = |event| {
            let _ = heard.send(event);
        };
        if self.from > Position(0) {
            out(Heard::Interrupted(Interruption::Lost { samples: None }));
        }
        let ended = loop {
            match self.follow_requests(&mut out) {
                Ok(Ok(())) => {}
                Ok(Err(failure)) => break Some(failure),
                Err(Stopped) => break None,
            }
            let within = self.hearing.next_wake().map_or(LOOK_MS, |wake| {
                let wake = wake.max(self.last_sound.after(GAP_MS));
                wake.since(self.clock.now()).min(LOOK_MS)
            });
            let arrival = self.source.next(Duration::from_millis(within));
            let now = self.clock.now();
            match arrival {
                Arrival::Sound(mut piece) => {
                    self.arrived(now);
                    piece.at.0 += self.from.0;
                    let end = piece.at.0 + piece.samples.len() as u64;
                    self.reached.fetch_max(end, Ordering::AcqRel);
                    if self.held.direct() {
                        self.held.keep(piece);
                    } else if let Some(piece) = self.held.after_cut(piece)
                        && let Err(failure) = self.hearing.piece(&piece, &mut out)
                    {
                        break Some(failure);
                    }
                    if self.hearing.measured() || self.held.direct() {
                        self.level.send_replace(self.hearing.level());
                    }
                }
                Arrival::Interrupted(interruption) => {
                    self.held.forget_sound();
                    self.hearing.interrupted(now, interruption, &mut out);
                }
                Arrival::Nothing if now >= self.last_sound.after(GAP_MS) => {
                    self.hearing.wait(now, &mut out);
                }
                Arrival::Nothing => {}
                Arrival::Ended(failure) => break failure,
            }
            self.publish(now);
        };
        let now = self.clock.now();
        match ended {
            None => self.hearing.end(now, &mut out),
            Some(failure) => {
                let lost = Interruption::Lost { samples: None };
                self.hearing.interrupted(now, lost, &mut out);
                Err(failure)
            }
        }
    }

    fn follow_requests(
        &mut self,
        out: &mut dyn FnMut(Heard),
    ) -> Result<Result<(), Failure>, Stopped> {
        loop {
            match self.requests.try_recv() {
                Ok(Request::Change(settings)) => self.hearing.change(settings),
                Ok(Request::Mute(mute)) => self.hearing.mute(mute),
                Ok(Request::Share(shared)) => self.hearing.share(shared),
                Ok(Request::Direct(direct)) => {
                    if let Err(failure) = self.route(direct, out) {
                        return Ok(Err(failure));
                    }
                }
                Err(TryRecvError::Empty) => return Ok(Ok(())),
                Err(TryRecvError::Disconnected) => return Err(Stopped),
            }
        }
    }

    fn route(&mut self, direct: Direct, out: &mut dyn FnMut(Heard)) -> Result<(), Failure> {
        if self.held.tell(direct) {
            self.hearing.break_off(self.clock.now(), out);
        }
        while !self.held.direct()
            && let Some(selected) = self.held.take()
        {
            if selected.inside_speech {
                self.hearing.pass_speech();
            }
            self.hearing.piece(&selected.piece, out)?;
        }
        Ok(())
    }

    fn arrived(&mut self, now: Time) {
        if let Presence::Missing { .. } = self.presence {
            log::info!(
                "[Capture] progress channel={} state=frames_resumed",
                self.name
            );
        }
        self.presence = Presence::Arriving;
        self.last_sound = now;
    }

    fn publish(&mut self, now: Time) {
        let waited = now.since(self.last_sound);
        if waited >= QUIET_MS && !matches!(self.presence, Presence::Missing { .. }) {
            log::info!(
                "[Capture] progress channel={} state=no_frames wait_ms={waited}",
                self.name
            );
            self.presence = Presence::Missing {
                since: self.last_sound,
            };
        }
        let state = EarState {
            presence: self.presence.clone(),
            muted: self.hearing.muted(),
            segment: self.hearing.open(),
        };
        self.state.send_if_modified(|shown| {
            let changed = *shown != state;
            if changed {
                *shown = state;
            }
            changed
        });
    }
}
