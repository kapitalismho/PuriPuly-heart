use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_base::{Clock, Failure};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinHandle;
use tokio::time::sleep_until;

use super::audience::{Audience, Hold};
use super::choice::{Choice, Way};
use super::listing::{Found, Listing};
use super::opener::{Attempt, Call, Effect, Ending, Event, Opener, STALLED, Stage};
use super::report;
use super::stream::{Caller, News, Reading};
use super::system::Microphones;
use crate::Format;
use crate::listener::{Listener, Outlet, WAITING_PIECES, outlet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    Talk,
    Command,
    Level,
    Check,
}

pub struct Setup {
    pub choice: Choice,
    pub clock: Clock,
    pub microphones: Arc<dyn Microphones>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub stage: Stage,
    pub device: Option<Found>,
    pub way: Option<Way>,
    pub format: Option<Format>,
    pub fallback: bool,
    pub only_zeros: bool,
    pub attempts: Vec<Attempt>,
    pub failure: Option<Arc<Failure>>,
}

type Opened = oneshot::Sender<Result<(), Arc<Failure>>>;

struct Opening {
    purpose: Purpose,
    opened: Opened,
}

enum Request {
    Choose(Choice),
    Join {
        number: u64,
        purpose: Purpose,
        outlet: Outlet,
        opened: Option<Opened>,
    },
    Leave(u64),
    DevicesChanged,
    Released(oneshot::Sender<()>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Microphone {
    requests: UnboundedSender<Request>,
    numbers: Arc<std::sync::atomic::AtomicU64>,
    state: watch::Receiver<State>,
    devices: watch::Receiver<Arc<Listing>>,
    audience: Audience,
    clock: Clock,
    microphones: Arc<dyn Microphones>,
}

impl Microphone {
    pub fn start(setup: Setup) -> Self {
        let (requests, inbox) = mpsc::unbounded_channel();
        let (state, watched_state) = watch::channel(State::default());
        let (devices, watched_devices) = watch::channel(Arc::default());
        let audience = Audience::default();
        let (news_sender, news) = mpsc::unbounded_channel();
        let owner = Owner {
            opener: Opener::default(),
            choice: setup.choice,
            caller: Caller {
                microphones: setup.microphones.clone(),
                clock: setup.clock,
                news: news_sender,
            },
            audience: audience.clone(),
            news,
            calls: 0,
            reading: None,
            away: BTreeMap::new(),
            ending: None,
            looking: None,
            opening: Vec::new(),
            state,
            devices,
            releasing: Vec::new(),
            closing: Vec::new(),
        };
        tokio::spawn(owner.run(inbox, requests.downgrade()));
        Self {
            requests,
            numbers: Arc::default(),
            state: watched_state,
            devices: watched_devices,
            audience,
            clock: setup.clock,
            microphones: setup.microphones,
        }
    }

    pub fn trial(&self, choice: Choice) -> Self {
        Self::start(Setup {
            choice,
            clock: self.clock,
            microphones: self.microphones.clone(),
        })
    }

    pub fn choose(&self, choice: Choice) {
        self.ask(Request::Choose(choice));
    }

    pub async fn open(&self, purpose: Purpose) -> Result<Listener, Arc<Failure>> {
        let (opened, answer) = oneshot::channel();
        let listener = self.join(purpose, Some(opened));
        match answer.await {
            Ok(Err(failure)) => Err(failure),
            Ok(Ok(())) | Err(_) => Ok(listener),
        }
    }

    pub fn listen(&self, purpose: Purpose) -> Listener {
        self.join(purpose, None)
    }

    pub fn hold(&self) -> Hold {
        self.audience.hold()
    }

    pub fn state(&self) -> State {
        self.state.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<State> {
        self.state.clone()
    }

    pub fn devices(&self) -> watch::Receiver<Arc<Listing>> {
        self.devices.clone()
    }

    pub fn level(&self) -> f32 {
        self.audience.level()
    }

    pub async fn released(&self) {
        let (released, answer) = oneshot::channel();
        self.ask(Request::Released(released));
        let _ = answer.await;
    }

    pub async fn close(&self) {
        let (closed, answer) = oneshot::channel();
        self.ask(Request::Close(closed));
        let _ = answer.await;
    }

    fn join(&self, purpose: Purpose, opened: Option<Opened>) -> Listener {
        let number = self
            .numbers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (outlet, listener) = outlet(WAITING_PIECES);
        self.ask(Request::Join {
            number,
            purpose,
            outlet,
            opened,
        });
        let requests = self.requests.clone();
        listener.leaving(move || {
            let _ = requests.send(Request::Leave(number));
        })
    }

    fn ask(&self, request: Request) {
        let _ = self.requests.send(request);
    }
}

struct Owner {
    opener: Opener,
    choice: Choice,
    caller: Caller,
    audience: Audience,
    news: UnboundedReceiver<News>,
    calls: u64,
    reading: Option<Reading>,
    away: BTreeMap<u64, Call>,
    ending: Option<Ending>,
    looking: Option<JoinHandle<Result<Listing, u32>>>,
    opening: Vec<Opening>,
    state: watch::Sender<State>,
    devices: watch::Sender<Arc<Listing>>,
    releasing: Vec<oneshot::Sender<()>>,
    closing: Vec<oneshot::Sender<()>>,
}

async fn or_never<T>(waiting: Option<impl Future<Output = T>>) -> T {
    match waiting {
        Some(waiting) => waiting.await,
        None => std::future::pending().await,
    }
}

impl Owner {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        requests: mpsc::WeakUnboundedSender<Request>,
    ) {
        let _watching = self
            .caller
            .microphones
            .watch(Box::new(move || {
                if let Some(requests) = requests.upgrade() {
                    let _ = requests.send(Request::DevicesChanged);
                }
            }))
            .inspect_err(|code| {
                log::warn!("[Capture] microphone_changes_unknown code={code:#010x}");
            });
        self.apply(Event::DevicesChanged);
        loop {
            let wake = self
                .opener
                .next_wake()
                .map(|at| self.caller.clock.instant(at));
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(request) => self.answer(request),
                    None => return,
                },
                Some(news) = self.news.recv() => self.hear(news),
                listing = or_never(self.looking.as_mut()) => {
                    self.looking = None;
                    self.looked(listing.unwrap_or(Err(0)));
                }
                () = or_never(wake.map(|wake| sleep_until(wake.into()))) => {
                    self.apply(Event::Tick);
                }
            }
            if !self.releasing.is_empty()
                && (self.opener.released() || self.opener.status().stage == Stage::Failed)
            {
                for released in self.releasing.drain(..) {
                    let _ = released.send(());
                }
            }
            if !self.closing.is_empty() && self.opener.released() {
                for closed in self.closing {
                    let _ = closed.send(());
                }
                return;
            }
        }
    }

    fn answer(&mut self, request: Request) {
        match request {
            Request::Choose(choice) => {
                self.choice = choice;
                self.want();
            }
            Request::Join {
                number,
                purpose,
                outlet,
                opened,
            } => {
                if !self.closing.is_empty() {
                    return;
                }
                self.audience.join(number, purpose, outlet);
                self.opening
                    .extend(opened.map(|opened| Opening { purpose, opened }));
                self.want();
                self.tell_opened();
            }
            Request::Leave(number) => {
                self.audience.leave(number);
                self.want();
            }
            Request::DevicesChanged => self.apply(Event::DevicesChanged),
            Request::Released(released) => self.releasing.push(released),
            Request::Close(closed) => {
                self.closing.push(closed);
                self.audience.end(None);
                self.want();
            }
        }
    }

    fn want(&mut self) {
        let choice = (!self.audience.is_empty()).then(|| self.choice.clone());
        self.apply(Event::Wanted(choice));
    }

    fn hear(&mut self, news: News) {
        let News { number, event } = news;
        let current = self
            .reading
            .as_ref()
            .is_some_and(|reading| reading.number == number);
        match event {
            Event::Returned { .. } if self.away.remove(&number).is_some() => self.apply(event),
            Event::Ended(_) if !current => {
                if let Some(call) = self.away.remove(&number) {
                    self.apply(Event::Returned { call, works: false });
                }
            }
            _ if !current => {}
            Event::Broke(ending) => {
                self.ending = Some(ending);
                self.apply(event);
            }
            Event::Ended(ending) => {
                self.audience.revoke();
                self.reading = None;
                self.ending = Some(ending);
                self.apply(event);
            }
            _ => self.apply(event),
        }
        self.ending = None;
    }

    fn numbered(&mut self) -> u64 {
        self.calls += 1;
        self.calls
    }

    fn give_up_opening(&mut self, more: bool) {
        let mut given_up = self
            .opening
            .extract_if(.., |opening| !more || opening.purpose == Purpose::Command)
            .peekable();
        if given_up.peek().is_none() {
            return;
        }
        let failure = Arc::new(report::failure(&self.choice, &self.opener.status()));
        for opening in given_up {
            let _ = opening.opened.send(Err(failure.clone()));
        }
    }

    fn looked(&mut self, listing: Result<Listing, u32>) {
        let listing = match listing {
            Ok(listing) => Some(listing),
            Err(code) => {
                log::warn!("[Capture] microphones_unknown code={code:#010x}");
                None
            }
        };
        if let Some(listing) = &listing {
            self.devices.send_if_modified(|shown| {
                let changed = **shown != *listing;
                if changed {
                    *shown = Arc::new(listing.clone());
                }
                changed
            });
        }
        self.apply(Event::Listed(listing));
    }

    fn apply(&mut self, event: Event) {
        let now = self.caller.clock.now();
        let heard_until = self.reading.as_ref().and_then(Reading::heard_until);
        let mut effects = heard_until.map_or_else(Vec::new, |at| {
            self.opener.on_event(now, Event::HeardUntil(at))
        });
        effects.extend(self.opener.on_event(now, event));
        let mut failure = None;
        for effect in effects {
            match effect {
                Effect::Look => {
                    let microphones = self.caller.microphones.clone();
                    self.looking = Some(tokio::task::spawn_blocking(move || microphones.list()));
                }
                Effect::Open { device, way } => {
                    let number = self.numbered();
                    let entrance = self.audience.admit(number);
                    self.reading = Some(self.caller.read(number, device, way, entrance));
                }
                Effect::Probe { device, way } => {
                    let number = self.numbered();
                    self.away.insert(number, Call::new(&device, way));
                    self.caller.probe(number, device, way);
                }
                Effect::Close => {
                    self.audience.revoke();
                    if let Some(reading) = &self.reading {
                        reading.close();
                    }
                }
                Effect::Abandon => {
                    if let Some(reading) = self.reading.take() {
                        self.away.insert(reading.number, reading.call);
                    }
                }
                Effect::Forget(call) => self.away.retain(|_, away| *away != call),
                Effect::Stalled => self.ending = Some(STALLED),
                Effect::NothingOpened { more } => self.give_up_opening(more),
                Effect::Tried(attempt) => report::attempt(&attempt),
                Effect::OnlyZeros(only) => report::only_zeros(&self.opener.status(), only),
                Effect::Failed => {
                    failure = Some(Arc::new(report::failure(
                        &self.choice,
                        &self.opener.status(),
                    )));
                }
            }
        }
        self.publish(failure);
    }

    fn publish(&mut self, failure: Option<Arc<Failure>>) {
        let status = self.opener.status();
        let before = self.state.borrow().clone();
        if status.stage == Stage::Open && before.stage != Stage::Open {
            report::opened(&self.choice, &status);
        }
        if status.stage == Stage::Lost && before.stage == Stage::Open {
            report::lost(&before, self.ending.take());
        }
        let failure = failure.or(before
            .failure
            .clone()
            .filter(|_| matches!(status.stage, Stage::Failed | Stage::Off)));
        let state = State {
            stage: status.stage,
            device: status.device,
            way: status.way,
            format: status.format,
            fallback: status.fallback,
            only_zeros: status.only_zeros,
            attempts: status.attempts,
            failure: failure.clone(),
        };
        let changed = state != before;
        if changed {
            self.state.send_replace(state);
        }
        if status.stage == Stage::Failed && before.stage != Stage::Failed {
            if let Some(failure) = &failure {
                log::warn!(
                    "{failure} {}",
                    failure
                        .causes
                        .iter()
                        .map(|cause| format!("{:?}", cause.fields))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                for opening in self.opening.drain(..) {
                    let _ = opening.opened.send(Err(failure.clone()));
                }
            }
            self.audience.end(failure);
        }
        self.tell_opened();
    }

    fn tell_opened(&mut self) {
        if self.state.borrow().stage == Stage::Open {
            for opening in self.opening.drain(..) {
                let _ = opening.opened.send(Ok(()));
            }
        }
    }
}
