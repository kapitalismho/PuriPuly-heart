use std::collections::VecDeque;
use std::future::pending;
use std::pin::Pin;
use std::sync::Arc;

use puripuly_audio::loopback::Captured;
use puripuly_audio::microphone::{Microphone, Purpose};
use puripuly_base::speech::{Heard, Recognized, SegmentId};
use puripuly_base::voice::Voiced;
use puripuly_base::{Channel, Clock, Failure};
use puripuly_direct::{Direct, Trouble as VoiceTrouble};
use puripuly_local::Local;
use puripuly_models::ModelsHandle;
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{self as recognition, Recognition, Stop};
use puripuly_services::FreeTier;
use puripuly_speech::{self as speech, Cutting, Ear, EarState, Level, Mute, Presence};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::{AbortHandle, spawn_blocking};
use tokio::time::sleep_until;

use crate::machine::{Effect, Event, Machine, Standing};
use crate::meter::{Meter, reading};
use crate::plan::{Description, Hearer, Plan, Service};
use crate::service::{free_tier, hand_keys, recognizer, service};
use crate::sound::{Ears, Opened};
use crate::state::{Phase, Reading, Reason, State, Trouble, Waiting};
use crate::{lines, sound};

#[derive(Clone)]
pub struct Tools {
    pub clock: Clock,
    pub models: ModelsHandle,
    pub local: Local,
    pub http: HttpClients,
    pub microphone: Microphone,
    pub ears: Ears,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum News {
    State(Channel, State),
    Recognized(Recognized),
    Voiced(Channel, Voiced),
    Connected(Channel),
    Stopped(Channel),
    Level(Channel, Reading),
    Captured(Captured),
    Failed(Channel, Arc<Failure>),
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Shown {
    state: State,
    changing: bool,
}

enum Request {
    Tell(Event, oneshot::Sender<()>),
    Mute(Mute),
    Measure(bool),
    EarlyUseful(bool),
    Holding(Vec<SegmentId>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Switch {
    requests: UnboundedSender<Request>,
    shown: watch::Receiver<Shown>,
}

impl Switch {
    pub fn start(channel: Channel, tools: Tools, news: UnboundedSender<News>) -> Self {
        let (requests, inbox) = mpsc::unbounded_channel();
        let (shown, watched) = watch::channel(Shown::default());
        let (recognition, recognized) = recognition::start(channel, tools.clock);
        let owner = Owner {
            channel,
            machine: Machine::new(channel),
            plan: None,
            events: VecDeque::new(),
            obtaining: None,
            opening: None,
            held: None,
            ear: None,
            mute: Mute::Open,
            standing: recognition.watch(),
            recognition,
            recognized,
            connected: false,
            silenced: 0,
            timeline: speech::Timeline::default(),
            free_tier: None,
            voice: None,
            measuring: false,
            meter: None,
            shown,
            news,
            tools,
        };
        tokio::spawn(owner.run(inbox));
        Self {
            requests,
            shown: watched,
        }
    }

    pub async fn set(&self, on: bool) -> State {
        self.tell(Event::Switch(on)).await;
        self.when(|shown| shown.state.settled()).await
    }

    pub async fn retry(&self) -> State {
        self.tell(Event::Retry).await;
        self.when(|shown| shown.state.settled()).await
    }

    pub async fn adopt(&self, plan: Plan) -> State {
        self.tell(Event::Planned(Arc::new(plan))).await;
        self.when(|shown| {
            let fetching = shown.state.phase == Phase::Starting(Waiting::Model);
            !shown.changing && (fetching || shown.state.settled())
        })
        .await
    }

    pub fn state(&self) -> State {
        self.shown.borrow().state.clone()
    }

    pub fn mute(&self, mute: Mute) {
        self.send(Request::Mute(mute));
    }

    pub fn measure(&self, on: bool) {
        self.send(Request::Measure(on));
    }

    pub fn early_useful(&self, early: bool) {
        self.send(Request::EarlyUseful(early));
    }

    pub fn holding(&self, segments: Vec<SegmentId>) {
        self.send(Request::Holding(segments));
    }

    pub async fn close(&self) {
        let (closed, done) = oneshot::channel();
        self.send(Request::Close(closed));
        let _ = done.await;
    }

    async fn tell(&self, event: Event) {
        let (done, taken) = oneshot::channel();
        self.send(Request::Tell(event, done));
        let _ = taken.await;
    }

    async fn when(&self, ready: impl FnMut(&Shown) -> bool) -> State {
        let mut shown = self.shown.clone();
        let settled = shown.wait_for(ready).await.map(|shown| shown.state.clone());
        settled.unwrap_or_else(|_| self.state())
    }

    fn send(&self, request: Request) {
        let _ = self.requests.send(request);
    }
}

type Running<T> = Option<Pin<Box<dyn Future<Output = Result<T, Arc<Failure>>> + Send>>>;

struct Hearing {
    ear: Option<Ear>,
    heard: Option<UnboundedReceiver<Heard>>,
    state: watch::Receiver<EarState>,
    level: watch::Receiver<Level>,
    captured: Option<watch::Receiver<Captured>>,
}

struct Voice {
    direct: Direct,
    voiced: UnboundedReceiver<Voiced>,
    troubles: watch::Receiver<Vec<VoiceTrouble>>,
}

struct Owner {
    channel: Channel,
    machine: Machine,
    plan: Option<Arc<Plan>>,
    events: VecDeque<Event>,
    obtaining: Running<()>,
    opening: Running<Box<Opened>>,
    held: Option<Box<Opened>>,
    ear: Option<Hearing>,
    mute: Mute,
    recognition: Recognition,
    recognized: UnboundedReceiver<Recognized>,
    standing: watch::Receiver<recognition::Status>,
    connected: bool,
    silenced: u64,
    timeline: speech::Timeline,
    free_tier: Option<(Box<Description>, Arc<FreeTier>)>,
    voice: Option<Voice>,
    measuring: bool,
    meter: Option<AbortHandle>,
    shown: watch::Sender<Shown>,
    news: UnboundedSender<News>,
    tools: Tools,
}

#[allow(clippy::large_enum_variant)]
enum Next {
    Request(Option<Request>),
    Obtained(Result<(), Arc<Failure>>),
    Opened(Result<Box<Opened>, Arc<Failure>>),
    Heard(Option<Heard>),
    Captured,
    Level(Level),
    Recognized(Recognized),
    Standing,
    Voiced(Option<Voiced>),
    Troubles,
    Wake,
}

async fn result<T>(running: &mut Running<T>) -> Result<T, Arc<Failure>> {
    match running {
        Some(running) => running.await,
        None => pending().await,
    }
}

async fn heard(
    heard: &mut Option<UnboundedReceiver<Heard>>,
    state: &mut watch::Receiver<EarState>,
) -> Option<Heard> {
    match heard {
        Some(heard) => heard.recv().await,
        None => {
            while state.changed().await.is_ok() {}
            None
        }
    }
}

async fn changed<T>(watched: Option<&mut watch::Receiver<T>>) {
    let gone = match watched {
        Some(watched) => watched.changed().await.is_err(),
        None => true,
    };
    if gone {
        pending::<()>().await;
    }
}

async fn from_ear(ear: &mut Option<Hearing>, measuring: bool) -> Next {
    let Some(ear) = ear else {
        return pending().await;
    };
    tokio::select! {
        heard = heard(&mut ear.heard, &mut ear.state) => Next::Heard(heard),
        () = changed(ear.captured.as_mut()) => Next::Captured,
        () = changed(measuring.then_some(&mut ear.level)) => {
            Next::Level(*ear.level.borrow_and_update())
        }
    }
}

async fn from_voice(voice: &mut Option<Voice>) -> Next {
    match voice {
        Some(voice) => tokio::select! {
            voiced = voice.voiced.recv() => Next::Voiced(voiced),
            () = changed(Some(&mut voice.troubles)) => Next::Troubles,
        },
        None => pending().await,
    }
}

impl Owner {
    async fn run(mut self, mut inbox: UnboundedReceiver<Request>) {
        let mut closing: Option<oneshot::Sender<()>> = None;
        loop {
            if closing.is_some() && self.ear.is_none() {
                self.recognition.close().await;
                let _ = closing.take().map(|closed| closed.send(()));
                return;
            }
            match self.next(&mut inbox).await {
                Next::Request(None) => return,
                Next::Request(Some(Request::Close(closed))) => {
                    self.measuring = false;
                    closing = Some(closed);
                    self.happen(Event::Close);
                }
                Next::Request(Some(request)) => self.obey(request),
                Next::Obtained(result) => {
                    self.obtaining = None;
                    self.happen(Event::Obtained(result));
                }
                Next::Opened(result) => {
                    self.opening = None;
                    let event = result.map(|opened| self.held = Some(opened));
                    self.happen(Event::Opened(event));
                }
                Next::Heard(Some(heard)) => self.recognition.heard(heard),
                Next::Heard(None) => self.ear_ended(),
                Next::Captured => self.tell_captured(),
                Next::Level(level) => {
                    self.tell(News::Level(self.channel, reading(level)));
                }
                Next::Recognized(recognized) => {
                    if !self.is_silenced(&recognized) {
                        self.tell(News::Recognized(recognized));
                    }
                }
                Next::Standing => self.served(),
                Next::Voiced(Some(voiced)) => self.tell(News::Voiced(self.channel, voiced)),
                Next::Voiced(None) => self.voice = None,
                Next::Troubles => self.show(),
                Next::Wake => self.happen(Event::Tick),
            }
        }
    }

    async fn next(&mut self, inbox: &mut UnboundedReceiver<Request>) -> Next {
        let clock = self.tools.clock;
        let wake = self.machine.next_wake();
        let alarm = async {
            match wake {
                Some(at) => sleep_until(clock.instant(at).into()).await,
                None => pending().await,
            }
        };
        tokio::select! {
            request = inbox.recv() => Next::Request(request),
            result = result(&mut self.obtaining) => Next::Obtained(result),
            result = result(&mut self.opening) => Next::Opened(result),
            next = from_ear(&mut self.ear, self.measuring) => next,
            Some(recognized) = self.recognized.recv() => Next::Recognized(recognized),
            Ok(()) = self.standing.changed() => Next::Standing,
            next = from_voice(&mut self.voice) => next,
            () = alarm => Next::Wake,
        }
    }

    fn obey(&mut self, request: Request) {
        match request {
            Request::Tell(event, done) => {
                if let Event::Planned(plan) = &event {
                    self.plan = Some(plan.clone());
                    self.stop_meter();
                }
                self.happen(event);
                let _ = done.send(());
            }
            Request::Mute(mute) => {
                self.mute = mute;
                if let Some(ear) = self.ear.as_ref().and_then(|ear| ear.ear.as_ref()) {
                    ear.mute(mute);
                }
            }
            Request::Measure(on) => {
                self.measuring = on;
                self.meter();
            }
            Request::EarlyUseful(early) => self.recognition.early_useful(early),
            Request::Holding(segments) => self.recognition.holding(segments),
            Request::Close(_) => unreachable!("closing ends the loop"),
        }
    }

    fn happen(&mut self, event: Event) {
        self.events.push_back(event);
        while let Some(event) = self.events.pop_front() {
            for effect in self.machine.on_event(self.tools.clock.now(), event) {
                self.carry_out(effect);
            }
        }
        self.show();
        self.meter();
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Obtain(packages) => {
                let models = self.tools.models.clone();
                self.obtaining = Some(Box::pin(async move {
                    for package in packages {
                        models.obtain(package).await?;
                    }
                    Ok(())
                }));
            }
            Effect::LeaveModels => self.obtaining = None,
            Effect::Serve { number, plan } => self.serve(number, &plan),
            Effect::Release(stop) => self.release(stop),
            Effect::Open(source) => {
                let microphone = self.tools.microphone.clone();
                let ears = self.tools.ears.clone();
                let opening = ears.open(self.channel, source, microphone, Purpose::Talk);
                self.opening = Some(Box::pin(async { opening.await.map(Box::new) }));
            }
            Effect::LeaveSound => {
                self.opening = None;
                if let Some(opened) = self.held.take() {
                    spawn_blocking(move || drop(opened));
                }
            }
            Effect::Listen { settings, plan } => self.listen(settings, &plan),
            Effect::Change(settings) => {
                if let Some(ear) = self.ear.as_ref().and_then(|ear| ear.ear.as_ref()) {
                    ear.change(settings);
                }
            }
            Effect::StopEar => {
                if let Some(ear) = &mut self.ear {
                    ear.ear = None;
                }
            }
            Effect::LeaveEar => self.ear = None,
            Effect::Report(trouble) => self.report(&trouble),
        }
    }

    fn serve(&mut self, number: u64, plan: &Plan) {
        let Hearer::Recognizer(description) = &plan.hearer else {
            return;
        };
        let Ok(keys) = &plan.keys else {
            unreachable!("a plan without its keys is refused before it is served");
        };
        let (http, local) = (&self.tools.http, &self.tools.local);
        let service: Arc<dyn recognition::Service> = match &description.service {
            Service::FreeTier { .. } => {
                let known = self.free_tier.take();
                let service = match known.filter(|(known, _)| known == description) {
                    Some((_, service)) => service,
                    None => Arc::new(free_tier(description, http)),
                };
                hand_keys(&service, keys);
                self.free_tier = Some((description.clone(), service.clone()));
                service
            }
            _ => service(description, keys, http, local),
        };
        let recognizer = Arc::new(recognizer(description, number));
        self.recognition.choose(recognizer, service);
        self.recognition.start();
    }

    fn release(&mut self, stop: Stop) {
        let voice = self.voice.take();
        match stop {
            Stop::Now => {
                self.silenced = self.machine.served();
                self.tell(News::Stopped(self.channel));
                if let Some(voice) = voice {
                    tokio::spawn(voice.direct.stop());
                }
            }
            Stop::WhenFinished => {
                if let Some(mut voice) = voice {
                    let (news, channel) = (self.news.clone(), self.channel);
                    tokio::spawn(async move {
                        while let Some(voiced) = voice.voiced.recv().await {
                            let _ = news.send(News::Voiced(channel, voiced));
                        }
                    });
                }
            }
        }
        self.recognition.stop(stop);
    }

    fn listen(&mut self, settings: speech::Settings, plan: &Plan) {
        let Some(opened) = self.held.take() else {
            unreachable!("an ear is made of the sound that was opened");
        };
        let smart_turn = match settings.cutting {
            Cutting::ForDelivery { smart_turn, .. } => {
                lines::smart_turn(smart_turn);
                smart_turn.then_some(opened.judges.smart_turn)
            }
            _ => None,
        };
        let made = speech::listen(speech::Setup {
            channel: self.channel,
            source: opened.source,
            settings,
            mute: self.mute,
            silero: opened.silero,
            smart_turn,
            numbers: self.tools.ears.numbers.clone(),
            timeline: self.timeline.clone(),
            clock: self.tools.clock,
        });
        let (ear, heard) = match made {
            Ok(made) => made,
            Err(error) => {
                let failure = sound::not_opened(self.channel).with("detail", error.to_string());
                self.events
                    .push_back(Event::EarEnded(Some(Arc::new(failure))));
                return;
            }
        };
        let (state, level) = (ear.state(), ear.level());
        let heard = match &plan.hearer {
            Hearer::Recognizer(_) => Some(heard),
            Hearer::Voice(languages) => {
                self.voice = Some(self.translate(plan, languages.clone(), heard));
                None
            }
        };
        self.ear = Some(Hearing {
            ear: Some(ear),
            heard,
            state,
            level,
            captured: opened.captured,
        });
        self.tell_captured();
    }

    fn translate(
        &self,
        plan: &Plan,
        languages: puripuly_direct::Languages,
        heard: UnboundedReceiver<Heard>,
    ) -> Voice {
        let key = match plan.keys.as_deref() {
            Ok([(_, Some(key))]) => Secret::new(key.expose()),
            _ => unreachable!("direct voice is served with its one key"),
        };
        let setup = puripuly_direct::Setup {
            channel: self.channel,
            languages,
            http: self.tools.http.clone(),
            key,
            clock: self.tools.clock,
            address: None,
        };
        let (direct, voiced) = puripuly_direct::translate(setup, heard);
        Voice {
            troubles: direct.troubles(),
            direct,
            voiced,
        }
    }

    fn ear_ended(&mut self) {
        let failure = self
            .ear
            .take()
            .and_then(|ear| match &ear.state.borrow().presence {
                Presence::Ended(failure) => failure.clone(),
                _ => None,
            });
        if let Mute::Unknown { .. } = self.mute {
            self.mute = Mute::Unknown {
                since: self.tools.clock.now(),
            };
        }
        self.happen(Event::EarEnded(failure.map(Arc::new)));
    }

    fn served(&mut self) {
        let status = self.standing.borrow_and_update().clone();
        let Some(recognizer) = status.recognizer else {
            return;
        };
        let standing = match status.phase {
            recognition::Phase::Failed => Standing::GivenUp,
            recognition::Phase::Ready => Standing::Ready,
            _ => Standing::Waiting,
        };
        let connected = standing == Standing::Ready;
        if connected && !self.connected {
            self.tell(News::Connected(self.channel));
        }
        self.connected = connected;
        self.happen(Event::Service {
            number: recognizer.revision,
            standing,
            failure: status.failure.map(Arc::new),
        });
    }

    fn is_silenced(&self, recognized: &Recognized) -> bool {
        match recognized {
            Recognized::Began { recognizer, .. }
            | Recognized::Guess { recognizer, .. }
            | Recognized::Closed { recognizer, .. } => recognizer.revision <= self.silenced,
            _ => false,
        }
    }

    fn report(&self, trouble: &Trouble) {
        let Some(plan) = &self.plan else {
            return;
        };
        let goes_on = self.machine.state().kept;
        lines::failed(self.channel, trouble, plan, goes_on);
        if trouble.reason != Reason::CleanupFailed {
            self.tell(News::Failed(self.channel, trouble.failure.clone()));
        }
    }

    fn show(&mut self) {
        let voices = self
            .voice
            .as_mut()
            .map(|voice| voice.troubles.borrow_and_update().clone());
        let state = State {
            voices: voices.unwrap_or_default(),
            ..self.machine.state()
        };
        let shown = Shown {
            state,
            changing: self.machine.changing(),
        };
        let before = self.shown.borrow().state.clone();
        if before != shown.state {
            lines::moved(self.channel, &before, &shown.state);
            for trouble in &shown.state.voices {
                let known = |known: &VoiceTrouble| known.failure.id == trouble.failure.id;
                if !before.voices.iter().any(known) {
                    let failure = Arc::new(trouble.failure.clone());
                    self.tell(News::Failed(self.channel, failure));
                }
            }
            self.tell(News::State(self.channel, shown.state.clone()));
        }
        self.shown.send_if_modified(|now| {
            let differs = *now != shown;
            *now = shown;
            differs
        });
    }

    fn meter(&mut self) {
        let idle = matches!(self.machine.state().phase, Phase::Off | Phase::Failed);
        if !self.measuring || !idle {
            self.stop_meter();
            return;
        }
        if self.meter.is_none()
            && let Some(plan) = &self.plan
        {
            let meter = Meter {
                channel: self.channel,
                source: plan.source.clone(),
                settings: plan.ear,
                ears: self.tools.ears.clone(),
                microphone: self.tools.microphone.clone(),
                clock: self.tools.clock,
                news: self.news.clone(),
            };
            self.meter = Some(tokio::spawn(meter.run()).abort_handle());
        }
    }

    fn stop_meter(&mut self) {
        if let Some(meter) = self.meter.take() {
            meter.abort();
        }
    }

    fn tell_captured(&mut self) {
        let captured = self.ear.as_mut().and_then(|ear| ear.captured.as_mut());
        if let Some(captured) = captured {
            let captured = captured.borrow_and_update().clone();
            self.tell(News::Captured(captured));
        }
    }

    fn tell(&self, news: News) {
        let _ = self.news.send(news);
    }
}
