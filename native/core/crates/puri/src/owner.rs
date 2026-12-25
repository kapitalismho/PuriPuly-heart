use std::collections::HashMap;
use std::sync::Arc;

use puripuly_base::{Clock, Failure, FailureCategory, Turn};
use puripuly_messages::request::{Method, Subscription};
use puripuly_messages::{Map, OperationStatus, SetupResult};
use puripuly_relay::{Relay, Reply as Wanted, Report as Upload};
use puripuly_secrets::Secret;
use serde_json::Value;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::{AbortHandle, JoinHandle, JoinSet};
use tokio::time::sleep_until;
use uuid::Uuid;

use crate::app::{App, Checked, Done};
use crate::chat::{Chat, Shown};
use crate::look::{ask, look, recent, survey};
use crate::machine::{
    Answer, Asked, Bundle, Effect, Event, Job, Machine, Made, Order, Reply, unavailable,
};
use crate::report;

pub struct Setup<A> {
    pub app: Arc<A>,
    pub relay: Option<Relay>,
    pub clock: Clock,
}

#[derive(Debug)]
pub enum Report {
    Failed { failure: Failure, degraded: bool },
    Decided(Value),
}

enum Request {
    Ask(
        Box<dyn FnOnce(Reply) -> Event + Send>,
        oneshot::Sender<Answer>,
    ),
    Tell(Event),
    Archive(oneshot::Sender<Vec<Value>>),
    Prepare,
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Puri {
    requests: UnboundedSender<Request>,
    chat: watch::Receiver<Arc<Chat>>,
}

pub fn start<A: App>(setup: Setup<A>) -> (Puri, UnboundedReceiver<Report>) {
    let Setup { app, relay, clock } = setup;
    let words = {
        let app = app.clone();
        Arc::new(move |message: &_| app.text(message))
    };
    let ids = Arc::new(|_| Uuid::new_v4().simple().to_string());
    let machine = Machine::new(words, ids, relay.is_some());
    let (chat, watching) = watch::channel(Arc::new(Shown::first(&machine)));
    let (requests, inbox) = mpsc::unbounded_channel();
    let (events, happened) = mpsc::unbounded_channel();
    let (reports, outbox) = mpsc::unbounded_channel();
    let (talk, asked) = mpsc::unbounded_channel();
    let owner = Owner {
        app: app.clone(),
        relay,
        clock,
        machine,
        shown: Shown::default(),
        chat,
        events: events.clone(),
        reports,
        jobs: HashMap::new(),
        accepted: JoinSet::new(),
        talk: Some(talk),
        waiting: HashMap::new(),
        replies: 0,
        warming: None,
    };
    let following = tokio::spawn(follow(app.clone(), events.clone()));
    let talking = tokio::spawn(switch_talk(app, asked, events));
    tokio::spawn(owner.run(inbox, happened, following, talking));
    let puri = Puri {
        requests,
        chat: watching,
    };
    (puri, outbox)
}

impl Puri {
    pub fn watch(&self) -> watch::Receiver<Arc<Chat>> {
        self.chat.clone()
    }

    pub fn send(
        &self,
        text: String,
        diagnostic_id: Option<String>,
    ) -> impl Future<Output = Done> + Send + use<> {
        self.done(move |reply| Event::Send {
            reply,
            text,
            diagnostic_id,
        })
    }

    pub fn on_screen(&self, on: bool) {
        self.tell(Request::Tell(Event::OnScreen(on)));
    }

    pub fn cancel(&self) {
        self.tell(Request::Tell(Event::Cancel));
    }

    pub fn reset(&self) {
        self.tell(Request::Tell(Event::Reset));
    }

    pub fn confirm(&self, card: String) -> impl Future<Output = Done> + Send + use<> {
        self.done(|reply| Event::Confirm(reply, card))
    }

    pub fn dismiss(&self, card: String) -> impl Future<Output = Done> + Send + use<> {
        self.done(|reply| Event::Dismiss(reply, card))
    }

    pub fn enter_key(
        &self,
        card: String,
        value: Secret,
    ) -> impl Future<Output = Done> + Send + use<> {
        self.done(|reply| Event::EnterKey(reply, card, value))
    }

    pub fn send_report(&self, card: String) -> impl Future<Output = Done> + Send + use<> {
        self.done(|reply| Event::SendReport(reply, card))
    }

    pub fn open_setup(
        &self,
        action: String,
    ) -> impl Future<Output = Result<SetupResult, Done>> + Send + use<> {
        let answer = self.ask(|reply| Event::OpenSetup(reply, action));
        async {
            match answer.await {
                Ok(Answer::Setup(result)) => Ok(result),
                Ok(Answer::Done(done)) => Err(done),
                _ => Err(unavailable()),
            }
        }
    }

    pub fn start_dictation(&self, base: String) -> impl Future<Output = Done> + Send + use<> {
        self.done(|reply| Event::Dictate(reply, base))
    }

    pub fn stop_dictation(
        &self,
        send: bool,
    ) -> impl Future<Output = (Done, String)> + Send + use<> {
        let answer = self.ask(move |reply| Event::EndDictation(reply, send));
        async {
            match answer.await {
                Ok(Answer::Dictated(done, text)) => (done, text),
                _ => (unavailable(), String::new()),
            }
        }
    }

    pub fn heard(&self, turn: &Arc<Turn>) {
        if self.chat.borrow().state.dictation.active {
            self.tell(Request::Tell(Event::Heard(turn.clone())));
        }
    }

    pub fn key_checked(&self, provider: &str, checked: Checked) {
        self.tell(Request::Tell(Event::KeyChecked(
            provider.to_owned(),
            checked,
        )));
    }

    pub async fn archive(&self) -> Vec<Value> {
        let (told, archive) = oneshot::channel();
        self.tell(Request::Archive(told));
        archive.await.unwrap_or_default()
    }

    pub fn prepare(&self) {
        self.tell(Request::Prepare);
    }

    pub async fn close(&self) {
        let (closed, waiting) = oneshot::channel();
        self.tell(Request::Close(closed));
        let _ = waiting.await;
    }

    fn tell(&self, request: Request) {
        let _ = self.requests.send(request);
    }

    fn ask(
        &self,
        event: impl FnOnce(Reply) -> Event + Send + 'static,
    ) -> oneshot::Receiver<Answer> {
        let (reply, answer) = oneshot::channel();
        self.tell(Request::Ask(Box::new(event), reply));
        answer
    }

    fn done<E>(&self, event: E) -> impl Future<Output = Done> + Send + use<E>
    where
        E: FnOnce(Reply) -> Event + Send + 'static,
    {
        let answer = self.ask(event);
        async {
            match answer.await {
                Ok(Answer::Done(done)) => done,
                _ => unavailable(),
            }
        }
    }
}

struct Owner<A> {
    app: Arc<A>,
    relay: Option<Relay>,
    clock: Clock,
    machine: Machine,
    shown: Shown,
    chat: watch::Sender<Arc<Chat>>,
    events: UnboundedSender<Event>,
    reports: UnboundedSender<Report>,
    jobs: HashMap<Job, AbortHandle>,
    accepted: JoinSet<()>,
    talk: Option<UnboundedSender<bool>>,
    waiting: HashMap<Reply, oneshot::Sender<Answer>>,
    replies: u64,
    warming: Option<JoinHandle<()>>,
}

impl<A: App> Owner<A> {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut happened: UnboundedReceiver<Event>,
        following: JoinHandle<()>,
        talking: JoinHandle<()>,
    ) {
        let mut closing = Vec::new();
        while closing.is_empty() {
            let wake = self.machine.next_wake();
            let wake = wake.map(|at| self.clock.instant(at).into());
            let alarm = async {
                match wake {
                    Some(wake) => sleep_until(wake).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                request = inbox.recv() => match request {
                    Some(Request::Close(closed)) => closing.push(closed),
                    Some(request) => self.request(request),
                    None => break,
                },
                Some(event) = happened.recv() => self.happen(event),
                () = alarm => self.happen(Event::Tick),
                Some(_) = self.accepted.join_next() => {}
            }
        }
        following.abort();
        if let Some(warming) = self.warming.take() {
            warming.abort();
        }
        self.happen(Event::Close);
        self.talk = None;
        while self.accepted.join_next().await.is_some() {}
        let _ = talking.await;
        while let Ok(event) = happened.try_recv() {
            self.happen(event);
        }
        if let Some(relay) = &self.relay {
            relay.access().close();
        }
        inbox.close();
        while let Some(request) = inbox.recv().await {
            match request {
                Request::Close(closed) => closing.push(closed),
                request => self.request(request),
            }
        }
        for closed in closing {
            let _ = closed.send(());
        }
    }

    fn request(&mut self, request: Request) {
        match request {
            Request::Ask(event, answer) => {
                self.replies += 1;
                self.waiting.insert(self.replies, answer);
                self.happen(event(self.replies));
            }
            Request::Tell(event) => self.happen(event),
            Request::Archive(told) => {
                let _ = told.send(self.machine.conversation.archive().to_vec());
            }
            Request::Prepare => self.warm(),
            Request::Close(closed) => {
                let _ = closed.send(());
            }
        }
    }

    fn warm(&mut self) {
        let warming = self.warming.as_ref();
        if self.machine.closed || warming.is_some_and(|warming| !warming.is_finished()) {
            return;
        }
        if let Some(relay) = self.relay.clone() {
            let warming = async move { relay.connect_ahead().await };
            self.warming = Some(tokio::spawn(warming));
        }
    }

    fn happen(&mut self, event: Event) {
        let effects = self.machine.on_event(self.clock.now(), event);
        let before = self.chat.borrow().clone();
        if let Some(chat) = self.shown.show(&mut self.machine, &before) {
            self.chat.send_replace(Arc::new(chat));
        }
        for effect in effects {
            self.carry(effect);
        }
    }

    fn carry(&mut self, effect: Effect) {
        let app = self.app.clone();
        let clock = self.clock;
        match effect {
            Effect::Prepare(job) => self.ask_relay(job, async move |relay, _| {
                Event::Ready(job, relay.access().token().await.map(drop))
            }),
            Effect::Look(job, wanted) => self.work(job, async move |_| {
                Event::Found(job, Box::new(look(app, clock, wanted).await))
            }),
            Effect::Ask(job, names) => self.work(job, async move |_| {
                Event::Found(job, Box::new(survey(app, clock, names).await))
            }),
            Effect::Classify(job, prompt, question) => {
                self.ask_relay(job, async move |relay, _| {
                    let answer = relay.classify(&prompt, &[question]).await;
                    Event::Classified(job, answer)
                });
            }
            Effect::Respond(job, asked) => self.ask_relay(job, async move |relay, events| {
                let Asked {
                    prompt,
                    input,
                    effort,
                    route,
                    allow_tools,
                } = asked;
                let wanted = Wanted {
                    input: &input,
                    effort,
                    route,
                    allow_tools,
                };
                let told = |text| {
                    let _ = events.send(Event::Told(job, text));
                };
                Event::Answered(job, relay.respond(&prompt, &wanted, told).await)
            }),
            Effect::OpenSettings(job, section, provider) => {
                let opened = self.app.open_settings(&section, provider.as_deref());
                let _ = self.events.send(Event::Opened(job, opened));
            }
            Effect::Stop(job) => {
                if let Some(job) = self.jobs.remove(&job) {
                    job.abort();
                }
            }
            Effect::Quit => {
                for (_, job) in self.jobs.drain() {
                    job.abort();
                }
            }
            Effect::Act(job, order) => {
                let events = self.events.clone();
                self.accepted.spawn(act(app, events, job, order));
            }
            Effect::EnterKey(job, credential, secret) => {
                let events = self.events.clone();
                self.accepted.spawn(async move {
                    let checked = app.enter_key(credential, secret).await;
                    let _ = events.send(Event::KeyEntered(job, checked));
                });
            }
            Effect::Report(job, bundle) => {
                let Some(relay) = self.relay.clone() else {
                    return;
                };
                let events = self.events.clone();
                self.accepted.spawn(async move {
                    let (made, result) = upload(&*app, &relay, bundle).await;
                    let _ = events.send(Event::Reported(job, made, result));
                });
            }
            Effect::Talk(on) => {
                if let Some(talk) = &self.talk {
                    let _ = talk.send(on);
                }
            }
            Effect::Failed(failure, degraded) => {
                let failure = *failure;
                let _ = self.reports.send(Report::Failed { failure, degraded });
            }
            Effect::Note(note) => {
                let _ = self.reports.send(Report::Decided(note));
            }
            Effect::Answer(reply, answer) => {
                if let Some(waiting) = self.waiting.remove(&reply) {
                    let _ = waiting.send(answer);
                }
            }
        }
    }

    fn work<W>(&mut self, job: Job, work: impl FnOnce(UnboundedSender<Event>) -> W)
    where
        W: Future<Output = Event> + Send + 'static,
    {
        let events = self.events.clone();
        let work = work(events.clone());
        let working = tokio::spawn(async move {
            let _ = events.send(work.await);
        });
        self.jobs.retain(|_, job| !job.is_finished());
        self.jobs.insert(job, working.abort_handle());
    }

    fn ask_relay<W>(&mut self, job: Job, work: impl FnOnce(Relay, UnboundedSender<Event>) -> W)
    where
        W: Future<Output = Event> + Send + 'static,
    {
        if let Some(relay) = self.relay.clone() {
            self.work(job, |events| work(relay, events));
        }
    }
}

pub(crate) async fn act<A: App>(
    app: Arc<A>,
    events: UnboundedSender<Event>,
    job: Job,
    order: Order,
) {
    let Order {
        command,
        arguments,
        request_id,
        revision,
        then_settings,
    } = order;
    let submitted = app.request(Method::Submit {
        name: command.to_owned(),
        values: arguments,
        request_id,
        expected_revision: revision.map(Value::from),
    });
    let mut receipt = submitted.await.ok();
    if let Some(submitted) = &mut receipt {
        let _ = events.send(Event::Submitted(job, submitted.clone()));
        let ended = submitted.get("terminal") == Some(&true.into());
        if let Some(Value::String(operation_id)) = submitted.get("operation_id")
            && !ended
        {
            let waited = app.request(Method::Wait {
                operation_id: operation_id.clone(),
                timeout: None,
            });
            if let Ok(finished) = waited.await {
                *submitted = finished;
            }
        }
    }
    let current = match then_settings {
        true => ask(&*app, "settings.current", Map::new()).await,
        false => None,
    };
    let _ = events.send(Event::Finished(job, receipt, current));
}

async fn upload(
    app: &impl App,
    relay: &Relay,
    mut bundle: Bundle,
) -> (Option<Made>, Result<(), Box<Failure>>) {
    let failed = |failure: Failure, stage| Err(Box::new(failure.with("stage", stage)));
    let made = match bundle.made.take() {
        Some(made) => made,
        None => {
            let history = recent(app).await.map(Value::from);
            let diagnostics = report::diagnostics(history.as_ref());
            let log = app.log().await;
            let codes = report::codes(&diagnostics);
            let packing = tokio::task::spawn_blocking(move || {
                report::make(&bundle, &diagnostics, log.as_deref()).map(|bytes| (bytes, bundle))
            });
            let Ok(Ok((bytes, packed))) = packing.await else {
                let failure = Failure::new(
                    "application_control",
                    "support_report",
                    "support_report_failed",
                    FailureCategory::Internal,
                );
                return (None, failed(failure, "bundle"));
            };
            bundle = packed;
            Made { bytes, codes }
        }
    };
    let sent = relay.send_report(Upload {
        ticket: bundle.ticket,
        codes: made.codes.clone(),
        bundle: made.bytes.clone(),
    });
    let result = match sent.await {
        Ok(()) => Ok(()),
        Err(failure) => failed(
            failure.describe(
                "application_control",
                "support_report",
                "support_report_failed",
            ),
            "upload",
        ),
    };
    (Some(made), result)
}

async fn follow<A: App>(app: Arc<A>, events: UnboundedSender<Event>) {
    let wanted = Subscription {
        topics: ["transcript", "translation", "capture"]
            .map(str::to_owned)
            .to_vec(),
        ..Subscription::default()
    };
    if let Ok(mut followed) = app.follow(wanted).await {
        let _ = events.send(Event::Following(true));
        while let Some(event) = followed.recv().await {
            let _ = events.send(Event::Activity(event));
        }
    }
    let _ = events.send(Event::Following(false));
}

async fn switch_talk<A: App>(
    app: Arc<A>,
    mut asked: UnboundedReceiver<bool>,
    events: UnboundedSender<Event>,
) {
    while let Some(on) = asked.recv().await {
        let done = app.talk(on).await;
        if on {
            let _ = events.send(Event::Talking(done));
        } else if done.status == OperationStatus::Failed {
            log::warn!("Talk stayed on after dictation");
        }
    }
}
