use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;

use puripuly_base::{Clock, Failure, paths};
use puripuly_models::Package;
use puripuly_network::HttpClients;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::time::sleep_until;

use crate::cache::{self, PrefixCache};
use crate::choice::{Model, Prefix, Reason, Route, Selection};
use crate::files::{Files, Found, Waiting};
use crate::gpu::{self, Adapter, Choice};
use crate::llama::Reply;
use crate::machine::{
    Effect, Event, Examined, Job, JobId, Machine, Outcome, Progress, SLOTS, SlotId, Wanted, Work,
};
use crate::server::{self, News, Plan, Program, Programs, Running, Server};
use crate::slot::{Heard, Task, View};
use crate::trouble::Trouble;

const CACHE_FOLDER: &str = "gemma-prefix-cache";

pub struct Setup {
    pub files: Arc<dyn Files>,
    pub programs: Programs,
    pub data: PathBuf,
    pub clients: HttpClients,
    pub clock: Clock,
}

impl Setup {
    pub fn new(files: Arc<dyn Files>, clients: HttpClients, clock: Clock) -> Self {
        Self {
            files,
            programs: Programs::from_environment(),
            data: paths::user_data(),
            clients,
            clock,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Idle,
    Checking,
    Downloading {
        percent: u8,
    },
    DownloadingRuntime {
        percent: u8,
    },
    Preparing,
    Ready,
    Failed,
    Cancelled,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Checking => "checking",
            Self::Downloading { .. } | Self::DownloadingRuntime { .. } => "downloading",
            Self::Preparing => "preparing",
            Self::Ready => "ready",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub stage: Stage,
    pub selection: Option<Selection>,
    pub serves: Option<Selection>,
    pub route: Option<Route>,
    pub device_id: Option<Arc<str>>,
    pub device_name: Option<Arc<str>>,
    pub reason: Option<Reason>,
    pub failure: Option<Arc<Failure>>,
    pub blames_program_files: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Final,
    Early,
    Preview,
}

struct Asked {
    job: Job,
    user: String,
    stream: bool,
    reply: oneshot::Sender<Result<Arc<Reply>, Failure>>,
}

type Preparing = oneshot::Sender<Result<(), Failure>>;

enum Request {
    Prepare(Wanted, Preparing),
    Release { linger: bool },
    Cancel(oneshot::Sender<bool>),
    CallOff,
    Ask(Asked),
    Withdraw(JobId),
    Vacate(Package, oneshot::Sender<bool>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct GemmaHandle {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Arc<Status>>,
    numbers: Arc<AtomicU64>,
    vulkan: Arc<Program>,
}

#[derive(Clone)]
pub struct Gemma {
    handle: GemmaHandle,
    selection: Selection,
}

impl std::fmt::Debug for Gemma {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("Gemma")
            .field(&self.selection)
            .finish()
    }
}

impl PartialEq for Gemma {
    fn eq(&self, other: &Self) -> bool {
        self.selection == other.selection
            && self.handle.requests.same_channel(&other.handle.requests)
    }
}

pub fn start(setup: Setup) -> GemmaHandle {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (status, watching) = watch::channel(Arc::default());
    let vulkan = Arc::new(setup.programs.vulkan.clone());
    let owner = Owner {
        machine: Machine::default(),
        files: setup.files,
        programs: setup.programs,
        cache: PrefixCache::open(setup.data.join(CACHE_FOLDER)),
        data: setup.data,
        clients: setup.clients,
        clock: setup.clock,
        working: None,
        files_changed: None,
        folder: PathBuf::new(),
        cuda: None,
        gpu: None,
        server: None,
        running: None,
        lanes: Default::default(),
        asked: BTreeMap::new(),
        preparing: Vec::new(),
        arriving: None,
        vacating: Vec::new(),
        closing: Vec::new(),
        replies: Vec::new(),
        failure: None,
        status,
    };
    tokio::spawn(owner.run(inbox));
    GemmaHandle {
        requests,
        status: watching,
        numbers: Arc::default(),
        vulkan,
    }
}

impl GemmaHandle {
    pub fn with(&self, selection: Selection) -> Gemma {
        Gemma {
            handle: self.clone(),
            selection,
        }
    }

    pub fn status(&self) -> Arc<Status> {
        self.status.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<Arc<Status>> {
        self.status.clone()
    }

    pub fn prepare(
        &self,
        selection: Selection,
        prefix: Arc<Prefix>,
        download: bool,
    ) -> impl Future<Output = Result<(), Failure>> + Send + use<> {
        let wanted = Wanted {
            selection,
            prefix,
            download,
        };
        let (reply, answer) = oneshot::channel();
        let _ = self.requests.send(Request::Prepare(wanted, reply));
        async {
            answer
                .await
                .unwrap_or_else(|_| Err(Trouble::Released.failure()))
        }
    }

    pub fn release(&self, linger: bool) {
        let _ = self.requests.send(Request::Release { linger });
    }

    pub fn cancel(&self) -> impl Future<Output = bool> + Send + use<> {
        let (reply, answer) = oneshot::channel();
        let _ = self.requests.send(Request::Cancel(reply));
        async { answer.await.unwrap_or(false) }
    }

    pub fn call_off(&self) {
        let _ = self.requests.send(Request::CallOff);
    }

    pub fn vacate(&self, package: Package) -> impl Future<Output = bool> + Send + use<> {
        let (reply, answer) = oneshot::channel();
        let _ = self.requests.send(Request::Vacate(package, reply));
        async { answer.await.unwrap_or(true) }
    }

    pub async fn adapters(&self) -> Vec<Adapter> {
        let devices = server::devices(&self.vulkan).await;
        let named = move || gpu::adapters(&devices, gpu::in_registry);
        tokio::task::spawn_blocking(named).await.unwrap_or_default()
    }

    pub async fn close(&self) {
        let (reply, answer) = oneshot::channel();
        if self.requests.send(Request::Close(reply)).is_ok() {
            let _ = answer.await;
        }
    }
}

struct Withdrawal<'a> {
    requests: Option<&'a UnboundedSender<Request>>,
    job: JobId,
}

impl Drop for Withdrawal<'_> {
    fn drop(&mut self) {
        if let Some(requests) = self.requests {
            let _ = requests.send(Request::Withdraw(self.job));
        }
    }
}

impl Gemma {
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    pub fn serves(&self) -> bool {
        self.handle.status.borrow().serves.as_ref() == Some(&self.selection)
    }

    pub async fn translate(
        &self,
        prefix: Arc<Prefix>,
        user: String,
        completion: Completion,
    ) -> Result<Arc<Reply>, Failure> {
        let id = self.handle.numbers.fetch_add(1, Ordering::Relaxed);
        let (reply, answer) = oneshot::channel();
        let requests = &self.handle.requests;
        let _ = requests.send(Request::Ask(Asked {
            job: Job {
                id,
                selection: self.selection.clone(),
                prefix,
                preview: completion == Completion::Preview,
            },
            user,
            stream: completion != Completion::Final,
            reply,
        }));
        let mut withdrawal = Withdrawal {
            requests: Some(requests),
            job: id,
        };
        let result = answer.await.map_err(|_| Trouble::Released.failure())?;
        withdrawal.requests = None;
        result
    }
}

enum Got {
    Model(Result<PathBuf, Trouble>),
    Gpu(Result<Choice, Trouble>),
    Cuda(Result<Option<PathBuf>, Trouble>),
}

struct Talk {
    task: Task,
    waiting: Waiting<(Heard, Option<String>)>,
}

#[derive(Default)]
struct Lane {
    talk: Option<Talk>,
    look: Option<Waiting<View>>,
    prompt: Option<String>,
}

enum Spoke {
    Heard(SlotId, Task, Heard),
    Seen(SlotId, View),
}

struct Owner {
    machine: Machine,
    files: Arc<dyn Files>,
    programs: Programs,
    cache: PrefixCache,
    data: PathBuf,
    clients: HttpClients,
    clock: Clock,
    working: Option<Waiting<Got>>,
    files_changed: Option<Waiting<()>>,
    folder: PathBuf,
    cuda: Option<PathBuf>,
    gpu: Option<Choice>,
    server: Option<Server>,
    running: Option<Running>,
    lanes: [Lane; SLOTS],
    asked: BTreeMap<JobId, Asked>,
    preparing: Vec<Preparing>,
    arriving: Option<Preparing>,
    vacating: Vec<(Package, oneshot::Sender<bool>)>,
    closing: Vec<oneshot::Sender<()>>,
    replies: Vec<Box<dyn FnOnce() + Send>>,
    failure: Option<Arc<Failure>>,
    status: watch::Sender<Arc<Status>>,
}

async fn maybe<T>(waiting: Option<impl Future<Output = T>>) -> T {
    match waiting {
        Some(waiting) => waiting.await,
        None => std::future::pending().await,
    }
}

async fn next_word(lanes: &mut [Lane; SLOTS]) -> Spoke {
    std::future::poll_fn(|context| {
        for (slot, lane) in lanes.iter_mut().enumerate() {
            if let Some(talk) = &mut lane.talk
                && let Poll::Ready((heard, prompt)) = talk.waiting.as_mut().poll(context)
                && let Some(talk) = lane.talk.take()
            {
                lane.prompt = prompt;
                return Poll::Ready(Spoke::Heard(slot, talk.task, heard));
            }
            if let Some(look) = &mut lane.look
                && let Poll::Ready(view) = look.as_mut().poll(context)
            {
                lane.look = None;
                return Poll::Ready(Spoke::Seen(slot, view));
            }
        }
        Poll::Pending
    })
    .await
}

impl Owner {
    async fn run(mut self, mut inbox: UnboundedReceiver<Request>) {
        loop {
            let wake = self
                .machine
                .next_wake()
                .map(|at| sleep_until(self.clock.instant(at).into()));
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(request) => self.answer(request),
                    None => return,
                },
                news = maybe(self.server.as_mut().map(Server::news)) => self.hear(news),
                got = maybe(self.working.as_mut()) => {
                    self.working = None;
                    self.receive(got);
                }
                () = maybe(self.files_changed.as_mut()) => self.files_changed = None,
                spoke = next_word(&mut self.lanes) => self.listen(spoke),
                () = maybe(wake) => self.apply(Event::Tick),
            }
            self.publish();
            for reply in self.replies.drain(..) {
                reply();
            }
            if !self.closing.is_empty() && self.machine.is_closed() {
                for reply in self.closing {
                    let _ = reply.send(());
                }
                return;
            }
        }
    }

    fn reply<T: Send + 'static>(&mut self, to: oneshot::Sender<T>, word: T) {
        self.replies.push(Box::new(move || {
            let _ = to.send(word);
        }));
    }

    fn answer(&mut self, request: Request) {
        match request {
            Request::Prepare(_, reply) if !self.closing.is_empty() => {
                self.reply(reply, Err(Trouble::Released.failure()));
            }
            Request::Prepare(wanted, reply) => {
                self.arriving = Some(reply);
                self.apply(Event::Want(wanted));
                self.preparing.extend(self.arriving.take());
            }
            Request::Release { linger } => self.apply(Event::Unwant { linger }),
            Request::Cancel(reply) => {
                self.reply(reply, self.machine.is_preparing());
                self.apply(Event::Cancel);
            }
            Request::Ask(asked) => {
                let job = asked.job.clone();
                self.asked.insert(job.id, asked);
                self.apply(Event::Ask(job));
            }
            Request::Withdraw(job) => {
                self.asked.remove(&job);
                self.apply(Event::Withdraw(job));
            }
            Request::CallOff if self.machine.is_preparing() => self.apply(Event::Cancel),
            Request::CallOff => self.apply(Event::Unwant { linger: false }),
            Request::Vacate(package, reply) => {
                self.vacating.push((package, reply));
                self.apply(Event::Vacate(package));
            }
            Request::Close(reply) => {
                self.closing.push(reply);
                self.apply(Event::Close);
            }
        }
    }

    fn hear(&mut self, news: News) {
        match news {
            News::Started(running) => {
                self.running = Some(running);
                self.apply(Event::Started);
            }
            News::Gone(trouble) => {
                self.server = None;
                self.running = None;
                self.lanes = Default::default();
                if self.machine.progress() != Progress::Stopping {
                    log::error!(
                        "[ManagedGemma] process_exit backend={} cause={trouble:?}",
                        self.machine.route().as_str()
                    );
                }
                self.apply(Event::Gone(trouble));
            }
        }
    }

    fn receive(&mut self, got: Got) {
        let event = match got {
            Got::Model(found) => Event::Fetched(found.map(|folder| self.folder = folder)),
            Got::Gpu(choice) => Event::Examined(choice.map(|choice| {
                let examined = match (choice.identified, choice.cuda) {
                    (false, _) => Examined::NotIdentified,
                    (true, true) => Examined::RunsCuda,
                    (true, false) => Examined::VulkanOnly,
                };
                self.gpu = Some(choice);
                examined
            })),
            Got::Cuda(found) => Event::CudaFetched(found.map(|folder| {
                self.cuda = folder;
                self.cuda.is_some()
            })),
        };
        self.apply(event);
    }

    fn listen(&mut self, spoke: Spoke) {
        match spoke {
            Spoke::Heard(slot, task, heard) => {
                self.remember(slot, &task, &heard);
                self.apply(Event::Heard(slot, heard));
            }
            Spoke::Seen(slot, view) => self.apply(Event::Seen(slot, view)),
        }
    }

    fn remember(&mut self, slot: SlotId, task: &Task, heard: &Heard) {
        let Some(running) = &self.running else {
            return;
        };
        let backend = running.route.as_str();
        match (task, heard) {
            (Task::Restore(prefix) | Task::Save(prefix), heard) => {
                let identity = identity(running, prefix);
                let restoring = matches!(task, Task::Restore(_));
                let what = match (restoring, heard) {
                    (_, Heard::Done) => {
                        self.cache.remember(&identity, running.route);
                        if !restoring {
                            return;
                        }
                        "restored"
                    }
                    (true, Heard::Absent) => return,
                    (true, _) => "restore_failed",
                    (false, _) => "save_failed",
                };
                let level = if *heard == Heard::Done {
                    log::Level::Info
                } else {
                    log::Level::Warn
                };
                log::log!(
                    level,
                    "[ManagedGemma] prefix_cache {what} backend={backend} identity={} slot={slot}",
                    &identity[..12]
                );
            }
            (Task::Complete(job), Heard::Answered(Ok(reply))) => {
                if let Some(asked) = self.asked.get(job) {
                    log::info!("{}", performance(running.route, &asked.job.prefix, reply));
                }
            }
            _ => {}
        }
    }

    fn apply(&mut self, event: Event) {
        for effect in self.machine.on_event(self.clock.now(), event) {
            self.carry_out(effect);
        }
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Fetch { model, download } => {
                self.gpu = None;
                self.cuda = None;
                let found = self.files.model(model, download);
                self.working = Some(Box::pin(async move { Got::Model(found.await) }));
            }
            Effect::Examine => {
                let program = self.programs.vulkan.clone();
                let device = self.machine.setup().and_then(Selection::device).cloned();
                self.working = Some(Box::pin(async move {
                    let devices = server::devices(&program).await;
                    let device = device.unwrap_or_default();
                    let choose = move || gpu::choose(&devices, &device, gpu::in_registry);
                    let chosen = tokio::task::spawn_blocking(choose).await;
                    Got::Gpu(chosen.unwrap_or(Err(Trouble::UnknownGpu)))
                }));
            }
            Effect::FetchCuda { download } => {
                let found = self.files.cuda(download);
                self.working = Some(Box::pin(async move { Got::Cuda(found.await) }));
            }
            Effect::DropWork { download, for_good } => {
                self.working = None;
                if let Some(package) = download {
                    self.files.stop(package, for_good);
                }
            }
            Effect::Start(route) => self.launch(route),
            Effect::Kill => {
                self.lanes = Default::default();
                self.running = None;
                if let Some(server) = &mut self.server {
                    server.kill();
                }
            }
            Effect::Do(slot, task) => self.talk(slot, task),
            Effect::HangUp(slot) => self.lanes[slot] = Lane::default(),
            Effect::Look(slot) => {
                if let Some(running) = &self.running {
                    let llama = running.llama.clone();
                    self.lanes[slot].look = Some(Box::pin(async move { llama.look(slot).await }));
                }
            }
            Effect::Answer(job, answer) => {
                if let Some(asked) = self.asked.remove(&job) {
                    let answer = answer.map_err(|trouble| trouble.failure());
                    self.reply(asked.reply, answer);
                }
            }
            Effect::Prepared(result) => {
                let newest = (result != Err(Trouble::Superseded)).then(|| self.arriving.take());
                let result = result.map_err(|trouble| trouble.failure());
                self.failure = result.as_ref().err().cloned().map(Arc::new);
                let waiting = std::mem::take(&mut self.preparing);
                for reply in waiting.into_iter().chain(newest.flatten()) {
                    self.reply(reply, result.clone());
                }
            }
            Effect::Vacated(package, free) => {
                let waiting = std::mem::take(&mut self.vacating);
                let (told, waiting) = waiting
                    .into_iter()
                    .partition(|(asked, _)| *asked == package);
                self.vacating = waiting;
                let told: Vec<_> = told;
                for (_, reply) in told {
                    self.reply(reply, free);
                }
            }
            Effect::Recovered {
                trouble,
                route,
                reason,
            } => log::warn!(
                "[ManagedGemma] backend_fallback requested=gpu effective={} reason={} cause={}",
                route.as_str(),
                reason.as_str(),
                trouble.failure().code,
            ),
        }
    }

    fn launch(&mut self, route: Route) {
        let model = self.machine.setup().map_or(Model::E4b, Selection::model);
        let client = match self.clients.own_server() {
            Ok(client) => client.clone(),
            Err(_) => reqwest::Client::new(),
        };
        self.server = Some(Server::start(Plan {
            programs: self.programs.clone(),
            cuda: self.cuda.clone(),
            model,
            folder: self.folder.clone(),
            route,
            gpu: self.gpu.as_ref().map(|choice| choice.device.clone()),
            data: self.data.clone(),
            cache: self.cache.folder().to_owned(),
            client,
        }));
    }

    fn talk(&mut self, slot: SlotId, task: Task) {
        let Some(running) = &self.running else {
            return;
        };
        let llama = running.llama.clone();
        let asked = |job: &JobId| self.asked.get(job);
        let waiting: Waiting<(Heard, Option<String>)> = match &task {
            Task::Restore(prefix) => {
                let identity = identity(running, prefix);
                let known = self.cache.has(&identity, running.route);
                let file = cache::file_name(&identity, running.route);
                Box::pin(async move {
                    if known {
                        (llama.restore(slot, &file).await, None)
                    } else {
                        (Heard::Absent, None)
                    }
                })
            }
            Task::Prime(prefix) => {
                let prefix = prefix.clone();
                Box::pin(async move { (llama.prime(slot, &prefix.system).await, None) })
            }
            Task::Save(prefix) => {
                let file = cache::file_name(&identity(running, prefix), running.route);
                Box::pin(async move { (llama.save(slot, &file).await, None) })
            }
            Task::Template(job) => {
                let Some(asked) = asked(job) else { return };
                let (prefix, user) = (asked.job.prefix.clone(), asked.user.clone());
                Box::pin(async move {
                    match llama.template(&prefix.system, &user).await {
                        Ok(prompt) => (Heard::Done, Some(prompt)),
                        Err(trouble) => (Heard::Refused(trouble), None),
                    }
                })
            }
            Task::Complete(job) => {
                let Some(asked) = asked(job) else { return };
                let stream = asked.stream.then_some(running.route);
                let prompt = self.lanes[slot].prompt.take().unwrap_or_default();
                Box::pin(async move { (llama.complete(slot, &prompt, stream).await, None) })
            }
        };
        self.lanes[slot].talk = Some(Talk { task, waiting });
    }

    fn publish(&mut self) {
        let status = self.current();
        if self.files_changed.is_none() && matches!(self.machine.progress(), Progress::Getting(_)) {
            self.files_changed = Some(self.files.changed());
        }
        let shown = self.status.borrow().clone();
        if *shown == status {
            return;
        }
        let told = |status: &Status| {
            let failure = status.failure.as_ref().map(|failure| failure.id.clone());
            (
                status.stage.as_str(),
                status.route,
                status.reason,
                status.device_id.clone(),
                failure,
            )
        };
        if told(&shown) != told(&status) {
            tell(&status);
        }
        self.status.send_replace(Arc::new(status));
    }

    fn current(&self) -> Status {
        let outcome = self.machine.outcome();
        let stage = match outcome {
            _ if self.machine.is_preparing() => self.preparation(),
            Outcome::Failed(_) => Stage::Failed,
            Outcome::Cancelled => Stage::Cancelled,
            Outcome::None if self.machine.wanted().is_some() => Stage::Ready,
            Outcome::None => Stage::Idle,
        };
        let running = self.running.as_ref();
        let gpu = self.gpu.as_ref().filter(|_| running.is_some());
        Status {
            stage,
            selection: self.machine.wanted().map(|wanted| wanted.selection.clone()),
            serves: self
                .machine
                .serves()
                .map(|(selection, _)| selection.clone()),
            route: running.map(|running| running.route),
            device_id: running.and_then(|running| running.device.clone()),
            device_name: gpu.map(|choice| choice.device.name.clone()),
            reason: self.machine.reason().filter(|_| running.is_some()),
            failure: self.failure.clone().filter(|_| stage == Stage::Failed),
            blames_program_files: matches!(
                outcome,
                Outcome::Failed(trouble) if trouble.blames_program_files()
            ),
        }
    }

    fn preparation(&self) -> Stage {
        let setup = self.machine.setup();
        let found = |package| self.files.progress(package);
        match self.machine.progress() {
            Progress::Getting(Work::Model) => {
                match setup.and_then(|setup| found(setup.model().package())) {
                    Some(Found::Downloading { percent }) => Stage::Downloading { percent },
                    Some(Found::Working) => Stage::Preparing,
                    None => Stage::Checking,
                }
            }
            Progress::Getting(Work::Cuda) => match found(Package::LlamaCuda) {
                Some(Found::Downloading { percent }) => Stage::DownloadingRuntime { percent },
                _ => Stage::Preparing,
            },
            Progress::Off | Progress::Stopping => Stage::Checking,
            _ => Stage::Preparing,
        }
    }
}

fn identity(running: &Running, prefix: &Prefix) -> String {
    cache::identity(running.model, running.route, &running.profile, prefix)
}

fn tell(status: &Status) {
    if status.stage == Stage::Ready && status.serves.is_none() {
        return;
    }
    if !matches!(status.stage, Stage::Checking | Stage::Ready | Stage::Failed) {
        return;
    }
    let mut line = format!("[ManagedGemma] state={}", status.stage.as_str());
    let route = status.route.map(Route::as_str);
    let fields = [
        ("backend", status.selection.as_ref().map(Selection::backend)),
        ("effective", route),
        ("device", status.device_id.as_deref()),
        ("reason", status.reason.map(Reason::as_str)),
        (
            "cause",
            status.failure.as_ref().map(|failure| failure.code.as_str()),
        ),
    ];
    for (name, value) in fields {
        if let Some(value) = value {
            let _ = write!(line, " {name}={value}");
        }
    }
    if status.stage == Stage::Failed {
        log::error!("{line}");
    } else {
        log::info!("{line}");
    }
}

fn performance(route: Route, prefix: &Prefix, reply: &Reply) -> String {
    let mut line = format!(
        "[ManagedGemma][Performance] backend={} language_pair={}->{} prompt_tokens={}",
        route.as_str(),
        prefix.source,
        prefix.target,
        reply.prompt_tokens
    );
    if let Some(cached) = reply.cached_tokens {
        let _ = write!(line, " cached_prompt_tokens={cached}");
    }
    let _ = write!(
        line,
        " completion_tokens={} prompt_ms={:.3} generation_ms={:.3} generation_tps={:.3}",
        reply.completion_tokens, reply.prompt_ms, reply.generation_ms, reply.tokens_per_second
    );
    if route == Route::Cpu {
        for (name, count) in [("drafted", reply.drafted), ("accepted", reply.accepted)] {
            if let Some(count) = count {
                let _ = write!(line, " {name}_tokens={count}");
            }
        }
    }
    line
}
