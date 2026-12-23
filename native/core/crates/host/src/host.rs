use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use puripuly_base::{Clock, Failure, FailureCategory, paths};
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{
    Channel, ClosingReason, CommandMessage, Feed, LaunchReport, Level, Map, to_line,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::attendance::{Attendance, Effect, Event, StopReason, Via};
use crate::diagnostics::{Diagnostics, Failures};
use crate::discover;
use crate::identity::Identity;
use crate::job;
use crate::line::{Lines, Wire};
use crate::log_file::Log;
use crate::ownership::{Found, Launching, Next, Phase, Refusal};
use crate::pipe;
use crate::server;
use crate::session::Client;
use crate::state::State;
use crate::stdio::{Input, Stdio};
use crate::window::CloseWindow;

const LAST_REQUESTS: Duration = Duration::from_secs(5);
const LAST_GOODBYES: Duration = Duration::from_secs(1);
const LOOK_AGAIN: Duration = Duration::from_millis(10);

#[derive(Clone, Debug, Default)]
pub struct HostConfig {
    pub settings: Option<PathBuf>,
    pub attended: bool,
    pub ready_file: Option<PathBuf>,
    pub retained_failures: Option<mpsc::UnboundedSender<Map>>,
}

pub type Follow = Pin<Box<dyn Future<Output = Result<mpsc::Receiver<Map>, RequestError>> + Send>>;
pub type Reply = Pin<Box<dyn Future<Output = Result<Map, RequestError>> + Send>>;

pub trait Handler: Send + Sync + 'static {
    fn prepare(&self) -> Pin<Box<dyn Future<Output = ()> + Send>>;
    fn notify(&self, event: HostEvent);
    fn request(&self, method: Method) -> Reply;
    fn follow(&self, wanted: Subscription) -> Follow;
}

#[derive(Clone, Debug, PartialEq)]
pub enum HostEvent {
    Joined(Client),
    Left(Client),
    FeedsChanged(Client),
    Command {
        client: Client,
        command: CommandMessage,
    },
    Cancel {
        client: Client,
        id: String,
    },
    StopListening,
    StopCore(StopReason),
}

pub enum Launch {
    Owner(Claim),
    Relay(Relay),
    Refused(Refusal),
}

pub struct Claim {
    inner: Arc<Inner>,
    ready_file: Option<PathBuf>,
    front: Option<Front>,
    attendance: mpsc::UnboundedReceiver<Event>,
    accepting: JoinHandle<()>,
    window: CloseWindow,
}

pub struct Host {
    inner: Arc<Inner>,
    accepting: JoinHandle<()>,
    front: Option<JoinHandle<()>>,
    attendance: JoinHandle<()>,
    window: CloseWindow,
}

pub struct Relay {
    front: Front,
    pipe: tokio::net::windows::named_pipe::NamedPipeClient,
    _window: CloseWindow,
}

struct Front {
    input: Input,
    output: tokio::fs::File,
    closed: oneshot::Receiver<()>,
}

pub(crate) struct Inner {
    pub(crate) identity: Identity,
    pub(crate) instance_id: String,
    pub(crate) state: State,
    pub(crate) phase: watch::Sender<Phase>,
    pub(crate) leaving: watch::Sender<bool>,
    pub(crate) clients_seen: AtomicU64,
    settings: PathBuf,
    attended: bool,
    log: Log,
    failures: Failures,
    handler: OnceLock<Arc<dyn Handler>>,
    clients: Mutex<Vec<Client>>,
    attendance: mpsc::UnboundedSender<Event>,
    working: watch::Sender<usize>,
}

pub(crate) struct Working(watch::Sender<usize>);

impl Drop for Working {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count -= 1);
    }
}

impl Inner {
    pub(crate) fn handler(&self) -> &dyn Handler {
        &**self
            .handler
            .get()
            .expect("clients are served only after the handler is known")
    }

    pub(crate) fn notify(&self, event: HostEvent) {
        self.handler().notify(event);
    }

    pub(crate) fn attend(&self, event: Event) {
        let _ = self.attendance.send(event);
    }

    pub(crate) fn clients(&self) -> MutexGuard<'_, Vec<Client>> {
        self.clients
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn working(&self) -> Working {
        self.working.send_modify(|count| *count += 1);
        Working(self.working.clone())
    }
}

impl Front {
    fn take() -> io::Result<Self> {
        let Stdio {
            input,
            output,
            closed,
        } = Stdio::take()?;
        Ok(Self {
            input,
            output,
            closed,
        })
    }

    async fn announce(&mut self, report: &LaunchReport) {
        let _ = Wire::new(&mut self.output, None)
            .send(to_line(report))
            .await;
    }
}

impl Host {
    pub async fn claim(config: HostConfig) -> io::Result<Launch> {
        let mut front = config.attended.then(Front::take).transpose()?;
        let launch = Self::try_claim(&config, &mut front).await;
        if let (Err(_), Some(front)) = (&launch, &mut front) {
            front.announce(&LaunchReport::failed("failed", None)).await;
        }
        launch
    }

    async fn try_claim(config: &HostConfig, front: &mut Option<Front>) -> io::Result<Launch> {
        job::end_children_with_this_process()?;
        job::run_at_full_speed();
        let settings = config
            .settings
            .clone()
            .unwrap_or_else(paths::default_settings);
        let identity = Identity::of(&settings)?;
        let (attendance, events) = mpsc::unbounded_channel();
        let ask = attendance.clone();
        let window = CloseWindow::open((!config.attended).then(|| {
            Box::new(move || {
                let _ = ask.send(Event::AskedToEnd);
            }) as Box<dyn Fn() + Send>
        }))?;
        let clock = Clock::default();
        let launching = Launching::new(config.attended, clock.now());
        let mut next = Next::Create;
        let mut owner = None;
        let mut created = None;
        loop {
            let found = match next {
                Next::Create => match pipe::listen(&identity, true) {
                    Ok(pipe) => {
                        created = Some(pipe);
                        Found::Created
                    }
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => Found::Taken,
                    Err(error) => return Err(error),
                },
                Next::Ask => {
                    let (found, answer) = discover::look(&identity.pipe).await;
                    owner = answer;
                    if found == Found::Gone {
                        tokio::time::sleep(LOOK_AGAIN).await;
                    }
                    found
                }
                Next::Own => break,
                Next::Relay => {
                    if let (Some(owner), Some(mut front)) = (owner, front.take()) {
                        let Ok(pipe) = pipe::connect(&identity.pipe, LAST_GOODBYES).await else {
                            front.announce(&LaunchReport::failed("busy", None)).await;
                            return Ok(Launch::Refused(Refusal::Busy));
                        };
                        front
                            .announce(&LaunchReport::running(owner.instance_id))
                            .await;
                        return Ok(Launch::Relay(Relay {
                            front,
                            pipe,
                            _window: window,
                        }));
                    }
                    return Ok(Launch::Refused(Refusal::Busy));
                }
                Next::Refuse(refusal) => {
                    if let Some(front) = front {
                        let reason = if refusal == Refusal::Busy {
                            "busy"
                        } else {
                            "failed"
                        };
                        front.announce(&LaunchReport::failed(reason, None)).await;
                    }
                    return Ok(Launch::Refused(refusal));
                }
            };
            next = launching.on_event(clock.now(), found);
        }
        let Some(pipe) = created else {
            return Err(io::ErrorKind::NotFound.into());
        };
        let instance_id = Uuid::new_v4().to_string();
        let diagnostics = Diagnostics::new(&instance_id, config.retained_failures.clone());
        let directory = match &config.settings {
            Some(settings) if config.attended => std::path::absolute(settings)?
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
            _ => paths::user_data(),
        };
        let trouble = diagnostics.clone();
        let log = Log::open(&directory, move |kind, error| {
            trouble.log_trouble(kind, error)
        })?;
        log.install();
        let inner = Arc::new(Inner {
            identity,
            instance_id,
            state: State::default(),
            phase: watch::channel(Phase::Starting).0,
            leaving: watch::channel(false).0,
            clients_seen: AtomicU64::new(0),
            settings,
            attended: config.attended,
            failures: Failures::new(diagnostics, log.clone()),
            log,
            handler: OnceLock::new(),
            clients: Mutex::default(),
            attendance,
            working: watch::channel(0).0,
        });
        let accepting = tokio::spawn(server::accept(inner.clone(), pipe));
        Ok(Launch::Owner(Claim {
            inner,
            ready_file: config.ready_file.clone(),
            front: front.take(),
            attendance: events,
            accepting,
            window,
        }))
    }

    pub fn state(&self) -> &State {
        &self.inner.state
    }

    pub fn level(&self, channel: Channel, level: &Level) {
        for client in self.inner.clients().iter() {
            client.level(channel, level);
        }
    }

    pub fn watched(&self, feed: Feed) -> bool {
        self.inner
            .clients()
            .iter()
            .any(|client| client.watches(feed))
    }

    pub fn stop_accepting(&self) {
        self.inner.phase.send_replace(Phase::Closing);
    }

    async fn say_goodbye(&self) {
        self.stop_accepting();
        self.inner.leaving.send_replace(true);
        for client in self.inner.clients().iter() {
            client.close(ClosingReason::Stopping);
        }
        let mut working = self.inner.working.subscribe();
        let _ = tokio::time::timeout(LAST_REQUESTS, working.wait_for(|count| *count == 0)).await;
        let _ = tokio::time::timeout(LAST_GOODBYES, async {
            while !self.inner.clients().is_empty() {
                tokio::time::sleep(LOOK_AGAIN).await;
            }
        })
        .await;
    }

    pub async fn finish(self) {
        self.say_goodbye().await;
        self.attendance.abort();
        if let Some(front) = self.front {
            front.abort();
        }
        self.accepting.abort();
        let _ = self.accepting.await;
        self.inner.log.close();
        drop(self.window);
    }
}

impl Claim {
    pub fn settings(&self) -> &Path {
        &self.inner.settings
    }

    pub fn instance_id(&self) -> &str {
        &self.inner.instance_id
    }

    pub fn attended(&self) -> bool {
        self.inner.attended
    }

    pub fn state(&self) -> State {
        self.inner.state.clone()
    }

    pub fn failures(&self) -> Failures {
        self.inner.failures.clone()
    }

    pub fn log(&self) -> Log {
        self.inner.log.clone()
    }

    pub async fn serve(self, handler: Arc<dyn Handler>) -> io::Result<Host> {
        let Self {
            inner,
            ready_file,
            front,
            attendance,
            accepting,
            window,
        } = self;
        if inner.handler.set(handler).is_err() {
            unreachable!("a claim is served once");
        }
        inner.phase.send_replace(Phase::Serving);
        log::info!(
            "[Lifecycle] started version={}",
            puripuly_messages::CORE_VERSION
        );
        let attendance = tokio::spawn(attend(inner.clone(), attendance));
        let front = match front {
            Some(mut front) => {
                front
                    .announce(&LaunchReport::ready(inner.instance_id.as_str()))
                    .await;
                Some(tokio::spawn(serve_front(inner.clone(), front)))
            }
            None => None,
        };
        let host = Host {
            inner,
            accepting,
            front,
            attendance,
            window,
        };
        if let Some(path) = &ready_file {
            let ready = json!({ "state": "ready", "instance_id": host.inner.instance_id });
            if let Err(error) = write_ready(path, &ready) {
                host.finish().await;
                return Err(error);
            }
        }
        Ok(host)
    }

    pub async fn fail(self, reason: &str, failure: &Failure) {
        let id = self
            .inner
            .failures
            .report(failure)
            .get("diagnostic_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        self.inner.phase.send_replace(Phase::Closing);
        if let Some(mut front) = self.front {
            front.announce(&LaunchReport::failed(reason, id)).await;
        }
        if let Some(path) = &self.ready_file {
            let failed = json!({
                "state": "failed",
                "reason": reason,
                "diagnostics": crate::diagnostics::failure_json(failure),
            });
            if let Err(error) = write_ready(path, &failed) {
                let mut failure = Failure::new(
                    "control.host",
                    "readiness",
                    "ready_file_failed",
                    FailureCategory::Persistence,
                );
                if let Some(error) = error.raw_os_error() {
                    failure = failure.with("winerror", error);
                }
                self.inner.failures.report(&failure);
            }
        }
        self.accepting.abort();
        let _ = self.accepting.await;
        self.inner.log.close();
        drop(self.window);
    }
}

impl Relay {
    pub async fn run(self) {
        let Self {
            front:
                Front {
                    mut input,
                    mut output,
                    ..
                },
            pipe,
            _window,
        } = self;
        let (mut from_owner, mut to_owner) = tokio::io::split(pipe);
        tokio::select! {
            _ = tokio::io::copy(&mut input, &mut to_owner) => {}
            _ = tokio::io::copy(&mut from_owner, &mut output) => {}
        }
    }
}

async fn serve_front(inner: Arc<Inner>, front: Front) {
    let closed = inner.clone();
    tokio::spawn(async move {
        let _ = front.closed.await;
        closed.attend(Event::InputClosed);
    });
    let lines = Lines::new(front.input);
    let wire = Wire::new(front.output, None);
    server::serve(&inner, lines, wire, Via::Input).await;
}

async fn attend(inner: Arc<Inner>, mut events: mpsc::UnboundedReceiver<Event>) {
    let clock = Clock::default();
    let mut attendance = Attendance::new(inner.attended, clock.now());
    loop {
        let wake = attendance.next_wake().map(|at| clock.instant(at).into());
        let event = tokio::select! {
            event = events.recv() => match event {
                Some(event) => event,
                None => return,
            },
            () = tokio::time::sleep_until(wake.unwrap_or_else(tokio::time::Instant::now)),
                if wake.is_some() => Event::Tick,
        };
        let Some(effect) = attendance.on_event(clock.now(), event) else {
            continue;
        };
        inner.notify(match effect {
            Effect::StopListening => {
                log::warn!("[Lifecycle] client_lost");
                HostEvent::StopListening
            }
            Effect::StopCore(reason) => {
                log::info!("[Lifecycle] stop reason={reason:?}");
                HostEvent::StopCore(reason)
            }
        });
    }
}

fn write_ready(path: &Path, status: &Value) -> io::Result<()> {
    let mut pending = path.as_os_str().to_owned();
    pending.push(format!(".{}.tmp", std::process::id()));
    std::fs::write(&pending, status.to_string())?;
    std::fs::rename(&pending, path)
}
