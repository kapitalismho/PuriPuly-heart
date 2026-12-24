use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{Timestamp, Zoned};
use puripuly_base::{Clock, Failure};
use puripuly_child::{Child, End, News as ChildNews};
use puripuly_messages::photo::{FromPhoto, PhotoBackend, PrepareRequest, PreparedFiles, ToPhoto};
use puripuly_messages::to_line;
use puripuly_network::HttpClients;
use puripuly_secrets::SecretStore;
use puripuly_settings::{Keeper, Photo, PhotoCoordinates, PhotoState, inferred_coordinates};
use serde_json::{Map, Value};
use tempfile::TempDir;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::{AbortHandle, JoinHandle, JoinSet, spawn_blocking};
use tokio::time::{sleep, sleep_until, timeout};
use uuid::Uuid;

use crate::camera::{Watcher, pictures};
use crate::coordinates::Coordinates;
use crate::file::recycle;
use crate::fonts;
use crate::kept::{self, Keep};
use crate::machine::{Capture, Effect, Event, Machine, Plan, Route};
use crate::picture::Picture;
use crate::problem::Problem;
use crate::program::{Program, Start};
use crate::service::custom::{Server, measure};
use crate::service::relay::{Allowance, Line};
use crate::service::{AccessTokens, Exchange, Manner, Model, News, Service};
use crate::way::{self, Way};

const FOLDER: &str = "puripuly-photo-";
const CALIBRATION: &str = "photo-wrist-calibration.json";
const ALLOWANCE_WITHIN: Duration = Duration::from_secs(2);
const REMOVAL_TRIES: u32 = 10;
const REMOVED_AGAIN_AFTER: Duration = Duration::from_millis(200);
const CHILD: puripuly_child::Manner = puripuly_child::Manner {
    name: "photo process",
    below_normal: true,
    log: log::Level::Info,
};

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub photo: Photo,
    pub language: String,
    pub locale: String,
    pub chatgpt_signed_in: bool,
}

#[derive(Clone, Debug)]
pub struct Places {
    pub pictures: PathBuf,
    pub temporary: PathBuf,
    pub settings: PathBuf,
    pub fonts: PathBuf,
    pub runtime: PathBuf,
}

pub struct Setup {
    pub settings: Settings,
    pub saved: PhotoState,
    pub keeper: Keeper,
    pub secrets: SecretStore,
    pub http: HttpClients,
    pub managed: Option<Line>,
    pub chatgpt: Arc<dyn AccessTokens>,
    pub clock: Clock,
    pub program: Program,
    pub backend: PhotoBackend,
    pub places: Places,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    pub route: Option<&'static str>,
    pub remaining: Option<i64>,
    pub allowance: Option<i64>,
    pub helium_remaining: Option<i64>,
    pub coordinates: Option<&'static str>,
    pub testing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Calibration {
    Unavailable,
    Failed,
}

#[derive(Clone)]
pub struct PhotoHandle {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

type Tested = Result<&'static str, Calibration>;

enum Request {
    Configure(Settings),
    AccessChanged,
    Took(PathBuf),
    Status {
        refresh: bool,
        reply: oneshot::Sender<Status>,
    },
    Test(oneshot::Sender<Tested>),
    Close(oneshot::Sender<()>),
}

enum Told {
    Route {
        asked: u64,
        way: Result<Option<Way>, Failure>,
    },
    Found {
        camera: u64,
        capture: Capture,
    },
    CameraLost {
        camera: u64,
    },
    Allowance(Option<Allowance>, For),
    Measured(Result<Coordinates, Problem>),
    Prepared {
        photo: Uuid,
        attempt: u8,
        picture: Result<Picture, &'static str>,
    },
}

enum For {
    Capture,
    Status(oneshot::Sender<Status>),
}

struct Measuring {
    task: AbortHandle,
    server: Arc<Server>,
    replies: Vec<oneshot::Sender<Tested>>,
}

struct Fonts {
    language: Option<String>,
    fetching: Option<JoinHandle<()>>,
}

struct Owner {
    setup: Setup,
    machine: Machine,
    today: Date,
    told: UnboundedSender<Told>,
    status: watch::Sender<Status>,
    asked_way: u64,
    finding: bool,
    unreadable: bool,
    way: Option<Way>,
    route: u64,
    coordinates: Option<Coordinates>,
    early: Option<Capture>,
    early_requests: Vec<Request>,
    camera: Option<(u64, Watcher)>,
    cameras: u64,
    exchange: Option<Exchange>,
    child: Option<Child<String>>,
    folders: HashMap<Uuid, TempDir>,
    allowance: Option<(Allowance, Date)>,
    measuring: Option<Measuring>,
    fonts: Fonts,
    keeps: UnboundedSender<Keep>,
    chores: JoinSet<()>,
    closing: Vec<oneshot::Sender<()>>,
}

impl Places {
    pub fn new(settings: PathBuf, runtime: PathBuf) -> Self {
        Self {
            pictures: pictures(),
            temporary: std::env::temp_dir(),
            settings,
            fonts: fonts::folder(),
            runtime,
        }
    }
}

impl PhotoHandle {
    pub fn configure(&self, settings: Settings) {
        self.tell(Request::Configure(settings));
    }

    pub fn access_changed(&self) {
        self.tell(Request::AccessChanged);
    }

    pub fn took(&self, path: PathBuf) {
        self.tell(Request::Took(path));
    }

    pub async fn status(&self, refresh: bool) -> Status {
        let (reply, answer) = oneshot::channel();
        self.tell(Request::Status { refresh, reply });
        answer
            .await
            .unwrap_or_else(|_| self.status.borrow().clone())
    }

    pub async fn test_coordinates(&self) -> Result<&'static str, Calibration> {
        let (reply, answer) = oneshot::channel();
        self.tell(Request::Test(reply));
        answer.await.unwrap_or(Err(Calibration::Unavailable))
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn close(&self) {
        let (reply, answer) = oneshot::channel();
        self.tell(Request::Close(reply));
        let _ = answer.await;
    }

    fn tell(&self, request: Request) {
        let _ = self.requests.send(request);
    }
}

pub fn start(setup: Setup) -> PhotoHandle {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (status, watching) = watch::channel(Status::default());
    tokio::spawn(run(setup, inbox, status));
    PhotoHandle {
        requests,
        status: watching,
    }
}

fn pacific_day() -> Date {
    static PACIFIC: std::sync::LazyLock<TimeZone> = std::sync::LazyLock::new(|| {
        TimeZone::get("America/Los_Angeles").expect("the bundled time zones know Los Angeles")
    });
    Zoned::now().with_time_zone(PACIFIC.clone()).date()
}

fn utc_day() -> Date {
    Timestamp::now().to_zoned(TimeZone::UTC).date()
}

async fn run(mut setup: Setup, inbox: UnboundedReceiver<Request>, status: watch::Sender<Status>) {
    let (keeps, keeping) = kept::keeping(setup.keeper.clone());
    if setup.saved == PhotoState::default() {
        let settings = setup.places.settings.clone();
        let earlier = spawn_blocking(move || kept::earlier(&settings)).await;
        if let Ok(Some(earlier)) = earlier {
            setup.saved = earlier.clone();
            let _ = keeps.send(Keep::Earlier(earlier));
        }
    }
    let (told, news) = mpsc::unbounded_channel();
    let today = pacific_day();
    let language = setup.settings.language.as_str().into();
    let machine = Machine::new(today, kept::quota(&setup.saved), language);
    let fonts = Fonts {
        language: setup
            .settings
            .photo
            .enabled
            .then(|| setup.settings.language.clone()),
        fetching: None,
    };
    let mut owner = Owner {
        setup,
        machine,
        today,
        told,
        status,
        asked_way: 0,
        finding: false,
        unreadable: false,
        way: None,
        route: 0,
        coordinates: None,
        early: None,
        early_requests: Vec::new(),
        camera: None,
        cameras: 0,
        exchange: None,
        child: None,
        folders: HashMap::new(),
        allowance: None,
        measuring: None,
        fonts,
        keeps,
        chores: JoinSet::new(),
        closing: Vec::new(),
    };
    owner.follow_settings();
    owner.serve(inbox, news).await;
    let Owner {
        keeps,
        mut chores,
        closing,
        ..
    } = owner;
    while chores.join_next().await.is_some() {}
    drop(keeps);
    let _ = keeping.await;
    for reply in closing {
        let _ = reply.send(());
    }
}

fn capture_unavailable() {
    log::info!("[Photo] capture_unavailable failure_code=photo_capture_unavailable");
}

fn measures(photo: &Photo) -> bool {
    photo.coordinates == PhotoCoordinates::Auto && inferred_coordinates(&photo.model).is_none()
}

fn leads_elsewhere(before: &Photo, now: &Photo) -> bool {
    use puripuly_settings::PhotoRoute::{Custom, Gemini};
    before.route != now.route
        || now.route == Gemini && before.gemini_fallback != now.gemini_fallback
        || now.route == Custom
            && (before.base_url != now.base_url
                || before.model != now.model
                || before.coordinates != now.coordinates
                || before.extra_body != now.extra_body)
}

impl Owner {
    async fn serve(
        &mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut news: UnboundedReceiver<Told>,
    ) {
        while !self.machine.is_over() {
            let wake = self.machine.next_at();
            let wake = wake.map(|at| self.setup.clock.instant(at).into());
            let alarm = async {
                match wake {
                    Some(at) => sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            let child = async {
                match &mut self.child {
                    Some(child) => child.next().await,
                    None => std::future::pending().await,
                }
            };
            let service = async {
                match &mut self.exchange {
                    Some(exchange) => exchange.next().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(request) => self.asked(request),
                    None => self.close(),
                },
                Some(told) = news.recv() => self.told(told),
                said = child => self.renderer(said),
                heard = service => match heard {
                    Some(heard) => self.service(heard),
                    None => self.exchange = None,
                },
                () = alarm => self.apply(Event::Tick),
            }
            while self.chores.try_join_next().is_some() {}
            self.publish();
        }
    }

    fn asked(&mut self, request: Request) {
        if !self.closing.is_empty() && !matches!(request, Request::Close(_)) {
            return;
        }
        match request {
            Request::Configure(settings) => self.configure(settings),
            Request::AccessChanged => self.find_way(),
            Request::Took(path) => {
                if let Some((_, camera)) = &self.camera {
                    camera.named(path);
                }
            }
            Request::Close(reply) => {
                self.closing.push(reply);
                self.close();
            }
            early @ (Request::Status { .. } | Request::Test(_)) if self.finding => {
                self.early_requests.push(early);
            }
            Request::Status { refresh, reply } => self.tell_status(refresh, reply),
            Request::Test(reply) => self.test(reply),
        }
    }

    fn close(&mut self) {
        self.camera = None;
        self.early = None;
        self.early_requests.clear();
        self.stop_measuring();
        if let Some(fetching) = self.fonts.fetching.take() {
            fetching.abort();
        }
        self.apply(Event::Close);
    }

    fn configure(&mut self, settings: Settings) {
        let before = std::mem::replace(&mut self.setup.settings, settings);
        let now = &self.setup.settings;
        let elsewhere = leads_elsewhere(&before.photo, &now.photo);
        if before.language != now.language {
            let language = now.language.as_str().into();
            self.apply(Event::Language(language));
        }
        if elsewhere {
            self.leave_way();
        }
        self.follow_settings();
    }

    fn follow_settings(&mut self) {
        let enabled = self.setup.settings.photo.enabled;
        let language = enabled.then(|| self.setup.settings.language.clone());
        if self.fonts.language != language {
            self.fonts.language = language;
            self.fetch_fonts();
        }
        if !enabled {
            self.camera = None;
            self.leave_way();
        } else if self.camera.is_none() {
            self.watch_camera();
        }
        self.find_way();
    }

    fn watch_camera(&mut self) {
        self.cameras += 1;
        let camera = self.cameras;
        let (found, lost) = (self.told.clone(), self.told.clone());
        let watcher = Watcher::start(
            self.setup.places.pictures.clone(),
            self.setup.clock,
            move |capture| {
                let _ = found.send(Told::Found { camera, capture });
            },
            move |error| {
                log::warn!("photo_folder_watch_failed {error}");
                let _ = lost.send(Told::CameraLost { camera });
            },
        );
        match watcher {
            Ok(watcher) => self.camera = Some((camera, watcher)),
            Err(_) => capture_unavailable(),
        }
    }

    fn leave_way(&mut self) {
        self.early = None;
        self.way = None;
        self.coordinates = None;
        self.stop_measuring();
        self.apply(Event::Route(None));
    }

    fn find_way(&mut self) {
        self.asked_way += 1;
        self.finding = true;
        let asked = self.asked_way;
        let settings = &self.setup.settings;
        let found = way::find(
            settings.photo.clone(),
            self.setup.managed.is_some(),
            settings.chatgpt_signed_in,
            self.setup.secrets.clone(),
        );
        let told = self.told.clone();
        tokio::spawn(async move {
            let way = found.await;
            let _ = told.send(Told::Route { asked, way });
        });
    }

    fn follow_way(&mut self, found: Result<Option<Way>, Failure>) {
        self.finding = false;
        match found {
            Ok(way) => {
                self.unreadable = false;
                self.change_way(way);
            }
            Err(failure) => {
                if !std::mem::replace(&mut self.unreadable, true) {
                    log::warn!("[Photo] key failure_code=photo_key_unreadable: {failure}");
                }
            }
        }
        if let Some(capture) = self.early.take() {
            self.apply(Event::Captured(capture));
        }
        for request in std::mem::take(&mut self.early_requests) {
            self.asked(request);
        }
    }

    fn change_way(&mut self, way: Option<Way>) {
        let same = match (&self.way, &way) {
            (Some(known), Some(found)) => known.is(found),
            (known, found) => known.is_none() && found.is_none(),
        };
        if !same {
            self.stop_measuring();
            self.route += 1;
            self.coordinates = match &way {
                Some(Way::Custom(server)) => way::stated(&self.setup.settings.photo)
                    .or_else(|| kept::coordinates(&self.setup.saved, &server.identity)),
                _ => None,
            };
            self.way = way;
        }
        let plan = self.way.as_ref().map(Way::plan);
        let enabled = self.setup.settings.photo.enabled;
        let plan = plan.filter(|_| enabled);
        let route = plan.map(|plan| Route {
            number: self.route,
            plan,
        });
        self.apply(Event::Route(route));
    }

    fn told(&mut self, told: Told) {
        if !self.closing.is_empty() && !matches!(told, Told::Prepared { .. }) {
            return;
        }
        let current = self.camera.as_ref().map(|(camera, _)| *camera);
        match told {
            Told::Route { asked, way } if asked == self.asked_way => self.follow_way(way),
            Told::Found { camera, capture } if current == Some(camera) => {
                if self.finding {
                    self.early = Some(capture);
                } else {
                    self.apply(Event::Captured(capture));
                }
            }
            Told::CameraLost { camera } if current == Some(camera) => {
                self.camera = None;
                capture_unavailable();
            }
            Told::Route { .. } | Told::Found { .. } | Told::CameraLost { .. } => {}
            Told::Allowance(allowance, purpose) => {
                if let Some(allowance) = allowance {
                    self.allowance = Some((allowance, utc_day()));
                }
                match purpose {
                    For::Capture => {
                        let exhausted = allowance.is_some_and(|allowance| allowance.remaining == 0);
                        self.apply(Event::Allowance { exhausted });
                    }
                    For::Status(reply) => {
                        let mut status = self.current_status();
                        status.remaining = allowance.map(|allowance| allowance.remaining);
                        status.allowance = allowance.map(|allowance| allowance.daily);
                        let _ = reply.send(status);
                    }
                }
            }
            Told::Measured(measured) => self.measured(measured),
            Told::Prepared {
                photo,
                attempt,
                picture,
            } => self.apply(Event::Prepared {
                photo,
                attempt,
                picture: picture.map(Arc::new),
            }),
        }
    }

    fn uses_allowance(&self) -> bool {
        let plan = self.way.as_ref().map(Way::plan);
        matches!(
            plan,
            Some(
                Plan::Managed
                    | Plan::Gemini {
                        managed_fallback: true
                    }
            )
        )
    }

    fn known_allowance(&self) -> Option<Allowance> {
        let (allowance, day) = self.allowance?;
        (day == utc_day()).then_some(allowance)
    }

    fn current_status(&self) -> Status {
        let allowance = self.known_allowance().filter(|_| self.uses_allowance());
        let gemini = matches!(self.way, Some(Way::Gemini { .. }));
        Status {
            route: self.way.as_ref().map(Way::name),
            remaining: allowance.map(|allowance| allowance.remaining),
            allowance: allowance.map(|allowance| allowance.daily),
            helium_remaining: gemini.then(|| self.machine.helium_left().into()),
            coordinates: self.coordinates.map(Coordinates::as_str),
            testing: self.measuring.is_some(),
        }
    }

    fn publish(&self) {
        let status = self.current_status();
        self.status.send_if_modified(|known| {
            let changed = *known != status;
            if changed {
                *known = status;
            }
            changed
        });
    }

    fn tell_status(&mut self, refresh: bool, reply: oneshot::Sender<Status>) {
        self.turn_day();
        if refresh && self.uses_allowance() {
            self.ask_allowance(None, For::Status(reply));
        } else {
            let _ = reply.send(self.current_status());
        }
    }

    fn ask_allowance(&self, within: Option<Duration>, purpose: For) {
        let line = self.setup.managed.clone();
        let http = self.setup.http.clone();
        let told = self.told.clone();
        tokio::spawn(async move {
            let asking = async { line?.allowance(&http).await };
            let allowance = match within {
                Some(within) => timeout(within, asking).await.ok().flatten(),
                None => asking.await,
            };
            let _ = told.send(Told::Allowance(allowance, purpose));
        });
    }

    fn test(&mut self, reply: oneshot::Sender<Tested>) {
        let Some(Way::Custom(server)) = &self.way else {
            let _ = reply.send(Err(Calibration::Unavailable));
            return;
        };
        if !measures(&self.setup.settings.photo) {
            let _ = reply.send(Err(Calibration::Unavailable));
            return;
        }
        if let Some(measuring) = &mut self.measuring {
            measuring.replies.push(reply);
            return;
        }
        let server = Arc::clone(server);
        let (asked, http) = (Arc::clone(&server), self.setup.http.clone());
        let told = self.told.clone();
        let task = tokio::spawn(async move {
            let _ = told.send(Told::Measured(measure(&asked, &http).await));
        });
        self.measuring = Some(Measuring {
            task: task.abort_handle(),
            server,
            replies: vec![reply],
        });
    }

    fn stop_measuring(&mut self) {
        if let Some(measuring) = self.measuring.take() {
            measuring.task.abort();
            for reply in measuring.replies {
                let _ = reply.send(Err(Calibration::Failed));
            }
        }
    }

    fn measured(&mut self, measured: Result<Coordinates, Problem>) {
        let Some(measuring) = self.measuring.take() else {
            return;
        };
        if let Ok(coordinates) = measured {
            self.learned(&measuring.server, coordinates);
        }
        let answer = measured.map(Coordinates::as_str);
        for reply in measuring.replies {
            let _ = reply.send(answer.map_err(|_| Calibration::Failed));
        }
    }

    fn learned(&mut self, server: &Server, coordinates: Coordinates) {
        self.coordinates = Some(coordinates);
        let keep = || Keep::Coordinates {
            identity: server.identity.clone(),
            coordinates,
        };
        keep().into_state(&mut self.setup.saved);
        let _ = self.keeps.send(keep());
    }

    fn service(&mut self, news: News) {
        if let News::Learned(coordinates) = news {
            if let Some(Way::Custom(server)) = &self.way {
                let server = Arc::clone(server);
                self.learned(&server, coordinates);
            }
            return;
        }
        self.apply(Event::Service(news));
    }

    fn renderer(&mut self, said: ChildNews<String>) {
        let line = match said {
            ChildNews::Said(line) => line,
            ChildNews::Ended(end) => {
                self.child = None;
                match end {
                    End::NotFound(reason) => log::warn!(
                        "[Photo] renderer failure_code=photo_child_unavailable: {reason}"
                    ),
                    End::NotStarted(path, error) => log::warn!(
                        "[Photo] renderer failure_code=photo_child_start_failed: {}: {error}",
                        path.display()
                    ),
                    End::Exited(Some(0)) => {}
                    End::Exited(_) => {
                        log::warn!("[Photo] renderer failure_code=photo_child_exited");
                    }
                    End::Unconfirmed => {
                        log::warn!(
                            "[Photo] renderer failure_code=photo_child_termination_unconfirmed"
                        );
                    }
                }
                return self.apply(Event::Ended);
            }
        };
        let said = match serde_json::from_str::<FromPhoto>(&line) {
            Ok(said) => said,
            Err(error) => return log::warn!("photo_process_message_unreadable {error}"),
        };
        let event = match said {
            FromPhoto::Ready => Some(Event::Ready),
            FromPhoto::Pull { photo_id, .. } => photo_id.parse().ok().map(Event::Pulled),
            FromPhoto::Hidden { photo_id } => photo_id.parse().ok().map(Event::Hidden),
            FromPhoto::FirstBlockDrawn {
                photo_id,
                attempt_id,
                block_id,
            } => names(&photo_id, attempt_id).map(|(photo, attempt)| Event::Drawn {
                photo,
                attempt,
                block: block_id,
            }),
            FromPhoto::Prepared(files) => {
                self.load(files);
                None
            }
            FromPhoto::PrepareFailed {
                photo_id,
                attempt_id,
                code,
            } => names(&photo_id, attempt_id).map(|(photo, attempt)| {
                log::warn!("photo_preparation_failed reason={code}");
                Event::Prepared {
                    photo,
                    attempt,
                    picture: Err("photo_preparation_failed"),
                }
            }),
            FromPhoto::ImageTiming {
                photo_id,
                attempt_id,
                block_id,
                stage,
                duration_ms,
            } => {
                log::info!(
                    "[Photo] image_{stage} photo_id={photo_id} attempt_id={attempt_id} \
                     block_id={block_id} duration_ms={duration_ms:.3}"
                );
                None
            }
            FromPhoto::Interaction {
                photo_id,
                attempt_id,
                measured,
            } => {
                log::info!(
                    "[Photo] interaction photo_id={photo_id} attempt_id={attempt_id}{}",
                    interaction(&measured)
                );
                None
            }
            FromPhoto::StateReceived { revision, .. } => Some(Event::Seen(revision)),
            FromPhoto::ShutdownComplete
            | FromPhoto::DebugQuiescent { .. }
            | FromPhoto::DebugWristCalibrated { .. } => None,
        };
        if let Some(event) = event {
            self.apply(event);
        }
    }

    fn load(&self, files: PreparedFiles) {
        let Some((photo, attempt)) = names(&files.photo_id, files.attempt_id) else {
            return;
        };
        let Some(folder) = self.folders.get(&photo) else {
            return;
        };
        for (stage, took) in [
            ("decode", files.decode_ms),
            ("resize", files.resize_ms),
            ("jpeg", files.jpeg_ms),
        ] {
            log::info!(
                "[Photo] {stage} photo_id={photo} attempt_id={attempt} duration_ms={took:.3}"
            );
        }
        let folder = folder.path().to_path_buf();
        let told = self.told.clone();
        tokio::spawn(async move {
            let loaded = spawn_blocking(move || Picture::load(&files, &folder)).await;
            let _ = told.send(Told::Prepared {
                photo,
                attempt,
                picture: loaded.unwrap_or(Err("photo_prepared_image_unavailable")),
            });
        });
    }

    fn turn_day(&mut self) {
        let today = pacific_day();
        if today != self.today {
            self.today = today;
            self.machine
                .on_event(self.setup.clock.now(), Event::Day(today));
        }
    }

    fn apply(&mut self, event: Event) {
        self.turn_day();
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(self.setup.clock.now(), event) {
                self.carry_out(effect, &mut events);
            }
        }
    }

    fn show(&self) {
        if let Some(child) = &self.child {
            child.tell(to_line(&ToPhoto::Snapshot {
                revision: self.machine.revision(),
                photo: self.machine.shown(),
            }));
        }
    }

    fn carry_out(&mut self, effect: Effect, events: &mut VecDeque<Event>) {
        match effect {
            Effect::Show => self.show(),
            Effect::Note(line) => log::info!("{line}"),
            Effect::AskAllowance => match self.known_allowance() {
                Some(Allowance { remaining: 0, .. }) => {
                    events.push_back(Event::Allowance { exhausted: true });
                }
                _ => self.ask_allowance(Some(ALLOWANCE_WITHIN), For::Capture),
            },
            Effect::Open(model) => self.open(model, events),
            Effect::Ask(question) => {
                if let Some(exchange) = &mut self.exchange {
                    exchange.ask(question);
                }
            }
            Effect::Leave => self.exchange = None,
            Effect::StartRenderer => {
                let start = Start {
                    program: self.setup.program.clone(),
                    backend: self.setup.backend,
                    runtime: self.setup.places.runtime.clone(),
                    calibration: self.setup.places.settings.with_file_name(CALIBRATION),
                    fonts: self.setup.places.fonts.clone(),
                };
                self.child = Some(Child::start(CHILD, move || start.launch()));
            }
            Effect::CloseRenderer => {
                if let Some(child) = &mut self.child {
                    child.close();
                }
            }
            Effect::KillRenderer => {
                if let Some(child) = &mut self.child {
                    child.kill();
                }
            }
            Effect::Prepare { photo, attempt } => self.prepare(photo, attempt, events),
            Effect::Buzz {
                photo,
                attempt,
                block,
            } => {
                if let Some(child) = &self.child {
                    child.tell(to_line(&ToPhoto::Haptic {
                        photo_id: photo.to_string(),
                        attempt_id: attempt.into(),
                        block_id: block,
                    }));
                }
            }
            Effect::Keep(quota) => {
                let _ = self.keeps.send(Keep::Quota(quota));
            }
            Effect::Release {
                capture,
                translated,
            } => self.release(capture, translated),
        }
    }

    fn open(&mut self, model: Model, events: &mut VecDeque<Event>) {
        let managed = || self.setup.managed.clone().map(Service::Managed);
        let service = match (&self.way, model) {
            (Some(Way::Managed), _) | (Some(Way::Gemini { .. }), Model::Luna) => managed(),
            (Some(Way::ChatGpt), _) => Some(Service::ChatGpt(Arc::clone(&self.setup.chatgpt))),
            (Some(Way::OpenAi(key)), _) => Some(Service::OpenAi(key.clone())),
            (Some(Way::Gemini { key, .. }), model) => Some(Service::Google(key.clone(), model)),
            (Some(Way::Custom(server)), _) => {
                Some(Service::Custom(Arc::clone(server), self.coordinates))
            }
            (None, _) => None,
        };
        match service {
            Some(service) => {
                let http = self.setup.http.clone();
                self.exchange = Some(Exchange::open(service, http, Manner::default()));
            }
            None => events.push_back(Event::Service(News::Failed(Problem::REFUSED_KEY))),
        }
    }

    fn prepare(&mut self, photo: Uuid, attempt: u8, events: &mut VecDeque<Event>) {
        let mut failed = || {
            events.push_back(Event::Prepared {
                photo,
                attempt,
                picture: Err("photo_preparation_failed"),
            });
        };
        if self
            .fonts
            .fetching
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
        {
            self.fetch_fonts();
        }
        let folder = tempfile::Builder::new()
            .prefix(FOLDER)
            .tempdir_in(&self.setup.places.temporary);
        let (Ok(folder), Some(child), Some(shown)) = (folder, &self.child, self.machine.shown())
        else {
            return failed();
        };
        child.tell(to_line(&ToPhoto::Prepare(PrepareRequest {
            photo_id: shown.photo_id,
            attempt_id: attempt.into(),
            source_path: shown.path,
            output_dir: folder.path().display().to_string(),
            expected_file_id: shown.expected_file_id,
        })));
        self.folders.insert(photo, folder);
    }

    fn fetch_fonts(&mut self) {
        if let Some(fetching) = self.fonts.fetching.take() {
            fetching.abort();
        }
        if let Some(language) = &self.fonts.language {
            self.fonts.fetching = Some(tokio::spawn(fonts::provide(
                self.setup.http.clone(),
                self.setup.places.fonts.clone(),
                language.clone(),
                fonts::prefers_china(&self.setup.settings.locale),
            )));
        }
    }

    fn release(&mut self, capture: Capture, translated: bool) {
        let folder = self.folders.remove(&capture.photo).map(TempDir::keep);
        let recycles = translated && self.setup.settings.photo.delete_translated;
        if folder.is_none() && !recycles {
            return;
        }
        self.chores.spawn(async move {
            if let Some(folder) = folder {
                remove(folder).await;
            }
            if recycles {
                let recycled = spawn_blocking(move || recycle(&capture.path, capture.id)).await;
                if !recycled.unwrap_or(false) {
                    log::info!("translated_photo_not_recycled");
                }
            }
        });
    }
}

async fn remove(folder: PathBuf) {
    for _ in 0..REMOVAL_TRIES {
        match tokio::fs::remove_dir_all(&folder).await {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                sleep(REMOVED_AGAIN_AFTER).await;
            }
            _ => return,
        }
    }
    log::warn!("photo_temporary_files_not_removed");
}

fn names(photo: &str, attempt: u64) -> Option<(Uuid, u8)> {
    Some((photo.parse().ok()?, attempt.try_into().ok()?))
}

fn interaction(measured: &Map<String, Value>) -> String {
    let known = [
        "interaction",
        "reason",
        "hand",
        "facing_deg",
        "forward_deg",
        "distance_m",
        "progress",
        "duration_ms",
    ];
    let mut told = String::new();
    for (name, value) in measured {
        if !known.contains(&name.as_str()) {
            continue;
        }
        match value {
            Value::String(text) => told.push_str(&format!(" {name}={text}")),
            Value::Number(number) if number.is_f64() => {
                let number = number.as_f64().unwrap_or_default();
                told.push_str(&format!(" {name}={number:.3}"));
            }
            Value::Number(number) => told.push_str(&format!(" {name}={number}")),
            _ => {}
        }
    }
    told
}
