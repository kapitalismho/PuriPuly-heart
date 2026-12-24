use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use puripuly_audio::program::Gone;
use puripuly_base::{Failure, FailureCategory};
use puripuly_settings::ProcessTarget;
use tokio::sync::{mpsc, watch};
use windows::Win32::Foundation::{HANDLE, WAIT_EVENT, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForMultipleObjects};
use windows::core::Owned;

use crate::crowd::CrowdTracker;
use crate::files::{self, Candidate, candidates, newest, seconds, select};
use crate::game::{Found, Game, Scout};
use crate::line::{Line, screenshot};
use crate::room::RoomTracker;
use crate::status::{Crowd, Report, Sight, Status};
use crate::tail::{Followed, Shutter, Spot, Tail};

const STAND_IN: &str = "PURIPULY_STAND_IN_GAME";
const SURVEY_EVERY: Duration = Duration::from_secs(3);
const ROOM_EVERY: Duration = Duration::from_millis(500);
const PHOTO_EVERY: Duration = Duration::from_millis(250);
const QUIET: Duration = Duration::from_secs(2);
const EXITED: WAIT_EVENT = WAIT_EVENT(WAIT_OBJECT_0.0 + 1);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wanted {
    pub room: bool,
    pub photos: bool,
    pub program: Option<ProcessTarget>,
}

pub struct Setup {
    pub directory: PathBuf,
    pub program: String,
    pub wanted: Wanted,
}

impl Setup {
    pub fn new(wanted: Wanted) -> Self {
        Self {
            directory: files::log_directory(),
            program: std::env::var(STAND_IN)
                .unwrap_or_else(|_| puripuly_vrchat::VRCHAT_PROCESS.to_owned()),
            wanted,
        }
    }
}

struct Orders {
    wanted: Mutex<Option<Wanted>>,
    news: Owned<HANDLE>,
}

unsafe impl Send for Orders {}
unsafe impl Sync for Orders {}

impl Orders {
    fn set(&self, wanted: Option<Wanted>) {
        *self.wanted.lock().unwrap_or_else(PoisonError::into_inner) = wanted;
        if let Err(error) = unsafe { SetEvent(*self.news) } {
            log::error!("VRChat log reader could not be woken: {error}");
        }
    }

    fn get(&self) -> Option<Wanted> {
        self.wanted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[derive(Clone)]
pub struct SceneHandle {
    orders: Arc<Orders>,
    people: watch::Receiver<Option<u32>>,
    status: watch::Receiver<Status>,
}

pub fn start(setup: Setup) -> io::Result<(SceneHandle, mpsc::UnboundedReceiver<Report>)> {
    let news = unsafe { Owned::new(CreateEventW(None, false, false, None)?) };
    let orders = Arc::new(Orders {
        wanted: Mutex::new(Some(setup.wanted)),
        news,
    });
    let (reports, outbox) = mpsc::unbounded_channel();
    let (people, counted) = watch::channel(None);
    let (status, watched) = watch::channel(Status::default());
    let reader_orders = orders.clone();
    std::thread::Builder::new()
        .name("vrchat-log".to_owned())
        .spawn(move || {
            Reader {
                orders: reader_orders,
                directory: setup.directory,
                scout: Scout::new(setup.program),
                wanted: Wanted::default(),
                games: None,
                game: None,
                log: None,
                crowd: CrowdTracker::default(),
                changed_at: Instant::now(),
                room: None,
                sight: Sight::NOTHING,
                shutter: None,
                film: None,
                reports,
                people,
                status,
            }
            .run();
        })?;
    let handle = SceneHandle {
        orders,
        people: counted,
        status: watched,
    };
    Ok((handle, outbox))
}

impl SceneHandle {
    pub fn configure(&self, wanted: Wanted) {
        self.orders.set(Some(wanted));
    }

    pub fn people(&self) -> watch::Receiver<Option<u32>> {
        self.people.clone()
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn close(&self) {
        self.orders.set(None);
        let mut status = self.status.clone();
        while status.changed().await.is_ok() {}
    }
}

#[derive(Default)]
struct Reading {
    lines: Vec<Line>,
    pictures: Vec<(PathBuf, Spot)>,
}

impl Reading {
    fn each(&mut self) -> impl FnMut(&str, Spot) {
        |line, spot| {
            self.lines.extend(Line::read(line));
            self.pictures
                .extend(screenshot(line).map(|picture| (picture, spot)));
        }
    }
}

struct Log {
    candidate: Candidate,
    only: bool,
    tail: Tail,
}

struct Reader {
    orders: Arc<Orders>,
    directory: PathBuf,
    scout: Scout,
    wanted: Wanted,
    games: Option<usize>,
    game: Option<Game>,
    log: Option<Log>,
    crowd: CrowdTracker,
    changed_at: Instant,
    room: Option<RoomTracker>,
    sight: Sight,
    shutter: Option<Shutter>,
    film: Option<Tail>,
    reports: mpsc::UnboundedSender<Report>,
    people: watch::Sender<Option<u32>>,
    status: watch::Sender<Status>,
}

fn failure(operation: &str, code: &str) -> Failure {
    Failure::new(
        "vrchat_scene",
        operation,
        code,
        FailureCategory::Unavailable,
    )
    .with("phase", operation)
}

fn unreadable(error: &io::Error) -> Failure {
    failure("scene_log_read", "vrchat_scene_log_read_failed")
        .with("reason", error.kind().to_string())
        .with("errno", error.raw_os_error())
}

fn select_log(
    directory: &Path,
    game: &Game,
    ask_owner: bool,
) -> io::Result<(Option<Candidate>, bool)> {
    let started = game.started();
    let mut found = candidates(directory, started)?;
    let now = seconds(SystemTime::now());
    let selected = select(&found, started, now).cloned();
    if !ask_owner {
        return Ok((selected, false));
    }
    if selected.is_some() && found.len() == 1 {
        return Ok((selected, true));
    }
    found.retain(|candidate| {
        files::current(candidate, now)
            && File::open(&candidate.path).is_ok_and(|file| game.holds(&file))
    });
    match found.len() {
        0 => Ok((selected, false)),
        1 => Ok((found.pop(), true)),
        _ => Ok((selected, false)),
    }
}

impl Reader {
    fn run(mut self) {
        let mut survey_at = Instant::now();
        while let Some(wanted) = self.orders.get() {
            if wanted != self.wanted {
                self.want(wanted);
                survey_at = Instant::now();
            }
            if Instant::now() >= survey_at {
                self.survey();
                survey_at = Instant::now() + self.survey_every();
            } else {
                self.follow();
            }
            self.watch_film();
            self.tell();
            let pause = survey_at.saturating_duration_since(Instant::now());
            let pause = if self.shutter.is_some() {
                pause.min(PHOTO_EVERY)
            } else {
                pause
            };
            if self.exited_within(pause) {
                self.game_gone(Gone::Exited);
                self.tell();
                survey_at = Instant::now();
            }
        }
        self.show(Sight::NOTHING);
    }

    fn survey_every(&self) -> Duration {
        if self.wanted.room {
            ROOM_EVERY
        } else {
            SURVEY_EVERY
        }
    }

    fn exited_within(&self, pause: Duration) -> bool {
        let exit = self.game.as_ref().and_then(|game| game.exit.as_ref());
        let handles = [Some(&self.orders.news), exit].map(|handle| handle.map(|handle| **handle));
        let handles: Vec<_> = handles.into_iter().flatten().collect();
        let pause = pause.as_millis().try_into().unwrap_or(u32::MAX);
        unsafe { WaitForMultipleObjects(&handles, false, pause) == EXITED }
    }

    fn want(&mut self, wanted: Wanted) {
        let before = std::mem::replace(&mut self.wanted, wanted);
        if before.room != self.wanted.room {
            self.room = None;
            self.show(Sight::NOTHING);
            self.games = None;
            if self.wanted.room {
                self.log = None;
            }
        } else if self.wanted.room && self.selected(&before) != self.selected(&self.wanted) {
            self.replay();
        }
        if !self.wanted.photos {
            self.shutter = None;
            self.film = None;
        } else if self.shutter.is_none() {
            let logs = files::paths(&self.directory).unwrap_or_default();
            self.shutter = Some(Shutter::from_now(logs));
        }
    }

    fn selected<'a>(&self, wanted: &'a Wanted) -> Option<&'a ProcessTarget> {
        wanted
            .program
            .as_ref()
            .filter(|program| matches!(program, ProcessTarget::Vrchat(_)))
    }

    fn show(&mut self, sight: Sight) {
        if self.sight != sight {
            self.sight = sight.clone();
            let _ = self.reports.send(Report::Room(sight));
        }
    }

    fn lose_room(&mut self) {
        self.room = None;
        self.show_room(None);
    }

    fn show_room(&mut self, room: Option<Arc<crate::Room>>) {
        if self.wanted.room {
            let vrchat_required = self.games != Some(0) || self.selected(&self.wanted).is_some();
            self.show(Sight {
                room,
                vrchat_required,
            });
        }
    }

    fn replay(&mut self) {
        self.lose_room();
        self.log = None;
    }

    fn survey(&mut self) {
        let watched = match self.game.as_mut().and_then(|game| game.watch.as_mut()) {
            Some(watch) => match watch.gone() {
                Some(gone) => {
                    self.game_gone(gone);
                    false
                }
                None => true,
            },
            None => false,
        };
        if (self.wanted.room || !watched) && !self.look_for_game() {
            return;
        }
        let Some(game) = &self.game else { return };
        match select_log(&self.directory, game, self.wanted.room) {
            Ok((selected, only)) => {
                if self.wanted.room && !only {
                    self.lose_room();
                }
                if let Some(log) = &mut self.log {
                    log.only = only;
                }
                let changed = selected.filter(|selected| {
                    self.log.as_ref().is_none_or(|log| {
                        selected.path != log.candidate.path
                            && (only || selected.newer_than(&log.candidate))
                    })
                });
                match changed {
                    Some(selected) => {
                        self.leave_log();
                        self.begin(selected, only);
                    }
                    None => self.follow(),
                }
            }
            Err(error) => self.log_failed(&error),
        }
    }

    fn look_for_game(&mut self) -> bool {
        let games = match self.scout.look() {
            Ok(games) => games,
            Err(error) => {
                self.games = None;
                self.lose_room();
                if self.status.borrow().processes_seen != Some(false) {
                    let failure =
                        failure("process_enumeration", "vrchat_process_observation_failed")
                            .with("windows", format!("{:#010x}", error.code().0));
                    self.status.send_modify(|status| {
                        status.processes_seen = Some(false);
                        status.vrchat_present = None;
                        status.process_failure = Some(failure.id.clone());
                    });
                    let _ = self.reports.send(Report::Failed(failure));
                }
                return false;
            }
        };
        self.status.send_if_modified(|status| {
            let present = Some(games.newest.is_some());
            let changed = status.processes_seen != Some(true) || status.vrchat_present != present;
            status.processes_seen = Some(true);
            status.vrchat_present = present;
            status.process_failure = None;
            changed
        });
        let before = self.games.replace(games.count);
        if games.count != 1 {
            self.lose_room();
        } else if self.wanted.room && before != Some(1) {
            self.replay();
        }
        let Some(found) = games.newest else {
            self.end_game();
            return true;
        };
        if self
            .game
            .as_ref()
            .is_none_or(|game| game.found.instance != found.instance)
        {
            self.begin_game(found);
        }
        self.watch_game();
        true
    }

    fn begin_game(&mut self, found: Found) {
        self.end_game();
        self.game = Some(Game::new(found));
        self.changed_at = Instant::now();
    }

    fn watch_game(&mut self) {
        let Some(game) = self.game.as_mut().filter(|game| game.watch.is_none()) else {
            return;
        };
        match game.watch() {
            Ok(()) if self.wanted.room => self.replay(),
            Ok(()) => {}
            Err(gone) => self.game_gone(gone),
        }
    }

    fn game_gone(&mut self, gone: Gone) {
        self.games = None;
        self.scout.forget();
        self.lose_room();
        let Gone::Unknown(error) = gone else {
            self.status
                .send_modify(|status| status.vrchat_present = None);
            self.end_game();
            return;
        };
        if let Some(game) = &mut self.game {
            game.watch = None;
            game.exit = None;
            if std::mem::replace(&mut game.unwatchable, true) {
                return;
            }
            let failure = failure("process_watch", "vrchat_process_watch_failed")
                .with("windows", format!("{:#010x}", error.code().0));
            let _ = self.reports.send(Report::Failed(failure));
        }
    }

    fn end_game(&mut self) {
        self.game = None;
        self.replay();
        self.crowd = CrowdTracker::default();
        self.status
            .send_if_modified(|status| status.log_failure.take().is_some());
    }

    fn holds(&self, only: bool) -> impl Fn(&File) -> bool {
        let game = self.game.as_ref().filter(|_| self.wanted.room && only);
        move |file| game.is_some_and(|game| game.holds(file))
    }

    fn begin(&mut self, candidate: Candidate, only: bool) {
        self.lose_room();
        self.crowd.begin();
        self.changed_at = Instant::now();
        self.log = None;
        let path = candidate.path.clone();
        if let Some(shutter) = &mut self.shutter {
            shutter.restart(&candidate.path);
        }
        let mut reading = Reading::default();
        let opened = Tail::open(&candidate.path, 0, self.holds(only), reading.each());
        match opened {
            Ok(tail) => {
                self.log = Some(Log {
                    candidate,
                    only,
                    tail,
                });
                self.film = None;
                self.take_pictures(&path, reading.pictures);
                self.apply(&reading.lines, true);
            }
            Err(error) => self.log_failed(&error),
        }
    }

    fn leave_log(&mut self) {
        if let Some(mut log) = self.log.take() {
            let mut reading = Reading::default();
            let _ = log.tail.follow(|_| false, reading.each());
            self.take_pictures(log.tail.path(), reading.pictures);
        }
    }

    fn follow(&mut self) {
        let Some(mut log) = self.log.take() else {
            return;
        };
        let mut reading = Reading::default();
        let followed = log.tail.follow(self.holds(log.only), reading.each());
        match followed {
            Ok(Followed::Read) => {
                self.take_pictures(log.tail.path(), reading.pictures);
                self.log = Some(log);
                self.apply(&reading.lines, false);
            }
            Ok(Followed::Replaced) => self.begin(log.candidate, log.only),
            Err(error) => {
                self.log = Some(log);
                self.log_failed(&error);
            }
        }
    }

    fn apply(&mut self, lines: &[Line], replay: bool) {
        self.status
            .send_if_modified(|status| status.log_failure.take().is_some());
        let selected = self.selected(&self.wanted);
        let trusted = self.wanted.room
            && self.games == Some(1)
            && self.log.as_ref().is_some_and(|log| log.tail.owned())
            && self.game.as_ref().is_some_and(|game| {
                game.watch.is_some()
                    && (selected.is_none() || selected == game.found.target.as_ref())
            });
        let mut room = if trusted {
            Some(self.room.take().unwrap_or_default())
        } else {
            self.lose_room();
            None
        };
        for line in lines {
            self.crowd.on_line(line);
            if let Some(room) = &mut room {
                room.on_line(line);
                if !replay {
                    self.show_room(room.room());
                }
            }
        }
        if let Some(room) = room {
            if replay {
                self.show_room(room.room());
            }
            self.room = Some(room);
        }
        if replay || !lines.is_empty() {
            self.changed_at = Instant::now();
        }
        if self.changed_at.elapsed() >= QUIET {
            self.crowd.settle();
        }
    }

    fn log_failed(&mut self, error: &io::Error) {
        if self.wanted.room {
            self.replay();
        }
        self.crowd.lose();
        if self.status.borrow().log_failure.is_none() {
            let failure = unreadable(error);
            self.status
                .send_modify(|status| status.log_failure = Some(failure.id.clone()));
            let _ = self.reports.send(Report::Failed(failure));
        }
    }

    fn watch_film(&mut self) {
        if self.shutter.is_none() || self.log.is_some() {
            return;
        }
        let mut reading = Reading::default();
        let nobody = |_: &File| false;
        if let Some(mut film) = self.film.take() {
            let followed = film.follow(nobody, reading.each());
            self.take_pictures(film.path(), std::mem::take(&mut reading.pictures));
            self.film = matches!(followed, Ok(Followed::Read)).then_some(film);
        }
        if let Ok(Some(path)) = newest(&self.directory)
            && self.film.as_ref().is_none_or(|film| film.path() != path)
        {
            let from = self.shutter.as_mut().map_or(0, |shutter| {
                shutter.restart(&path);
                shutter.start(&path)
            });
            self.film = Tail::open(&path, from, nobody, reading.each()).ok();
            self.take_pictures(&path, reading.pictures);
        }
    }

    fn take_pictures(&mut self, log: &Path, pictures: Vec<(PathBuf, Spot)>) {
        let Some(shutter) = &mut self.shutter else {
            return;
        };
        for (picture, spot) in pictures {
            if shutter.is_new(log, spot) {
                let _ = self.reports.send(Report::Screenshot(picture));
            }
        }
    }

    fn tell(&mut self) {
        let crowd = match &self.game {
            Some(_) if self.status.borrow().processes_seen == Some(true) => self.crowd.crowd(),
            _ => Crowd::Unavailable,
        };
        let following = self.game.is_some();
        self.status.send_if_modified(|status| {
            let changed = status.crowd != crowd || status.following != following;
            status.crowd = crowd;
            status.following = following;
            changed
        });
        self.people.send_if_modified(|people| {
            let changed = *people != crowd.people();
            *people = crowd.people();
            changed
        });
    }
}
