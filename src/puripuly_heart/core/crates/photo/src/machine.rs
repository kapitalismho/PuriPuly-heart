use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use jiff::civil::Date;
use puripuly_base::Time;
use puripuly_messages::photo::{
    MOST_BLOCKS, Photo as Shown, PhotoBlock, PhotoImage, PhotoPhase, PhotoPreparation,
};
use uuid::Uuid;

use crate::answer::{Answer, Found, Naming};
use crate::coordinates::Coordinates;
use crate::file::FileId;
use crate::picture::{Picture, Space};
use crate::problem::Problem;
use crate::service::{Model, News, Question};

pub const DAILY_HELIUM: u8 = 20;
pub const OFFERED_FOR: u64 = 10_000;
const KEPT_FOR: u64 = 600_000;
const OPENS_WITHIN: u64 = 10_000;
const PREPARES_WITHIN: u64 = 15_000;
const STARTS_WITHIN: u64 = 10_000;
const STOPS_WITHIN: u64 = 3_000;
const ANSWERS_WITHIN: u64 = 5_000;
const RESTS_FOR: u64 = 250;
const RESTARTS: u8 = 2;
const OPENING_TRIES: u8 = 2;
const MOST_UPLOADS: u8 = 2;
const MISPLACED: &str = "photo_coordinate_space_mismatch";
const TOO_LONG: &str = "photo_answer_too_long";
const NOT_PREPARED: &str = "photo_preparation_failed";
const HUNG: &str = "[Photo] renderer failure_code=photo_child_not_responding";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    pub photo: Uuid,
    pub path: Arc<Path>,
    pub id: FileId,
    pub length: u64,
    pub shutter_unix_ms: u64,
    pub offered_until: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Managed,
    ChatGpt,
    OpenAi,
    Custom,
    Gemini { managed_fallback: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub number: u64,
    pub plan: Plan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quota {
    pub day: Date,
    pub used: u8,
}

#[derive(Clone, Debug)]
pub enum Event {
    Route(Option<Route>),
    Language(Arc<str>),
    Day(Date),
    Captured(Capture),
    Allowance {
        exhausted: bool,
    },
    Service(News),
    Ready,
    Seen(u64),
    Pulled(Uuid),
    Hidden(Uuid),
    Drawn {
        photo: Uuid,
        attempt: u8,
        block: u64,
    },
    Prepared {
        photo: Uuid,
        attempt: u8,
        picture: Result<Arc<Picture>, &'static str>,
    },
    Ended,
    Tick,
    Close,
}

#[derive(Clone, Debug)]
pub enum Effect {
    Show,
    AskAllowance,
    Open(Model),
    Ask(Question),
    Leave,
    StartRenderer,
    CloseRenderer,
    KillRenderer,
    Prepare {
        photo: Uuid,
        attempt: u8,
    },
    Buzz {
        photo: Uuid,
        attempt: u8,
        block: u64,
    },
    Keep(Quota),
    Release {
        capture: Capture,
        translated: bool,
    },
    Note(String),
}

#[derive(Clone, Debug)]
enum Line {
    Closed,
    Opening { tries: u8, until: Time },
    Open,
    Asked,
}

#[derive(Clone, Debug)]
enum Preparation {
    NotAsked,
    Asked { until: Time },
    Ready(Arc<Picture>),
}

#[derive(Clone, Debug)]
struct Hearing {
    answer: Answer,
    space: Space,
    since: Time,
    day: Date,
    silent: bool,
}

#[derive(Clone, Debug)]
struct Photo {
    capture: Capture,
    phase: PhotoPhase,
    attempt: u8,
    uploads: u8,
    again: bool,
    visible: bool,
    accepted: Option<Time>,
    failure: Option<&'static str>,
    model: Model,
    line: Line,
    preparation: Preparation,
    language: Option<Arc<str>>,
    hearing: Option<Hearing>,
    boxes: BTreeMap<u64, PhotoPreparation>,
    blocks: Vec<PhotoBlock>,
    excluded: BTreeMap<u64, &'static str>,
    corrected: BTreeSet<u64>,
    drawn: bool,
    may_buzz: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Renderer {
    Off,
    Resting { until: Time },
    Starting { until: Time },
    Running,
    Stopping { kill_at: Option<Time> },
}

#[derive(Clone, Debug)]
pub struct Machine {
    route: Option<Route>,
    language: Arc<str>,
    today: Date,
    quota: Quota,
    photo: Option<Photo>,
    waiting: Option<Capture>,
    asking: bool,
    managed_again_at: Time,
    renderer: Renderer,
    restarts_left: u8,
    revision: u64,
    shown: Option<u64>,
    awaited: Option<(u64, Time)>,
    closing: bool,
    effects: Vec<Effect>,
}

impl Plan {
    fn fallback(self) -> Option<Model> {
        match self {
            Self::Gemini {
                managed_fallback: true,
            } => Some(Model::Luna),
            Self::Gemini {
                managed_fallback: false,
            } => Some(Model::FlashLite),
            _ => None,
        }
    }
}

impl Photo {
    fn new(capture: Capture, model: Model, phase: PhotoPhase) -> Self {
        Self {
            capture,
            phase,
            attempt: 0,
            uploads: 0,
            again: false,
            visible: false,
            accepted: None,
            failure: None,
            model,
            line: Line::Closed,
            preparation: Preparation::NotAsked,
            language: None,
            hearing: None,
            boxes: BTreeMap::new(),
            blocks: Vec::new(),
            excluded: BTreeMap::new(),
            corrected: BTreeSet::new(),
            drawn: false,
            may_buzz: false,
        }
    }

    fn gone_at(&self) -> Time {
        self.capture.offered_until.after(KEPT_FOR - OFFERED_FOR)
    }

    fn is_waiting(&self) -> bool {
        matches!(self.phase, PhotoPhase::Offer | PhotoPhase::Limited)
    }

    fn is_translated(&self) -> bool {
        matches!(
            self.phase,
            PhotoPhase::Completed | PhotoPhase::CompletedCorrected | PhotoPhase::Partial
        )
    }

    fn picture(&self) -> Option<&Arc<Picture>> {
        match &self.preparation {
            Preparation::Ready(picture) => Some(picture),
            _ => None,
        }
    }

    fn exclude(&mut self, index: u64, reason: &'static str) {
        self.excluded.insert(index, reason);
        self.boxes.remove(&index);
        self.corrected.remove(&index);
    }

    fn counts(&self) -> String {
        format!(
            "output_blocks={} corrected_blocks={} excluded_blocks={}",
            self.blocks.len(),
            self.corrected.len(),
            self.excluded.len()
        )
    }

    fn shown(&self) -> Shown {
        let capture = &self.capture;
        let picture = self.picture().filter(|_| self.language.is_some());
        Shown {
            photo_id: capture.photo.to_string(),
            path: capture.path.display().to_string(),
            file_size: capture.length,
            expected_file_id: capture.id.written(),
            shutter_unix_ms: capture.shutter_unix_ms,
            attempt_id: self.attempt.into(),
            target_language: self.language.as_deref().map(str::to_owned),
            phase: self.phase,
            offer_open: self.phase == PhotoPhase::Offer,
            visible: self.visible,
            image: picture.map(|picture| PhotoImage {
                path: picture.path.display().to_string(),
                width: picture.size[0],
                height: picture.size[1],
            }),
            preparations: self.boxes.values().cloned().collect(),
            blocks: self.blocks.clone(),
            excluded_blocks: self.excluded.keys().copied().collect(),
            failure_code: self.failure.map(str::to_owned),
            first_block_drawn: self.drawn,
        }
    }
}

fn logged(model: &str) -> &str {
    let known = [Model::Luna, Model::Helium, Model::FlashLite];
    if known.iter().any(|known| known.as_str() == model) {
        model
    } else {
        "unknown"
    }
}

impl Machine {
    pub fn new(today: Date, quota: Option<Quota>, language: Arc<str>) -> Self {
        let empty = Quota {
            day: today,
            used: 0,
        };
        Self {
            route: None,
            language,
            today,
            quota: quota
                .filter(|quota| quota.used <= DAILY_HELIUM)
                .unwrap_or(empty),
            photo: None,
            waiting: None,
            asking: false,
            managed_again_at: Time::ZERO,
            renderer: Renderer::Off,
            restarts_left: 0,
            revision: 0,
            shown: None,
            awaited: None,
            closing: false,
            effects: Vec::new(),
        }
    }

    pub fn helium_left(&self) -> u8 {
        if self.quota.day == self.today {
            DAILY_HELIUM - self.quota.used
        } else {
            DAILY_HELIUM
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn shown(&self) -> Option<Shown> {
        self.photo.as_ref().map(Photo::shown)
    }

    pub fn excluded(&self) -> impl Iterator<Item = (u64, &'static str)> {
        let photo = self.photo.iter();
        photo.flat_map(|photo| {
            photo
                .excluded
                .iter()
                .map(|(index, reason)| (*index, *reason))
        })
    }

    pub fn is_over(&self) -> bool {
        self.closing && self.renderer == Renderer::Off
    }

    pub fn next_at(&self) -> Option<Time> {
        let photo = self.photo.as_ref().map(|photo| {
            let line = match photo.line {
                Line::Opening { until, .. } => Some(until),
                _ => None,
            };
            let preparation = match photo.preparation {
                Preparation::Asked { until } => Some(until),
                _ => None,
            };
            let offer = photo.is_waiting().then_some(photo.capture.offered_until);
            let times = [Some(photo.gone_at()), line, preparation, offer];
            times.into_iter().flatten().min()
        });
        let renderer = match self.renderer {
            Renderer::Resting { until } | Renderer::Starting { until } => Some(until),
            Renderer::Stopping { kill_at } => kill_at,
            Renderer::Running => self.awaited.map(|(_, until)| until),
            Renderer::Off => None,
        };
        [photo.flatten(), renderer].into_iter().flatten().min()
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        match event {
            Event::Route(route) => self.route(route),
            Event::Language(language) => self.language = language,
            Event::Day(today) => self.today = today,
            Event::Captured(capture) => self.captured(now, capture),
            Event::Allowance { exhausted } => self.allowance(now, exhausted),
            Event::Service(news) => self.service(now, news),
            Event::Ready => {
                if matches!(self.renderer, Renderer::Starting { .. }) {
                    self.renderer = Renderer::Running;
                    if let Some((_, until)) = &mut self.awaited {
                        *until = now.after(ANSWERS_WITHIN);
                    }
                }
            }
            Event::Seen(revision) => {
                self.awaited = self.awaited.filter(|(shown, _)| *shown > revision);
            }
            Event::Pulled(photo) => self.pulled(now, photo),
            Event::Hidden(photo) => {
                if let Some(photo) = self.current(photo) {
                    photo.visible = false;
                    self.changed();
                }
            }
            Event::Drawn {
                photo,
                attempt,
                block,
            } => self.drawn(now, photo, attempt, block),
            Event::Prepared {
                photo,
                attempt,
                picture,
            } => self.prepared(now, photo, attempt, picture),
            Event::Ended => self.ended(now),
            Event::Tick => self.tick(now),
            Event::Close => self.close(now),
        }
        if self.awaited.is_none() {
            self.show(now);
        }
        std::mem::take(&mut self.effects)
    }

    fn does(&mut self, effect: Effect) {
        self.effects.push(effect);
    }

    fn changed(&mut self) {
        self.revision += 1;
    }

    fn has_renderer(&self) -> bool {
        matches!(self.renderer, Renderer::Starting { .. } | Renderer::Running)
    }

    fn show(&mut self, now: Time) {
        if self.has_renderer() && self.shown != Some(self.revision) {
            self.shown = Some(self.revision);
            self.awaited = Some((self.revision, now.after(ANSWERS_WITHIN)));
            self.does(Effect::Show);
        }
    }

    fn current(&mut self, id: Uuid) -> Option<&mut Photo> {
        self.photo
            .as_mut()
            .filter(|photo| photo.capture.photo == id)
    }

    fn note(&mut self, now: Time, stage: &str, more: &str) {
        let Some(photo) = &self.photo else {
            return;
        };
        let mut line = format!(
            "[Photo] {stage} photo_id={} attempt_id={}",
            photo.capture.photo, photo.attempt
        );
        if let Some(accepted) = photo.accepted {
            let _ = write!(line, " request_elapsed_ms={}.000", now.since(accepted));
        }
        if !more.is_empty() {
            let _ = write!(line, " {more}");
        }
        self.does(Effect::Note(line));
    }

    fn route(&mut self, route: Option<Route>) {
        let number = |route: Option<Route>| route.map(|route| route.number);
        if number(self.route) != number(route) {
            self.waiting = None;
            if self.photo.is_some() {
                self.retire();
                self.changed();
            }
        }
        self.route = route;
    }

    fn retire(&mut self) {
        let Some(photo) = self.photo.take() else {
            return;
        };
        if !matches!(photo.line, Line::Closed) {
            self.does(Effect::Leave);
        }
        self.does(Effect::Release {
            translated: photo.is_translated(),
            capture: photo.capture,
        });
    }

    fn captured(&mut self, now: Time, capture: Capture) {
        let newest = [
            self.photo.as_ref().map(|photo| &photo.capture),
            self.waiting.as_ref(),
        ];
        let newest = newest.into_iter().flatten();
        let newest = newest.map(|known| known.shutter_unix_ms).max();
        if self.closing
            || now >= capture.offered_until
            || newest.is_some_and(|newest| capture.shutter_unix_ms < newest)
        {
            return;
        }
        let Some(Route { plan, .. }) = self.route else {
            return;
        };
        let spent = plan.fallback() == Some(Model::Luna) && self.helium_left() == 0;
        if plan != Plan::Managed && !spent {
            return self.offer(now, capture, false);
        }
        if now < self.managed_again_at {
            return self.offer(now, capture, true);
        }
        if !spent {
            return self.offer(now, capture, false);
        }
        self.waiting = Some(capture);
        if !self.asking {
            self.asking = true;
            self.does(Effect::AskAllowance);
        }
    }

    fn allowance(&mut self, now: Time, exhausted: bool) {
        self.asking = false;
        if let Some(capture) = self.waiting.take()
            && now < capture.offered_until
        {
            self.offer(now, capture, exhausted);
        }
    }

    fn offer(&mut self, now: Time, capture: Capture, limited: bool) {
        let Some(Route { plan, .. }) = self.route else {
            return;
        };
        self.waiting = None;
        self.retire();
        let model = match plan {
            Plan::Managed | Plan::ChatGpt | Plan::OpenAi => Model::Luna,
            Plan::Custom => Model::Custom,
            Plan::Gemini { .. } if self.helium_left() > 0 => Model::Helium,
            Plan::Gemini { .. } => plan.fallback().unwrap_or(Model::FlashLite),
        };
        let phase = if limited {
            PhotoPhase::Limited
        } else {
            PhotoPhase::Offer
        };
        self.photo = Some(Photo::new(capture, model, phase));
        if !limited {
            self.open(now, 1);
        }
        self.changed();
        self.restarts_left = match self.renderer {
            Renderer::Resting { .. } => RESTARTS - 1,
            _ => RESTARTS,
        };
        if self.renderer == Renderer::Off {
            self.start_renderer(now);
        }
    }

    fn open(&mut self, now: Time, tries: u8) {
        if let Some(photo) = &mut self.photo {
            photo.line = Line::Opening {
                tries,
                until: now.after(OPENS_WITHIN),
            };
            let model = photo.model;
            self.does(Effect::Open(model));
        }
    }

    fn pulled(&mut self, now: Time, id: Uuid) {
        if !self.has_renderer() {
            return;
        }
        let Some(photo) = self.current(id) else {
            return;
        };
        match photo.phase {
            PhotoPhase::Offer if now < photo.capture.offered_until => {
                photo.attempt = 1;
                photo.phase = PhotoPhase::Preparing;
                photo.accepted = Some(now);
                photo.may_buzz = true;
                photo.visible = true;
                photo.preparation = Preparation::Asked {
                    until: now.after(PREPARES_WITHIN),
                };
                self.note(now, "accepted", "");
                self.changed();
                self.show(now);
                self.does(Effect::Prepare {
                    photo: id,
                    attempt: 1,
                });
            }
            _ if photo.attempt > 0 => {
                photo.visible = true;
                self.changed();
            }
            _ => {}
        }
    }

    fn prepared(
        &mut self,
        now: Time,
        id: Uuid,
        attempt: u8,
        picture: Result<Arc<Picture>, &'static str>,
    ) {
        let Some(photo) = self.current(id) else {
            return;
        };
        if photo.attempt != attempt || !matches!(photo.preparation, Preparation::Asked { .. }) {
            return;
        }
        match picture {
            Ok(picture) => {
                let told = format!(
                    "duration_ms={:.3} image_base64_bytes={}",
                    picture.preparation_ms,
                    picture.jpeg_base64.len()
                );
                photo.preparation = Preparation::Ready(picture);
                self.note(now, "preparation", &told);
                self.ask();
            }
            Err(_) => self.fail(now, NOT_PREPARED),
        }
    }

    fn ask(&mut self) {
        let language = self.language.clone();
        let Some(photo) = &mut self.photo else {
            return;
        };
        let (Line::Open, Some(picture)) = (&photo.line, photo.picture()) else {
            return;
        };
        let picture = picture.clone();
        let language = photo.language.get_or_insert(language).clone();
        photo.line = Line::Asked;
        self.changed();
        self.does(Effect::Ask(Question { picture, language }));
    }

    fn service(&mut self, now: Time, news: News) {
        let Some(photo) = &mut self.photo else {
            return;
        };
        match (&photo.line, news) {
            (Line::Opening { .. }, News::Opened { took_ms }) => {
                photo.line = Line::Open;
                self.note(now, "connection", &format!("duration_ms={took_ms:.3}"));
                self.ask();
            }
            (Line::Opening { tries, .. }, News::Failed(problem)) => {
                let tries = *tries;
                self.not_opened(now, tries, problem);
            }
            (Line::Asked, News::Sent(coordinates)) => self.sent(now, coordinates),
            (Line::Asked, News::Text(text)) => self.heard(now, &text),
            (Line::Asked, News::Finished { model, .. }) => self.answered(now, &model),
            (Line::Asked, News::Failed(problem)) => self.unanswered(now, problem),
            _ => {}
        }
    }

    fn fallback(&self) -> Option<Model> {
        self.route.and_then(|route| route.plan.fallback())
    }

    fn count(&mut self, day: Date, exhausted: bool) {
        if day != self.today {
            return;
        }
        if self.quota.day != day {
            self.quota = Quota { day, used: 0 };
        }
        if self.quota.used < DAILY_HELIUM {
            self.quota.used = if exhausted {
                DAILY_HELIUM
            } else {
                self.quota.used + 1
            };
            self.does(Effect::Keep(self.quota));
        }
    }

    fn not_opened(&mut self, now: Time, tries: u8, problem: Problem) {
        let fallback = self.fallback();
        let today = self.today;
        let Some(photo) = &mut self.photo else {
            return;
        };
        if photo.again {
            return self.fail_for(now, problem);
        }
        let helium = photo.model == Model::Helium;
        if fallback.is_some() && !helium {
            return self.fail_for(now, problem);
        }
        if helium
            && (problem.quota || problem == Problem::UNAVAILABLE)
            && let Some(fallback) = fallback
        {
            photo.model = fallback;
            if problem.quota {
                self.count(today, true);
            }
            return self.open(now, 1);
        }
        if problem.again && tries < OPENING_TRIES {
            self.open(now, tries + 1);
        } else {
            self.fail_for(now, problem);
        }
    }

    fn sent(&mut self, now: Time, coordinates: Option<Coordinates>) {
        let today = self.today;
        let Some(photo) = &mut self.photo else {
            return;
        };
        let (naming, space) = match coordinates {
            Some(coordinates) => (Naming::Any, Space::Server(coordinates)),
            None if photo.model.is_google() => {
                (Naming::Google, Space::Service(Coordinates::NormalizedYxyx))
            }
            None => (Naming::Pixels, Space::Service(Coordinates::PixelXyxy)),
        };
        photo.uploads += 1;
        photo.phase = PhotoPhase::Requesting;
        photo.hearing = Some(Hearing {
            answer: Answer::new(naming),
            space,
            since: now,
            day: today,
            silent: true,
        });
        let model = photo.model;
        if model == Model::Helium {
            self.count(today, false);
        }
        let model = logged(model.as_str());
        self.note(now, "request_sent", &format!("model={model}"));
        self.changed();
    }

    fn heard(&mut self, now: Time, text: &str) {
        let Some(photo) = &mut self.photo else {
            return;
        };
        let Some(hearing) = &mut photo.hearing else {
            return;
        };
        let elapsed = now.since(hearing.since);
        let first = std::mem::replace(&mut hearing.silent, false);
        let found = hearing.answer.read(text);
        let space = hearing.space;
        if first {
            self.note(now, "ttft", &format!("duration_ms={elapsed}.000"));
        }
        for found in found {
            let (Found::Box { index, .. }
            | Found::Source { index, .. }
            | Found::Block { index, .. }) = &found;
            if *index >= MOST_BLOCKS as u64 {
                return self.unanswered(now, Problem::last(TOO_LONG));
            }
            self.found(now, elapsed, space, found);
        }
    }

    fn found(&mut self, now: Time, elapsed: u64, space: Space, found: Found) {
        let Some(photo) = &mut self.photo else {
            return;
        };
        let Some(picture) = photo.picture().cloned() else {
            return;
        };
        let (Found::Box { index, .. } | Found::Source { index, .. } | Found::Block { index, .. }) =
            found;
        if photo.excluded.contains_key(&index) {
            return;
        }
        let mut corrected = false;
        let accepted = match found {
            Found::Box { bbox, .. } => picture.place(bbox, space).map(|placed| {
                corrected = placed.corrected;
                if corrected {
                    photo.corrected.insert(index);
                }
                photo.boxes.insert(
                    index,
                    PhotoPreparation {
                        block_id: index,
                        bbox: placed.bbox,
                        source: None,
                        source_line_count: None,
                    },
                );
                "bbox_ready"
            }),
            Found::Source { source, .. } if source.trim().is_empty() => Err("photo_source_empty"),
            Found::Source { source, .. } => {
                if let Some(place) = photo.boxes.get_mut(&index) {
                    place.source_line_count = Some(source.matches('\n').count() as u32 + 1);
                    place.source = Some(source);
                }
                Ok("source_ready")
            }
            Found::Block { block, .. } if block.translation.trim().is_empty() => {
                Err("photo_translation_empty")
            }
            Found::Block { block, .. } => {
                if let Some(place) = photo.boxes.get(&index) {
                    photo.blocks.push(PhotoBlock {
                        block_id: index,
                        bbox: place.bbox,
                        source: block.source,
                        layout: block.layout,
                        font: block.font,
                        translation: block.translation,
                    });
                }
                Ok("block_complete")
            }
        };
        let first = photo.blocks.len() == 1;
        match accepted {
            Ok(stage) => {
                if corrected {
                    self.note(now, "block_corrected", &format!("block_id={index}"));
                }
                if stage == "block_complete" && first {
                    self.note(now, "first_block", &format!("duration_ms={elapsed}.000"));
                }
                let told = format!("duration_ms={elapsed}.000 block_id={index}");
                self.note(now, stage, &told);
                self.changed();
            }
            Err(reason) => self.exclude(now, index, reason),
        }
    }

    fn exclude(&mut self, now: Time, index: u64, reason: &'static str) {
        if let Some(photo) = &mut self.photo {
            photo.exclude(index, reason);
            let told = format!("block_id={index} failure_code={reason}");
            self.note(now, "block_excluded", &told);
            self.changed();
        }
    }

    fn answered(&mut self, now: Time, model: &str) {
        let fallback = self.fallback();
        let Some(photo) = &mut self.photo else {
            return;
        };
        let Some(hearing) = &photo.hearing else {
            return;
        };
        if hearing.answer.finish().is_err() {
            return self.unanswered(now, Problem::last("photo_parse_failed"));
        }
        let elapsed = now.since(hearing.since);
        let model = if fallback.is_some() {
            photo.model.as_str()
        } else {
            logged(model)
        };
        let counts = photo.counts();
        let total = format!("duration_ms={elapsed}.000 model={model} {counts}");
        let (phase, outcome) = match (photo.blocks.is_empty(), photo.excluded.is_empty()) {
            (true, false) => {
                let misplaced = photo.excluded.values().any(|reason| *reason == MISPLACED);
                self.note(now, "total", &total);
                let code = if misplaced {
                    MISPLACED
                } else {
                    "photo_no_usable_blocks"
                };
                return self.unanswered(now, Problem::last(code));
            }
            (true, true) => (PhotoPhase::NoText, "no_text"),
            (false, false) => (PhotoPhase::Partial, "partial"),
            (false, true) if photo.corrected.is_empty() => (PhotoPhase::Completed, "completed"),
            (false, true) => (PhotoPhase::CompletedCorrected, "completed_corrected"),
        };
        photo.phase = phase;
        photo.line = Line::Closed;
        photo.hearing = None;
        self.does(Effect::Leave);
        self.note(now, "total", &total);
        self.note(now, "result", &format!("outcome={outcome} {counts}"));
        self.changed();
    }

    fn unanswered(&mut self, now: Time, problem: Problem) {
        let fallback = self.fallback();
        let today = self.today;
        let left = self.helium_left();
        let Some(photo) = &mut self.photo else {
            return;
        };
        let model = photo.model;
        let sent = photo.hearing.as_ref().map(|hearing| hearing.day);
        let told = format!(
            "failure_code={} model={}",
            problem.code,
            logged(model.as_str())
        );
        let helium = model == Model::Helium;
        let retry = problem.again
            && !photo.again
            && photo.uploads < MOST_UPLOADS
            && (fallback.is_none() || helium)
            && (sent.is_none() || model.is_google());
        let elsewhere =
            helium && photo.blocks.is_empty() && (problem.quota || problem == Problem::UNAVAILABLE);
        let spent = helium && (left == 0 || problem.quota);
        if !retry || spent && !elsewhere {
            self.note(now, "request_failed", &told);
            if helium && problem.quota {
                self.count(sent.unwrap_or(today), true);
            }
            return self.fail_for(now, problem);
        }
        if elsewhere && let Some(fallback) = fallback {
            photo.model = fallback;
        }
        self.note(now, "request_failed", &told);
        if helium && problem.quota {
            self.count(sent.unwrap_or(today), true);
        }
        if let Some(photo) = &mut self.photo {
            if sent.is_some() {
                photo.attempt += 1;
            }
            photo.again = true;
            photo.hearing = None;
            photo.boxes.clear();
            photo.blocks.clear();
            photo.excluded.clear();
            photo.corrected.clear();
            photo.drawn = false;
            photo.may_buzz = true;
            photo.phase = PhotoPhase::Preparing;
        }
        self.changed();
        self.open(now, 1);
    }

    fn fail_for(&mut self, now: Time, problem: Problem) {
        if let Some(wait) = problem.wait {
            self.managed_again_at = now.after(u64::try_from(wait.as_millis()).unwrap_or(u64::MAX));
        }
        self.fail(now, problem.code);
    }

    fn fail(&mut self, now: Time, code: &'static str) {
        let Some(photo) = &mut self.photo else {
            return;
        };
        photo.phase = PhotoPhase::Failed;
        photo.failure = Some(code);
        photo.hearing = None;
        photo.preparation = match std::mem::replace(&mut photo.preparation, Preparation::NotAsked) {
            Preparation::Ready(picture) => Preparation::Ready(picture),
            _ => Preparation::NotAsked,
        };
        if !matches!(
            std::mem::replace(&mut photo.line, Line::Closed),
            Line::Closed
        ) {
            self.effects.push(Effect::Leave);
        }
        let model = logged(photo.model.as_str());
        let whole: BTreeSet<_> = photo.blocks.iter().map(|block| block.block_id).collect();
        let begun = photo.boxes.keys().copied();
        let unfinished: Vec<_> = begun.filter(|index| !whole.contains(index)).collect();
        for index in unfinished {
            self.exclude(now, index, "photo_incomplete_block");
        }
        let told = format!("failure_code={code} model={model}");
        self.note(now, "failed", &told);
        self.changed();
    }

    fn drawn(&mut self, now: Time, id: Uuid, attempt: u8, block: u64) {
        if !self.has_renderer() {
            return;
        }
        let Some(photo) = self.current(id) else {
            return;
        };
        let known = photo.blocks.iter().any(|known| known.block_id == block);
        if photo.attempt != attempt || !known || photo.drawn || !photo.may_buzz {
            return;
        }
        photo.drawn = true;
        photo.may_buzz = false;
        self.note(now, "first_display", &format!("block_id={block}"));
        self.changed();
        self.show(now);
        self.does(Effect::Buzz {
            photo: id,
            attempt,
            block,
        });
    }

    fn start_renderer(&mut self, now: Time) {
        self.renderer = Renderer::Starting {
            until: now.after(STARTS_WITHIN),
        };
        self.shown = None;
        self.awaited = None;
        if let Some(photo) = &mut self.photo {
            photo.may_buzz &= photo.blocks.is_empty();
        }
        self.does(Effect::StartRenderer);
    }

    fn stop_renderer(&mut self, now: Time) {
        match self.renderer {
            Renderer::Starting { .. } | Renderer::Running => {
                self.show(now);
                self.renderer = Renderer::Stopping {
                    kill_at: Some(now.after(STOPS_WITHIN)),
                };
                self.does(Effect::CloseRenderer);
            }
            Renderer::Resting { .. } => self.renderer = Renderer::Off,
            Renderer::Off | Renderer::Stopping { .. } => {}
        }
    }

    fn kill_renderer(&mut self) {
        self.renderer = Renderer::Stopping { kill_at: None };
        self.does(Effect::KillRenderer);
    }

    fn ended(&mut self, now: Time) {
        if matches!(self.renderer, Renderer::Off | Renderer::Resting { .. }) {
            return;
        }
        if self
            .photo
            .as_ref()
            .is_some_and(|photo| matches!(photo.preparation, Preparation::Asked { .. }))
        {
            self.fail(now, NOT_PREPARED);
        }
        if self.closing || self.restarts_left == 0 {
            self.renderer = Renderer::Off;
            return;
        }
        let rest = RESTS_FOR * u64::from(RESTARTS + 1 - self.restarts_left);
        self.restarts_left -= 1;
        self.renderer = Renderer::Resting {
            until: now.after(rest),
        };
    }

    fn tick(&mut self, now: Time) {
        match self.renderer {
            Renderer::Resting { until } if now >= until => self.start_renderer(now),
            Renderer::Starting { until } if now >= until => self.stop_renderer(now),
            Renderer::Running if self.awaited.is_some_and(|(_, until)| now >= until) => {
                self.does(Effect::Note(HUNG.to_owned()));
                self.kill_renderer();
            }
            Renderer::Stopping {
                kill_at: Some(kill_at),
            } if now >= kill_at => self.kill_renderer(),
            _ => {}
        }
        let Some(photo) = &mut self.photo else {
            return;
        };
        if now >= photo.gone_at() {
            self.retire();
            return self.changed();
        }
        if photo.is_waiting() && now >= photo.capture.offered_until {
            photo.phase = PhotoPhase::Expired;
            if !matches!(
                std::mem::replace(&mut photo.line, Line::Closed),
                Line::Closed
            ) {
                self.does(Effect::Leave);
            }
            return self.changed();
        }
        if let Preparation::Asked { until } = photo.preparation
            && now >= until
        {
            self.fail(now, NOT_PREPARED);
            return self.stop_renderer(now);
        }
        if let Line::Opening { tries, until } = photo.line
            && now >= until
        {
            self.not_opened(now, tries, Problem::TIMEOUT);
        }
    }

    fn close(&mut self, now: Time) {
        self.closing = true;
        self.waiting = None;
        if self.photo.is_some() {
            self.retire();
            self.changed();
        }
        self.stop_renderer(now);
    }
}
