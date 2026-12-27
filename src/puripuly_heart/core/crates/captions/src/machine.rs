use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_base::{Channel, Piece, Seen, Time, Turn, TurnId};
use puripuly_messages::renderer::{Calibration, FromRenderer, InteractionMode};

use crate::retry::Retry;
use crate::stage::{Picture, Stage, StageEffect, StageEvent};
use crate::status::{
    CalibrationEdit, Cause, Guide, GuideRequest, Lifecycle, Position, Report, Settings, Status,
    Target, TextScale, WindowSize,
};

pub const STARTUP_MS: u64 = 15_000;
pub const ANSWER_MS: u64 = 2_000;
pub const FAREWELL_MS: u64 = 3_000;
pub const RESTARTS: u64 = 3;
pub const HEALTHY_MS: u64 = 60_000;
pub const PAUSE_MS: u64 = 50;
pub const MOVE_REST_MS: u64 = 50;

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Set(bool),
    Configure(Settings),
    Lock(bool),
    ResetWindow,
    Calibrate(CalibrationEdit),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Command(Command),
    Turn(Arc<Turn>),
    Withdrawn(TurnId),
    Piece(Arc<Piece>),
    PieceFrozen { piece: TurnId, may_return: bool },
    PieceGone(TurnId),
    PiecesStopped,
    Guide(GuideRequest, Guide),
    GuidesChanged,
    NotStarted(Cause),
    Renderer(FromRenderer),
    Exited(Exit),
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Exit {
    Code(Option<i32>),
    Unconfirmed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub position: Option<Position>,
    pub size: WindowSize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowLook {
    pub background_alpha: f64,
    pub swap_languages: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Launch {
    SteamVr {
        compatibility: bool,
    },
    Desktop {
        locale: Arc<str>,
        place: Place,
        look: WindowLook,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub number: u64,
    pub picture: Picture,
    pub retry: Option<Retry>,
    pub calibration: Calibration,
    pub frontiers: Vec<(Channel, u64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Start(Launch),
    Move(Place),
    Look(WindowLook),
    Interaction(InteractionMode),
    Close,
    Kill,
    Read(GuideRequest),
    Report(Report),
    Failed(Cause),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unavailable;

#[derive(Clone, Debug, PartialEq)]
struct Run {
    target: Target,
    compatibility: bool,
    started: Time,
    ready: Option<Time>,
    sent: Option<(Picture, Calibration)>,
    retry: Option<Retry>,
    unanswered: Option<(u64, Time)>,
    whole: Vec<(TurnId, Arc<str>)>,
    applied: Vec<(TurnId, Arc<str>)>,
    drawing: BTreeMap<TurnId, Channel>,
    drawn: BTreeMap<TurnId, Channel>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Next {
    Start,
    Pause(u64),
    Fail(Cause),
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Off,
    Running(Box<Run>),
    Ending { next: Next, kill: Option<Time> },
    Paused { until: Time },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parting {
    Gone,
    Asked,
    Forced,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    settings: Settings,
    stage: Stage,
    wanted: bool,
    phase: Phase,
    cause: Option<Cause>,
    restarts: u64,
    fallback: Option<Cause>,
    reveal_retried: bool,
    locked: bool,
    moved: Option<(Time, Position)>,
    draft: Option<Calibration>,
    scenes: u64,
    whole: BTreeMap<TurnId, Arc<str>>,
}

impl Machine {
    pub fn new(settings: Settings) -> Self {
        Self {
            stage: Stage::new(settings.content, TextScale(settings.calibration.text_scale)),
            settings,
            wanted: false,
            phase: Phase::Off,
            cause: None,
            restarts: 0,
            fallback: None,
            reveal_retried: false,
            locked: false,
            moved: None,
            draft: None,
            scenes: 0,
            whole: BTreeMap::new(),
        }
    }

    pub fn accepts(&self, command: &Command) -> Result<(), Unavailable> {
        let accepted = match command {
            Command::Set(_) | Command::Configure(_) => true,
            Command::Lock(_) => self.ready_on(Target::Desktop),
            Command::ResetWindow => {
                self.settings.target == Target::Desktop || self.runs_on(Target::Desktop)
            }
            Command::Calibrate(edit) => edit.valid(),
        };
        accepted.then_some(()).ok_or(Unavailable)
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Command(Command::Set(true)) => self.switch_on(now, &mut effects),
            Event::Command(Command::Set(false)) => self.switch_off(now, &mut effects),
            Event::Command(Command::Configure(settings)) => {
                self.configure(now, settings, &mut effects)
            }
            Event::Command(Command::Lock(locked)) => {
                if self.ready_on(Target::Desktop) {
                    self.lock(locked, &mut effects);
                }
            }
            Event::Command(Command::ResetWindow) => self.reset_window(&mut effects),
            Event::Command(Command::Calibrate(edit)) => self.calibrate(now, edit, &mut effects),
            Event::Turn(turn) => {
                if self.accepting() {
                    self.stage(now, StageEvent::Turn(turn), &mut effects);
                } else {
                    self.stage.skip(&turn);
                }
            }
            Event::Withdrawn(turn) => self.stage(now, StageEvent::Withdrawn(turn), &mut effects),
            Event::Piece(piece) => {
                if self.accepting() {
                    self.stage(now, StageEvent::Piece(piece), &mut effects);
                }
            }
            Event::PieceFrozen { piece, may_return } => {
                let frozen = StageEvent::PieceFrozen { piece, may_return };
                self.stage(now, frozen, &mut effects);
            }
            Event::PieceGone(piece) => {
                self.whole.remove(&piece);
                self.stage(now, StageEvent::PieceGone(piece), &mut effects);
            }
            Event::PiecesStopped => self.stage(now, StageEvent::PiecesStopped, &mut effects),
            Event::Guide(request, guide) => {
                self.stage(now, StageEvent::Guide(request, guide), &mut effects)
            }
            Event::GuidesChanged => self.stage(now, StageEvent::GuidesChanged, &mut effects),
            Event::NotStarted(cause) => {
                if matches!(self.phase, Phase::Ending { .. }) {
                    self.exited(now, Exit::Code(None), &mut effects);
                } else {
                    self.fail(now, cause, Parting::Gone, &mut effects);
                }
            }
            Event::Renderer(message) => self.heard(now, message, &mut effects),
            Event::Exited(exit) => self.exited(now, exit, &mut effects),
            Event::Tick => {}
        }
        self.pass_time(now, &mut effects);
        self.tell_seen(&mut effects);
        effects
    }

    pub fn next_frame(&mut self, now: Time) -> Option<Frame> {
        let Phase::Running(run) = &mut self.phase else {
            return None;
        };
        if run.unanswered.is_some() {
            return None;
        }
        let picture = self.stage.picture();
        if let Some((shown, calibration)) = &run.sent
            && shown == picture
            && *calibration == self.settings.calibration
        {
            return None;
        }
        if let Some(retry) = &mut run.retry {
            let shown = run
                .sent
                .as_ref()
                .map_or(&[][..], |(shown, _)| &shown.blocks);
            retry.follow(shown, &picture.blocks);
        }
        self.scenes += 1;
        run.unanswered = Some((self.scenes, now));
        run.whole = self
            .stage
            .shown_whole()
            .map(|(id, text)| (id, text.clone()))
            .collect();
        run.drawing = picture
            .blocks
            .iter()
            .map(|block| (block.id.turn, block.channel))
            .collect();
        run.sent = Some((picture.clone(), self.settings.calibration.clone()));
        Some(Frame {
            number: self.scenes,
            picture: picture.clone(),
            retry: run.retry,
            calibration: self.settings.calibration.clone(),
            frontiers: self.stage.frontiers().collect(),
        })
    }

    pub fn next_wake(&self) -> Option<Time> {
        let phase = match &self.phase {
            Phase::Running(run) => run.deadline(),
            Phase::Ending { kill, .. } => *kill,
            Phase::Paused { until } => Some(*until),
            Phase::Off | Phase::Failed => None,
        };
        [phase, self.moved.map(|(at, _)| at), self.stage.next_wake()]
            .into_iter()
            .flatten()
            .min()
    }

    pub fn status(&self) -> Status {
        let lifecycle = self.lifecycle();
        let running = matches!(
            lifecycle,
            Lifecycle::Starting
                | Lifecycle::Recovering
                | Lifecycle::Connected
                | Lifecycle::Stopping
        );
        let current = match &self.phase {
            Phase::Running(run) => Some(run),
            _ => None,
        };
        let shown = current.filter(|run| run.ready.is_some());
        Status {
            wanted: self.wanted,
            attempting: match lifecycle {
                Lifecycle::Off | Lifecycle::Failed | Lifecycle::Stopping => None,
                _ => Some(current.map_or(self.target(), |run| run.target)),
            },
            effective: shown.map(|run| run.target),
            compatibility: shown
                .filter(|run| run.target == Target::SteamVr)
                .map(|run| run.compatibility),
            lifecycle,
            running,
            visible: shown.is_some(),
            cause: self.cause,
            failure: None,
            restarting: match self.phase {
                Phase::Paused { .. }
                | Phase::Ending {
                    next: Next::Pause(_),
                    ..
                } => self.wanted,
                _ => self.restarts > 0 && lifecycle == Lifecycle::Starting,
            },
            recovering: (lifecycle == Lifecycle::Recovering).then_some(Cause::WindowRevealLost),
            fallback: self.fallback,
            locked: self.locked,
            draft: self.draft.clone(),
        }
    }

    fn lifecycle(&self) -> Lifecycle {
        match &self.phase {
            Phase::Off => Lifecycle::Off,
            Phase::Failed => Lifecycle::Failed,
            Phase::Running(run) if run.ready.is_some() => Lifecycle::Connected,
            Phase::Ending { .. } if !self.wanted => Lifecycle::Stopping,
            Phase::Ending {
                next: Next::Fail(_),
                ..
            } => Lifecycle::Stopping,
            _ if self.reveal_retried => Lifecycle::Recovering,
            _ => Lifecycle::Starting,
        }
    }

    fn accepting(&self) -> bool {
        self.wanted && !matches!(self.phase, Phase::Failed)
    }

    fn target(&self) -> Target {
        if self.fallback.is_some() {
            Target::Desktop
        } else {
            self.settings.target
        }
    }

    fn runs_on(&self, target: Target) -> bool {
        matches!(&self.phase, Phase::Running(run) if run.target == target)
    }

    fn ready_on(&self, target: Target) -> bool {
        matches!(&self.phase, Phase::Running(run) if run.target == target && run.ready.is_some())
    }

    fn stage(&mut self, now: Time, event: StageEvent, effects: &mut Vec<Effect>) {
        let staged = self.stage.on_event(now, event);
        self.carry(staged, effects);
    }

    fn carry(&mut self, staged: Vec<StageEffect>, effects: &mut Vec<Effect>) {
        effects.extend(staged.into_iter().map(|effect| match effect {
            StageEffect::Read(request) => Effect::Read(request),
            StageEffect::Over(piece) => {
                self.whole.remove(&piece);
                Effect::Report(Report::Seen(piece, Seen::Over))
            }
        }));
    }

    fn tell_seen(&mut self, effects: &mut Vec<Effect>) {
        let applied = match &self.phase {
            Phase::Running(run) => &run.applied[..],
            _ => &[],
        };
        let whole: BTreeMap<_, _> = self
            .stage
            .shown_whole()
            .filter(|(id, text)| {
                applied
                    .iter()
                    .any(|(seen, words)| seen == id && words == *text)
            })
            .map(|(id, text)| (id, text.clone()))
            .collect();
        for id in self.whole.keys().filter(|id| !whole.contains_key(id)) {
            effects.push(Effect::Report(Report::Seen(*id, Seen::Partly)));
        }
        for (id, text) in &whole {
            if self.whole.get(id) != Some(text) {
                effects.push(Effect::Report(Report::Seen(*id, Seen::Whole(text.clone()))));
            }
        }
        self.whole = whole;
    }

    fn switch_on(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let given_up = matches!(
            self.phase,
            Phase::Failed
                | Phase::Ending {
                    next: Next::Fail(_),
                    ..
                }
        );
        let newly = !self.wanted || given_up;
        self.wanted = true;
        if !newly {
            return;
        }
        self.fallback = None;
        self.restarts = 0;
        self.reveal_retried = false;
        match &mut self.phase {
            Phase::Ending { next, .. } => *next = Next::Start,
            _ => self.start(now, effects),
        }
    }

    fn switch_off(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.wanted = false;
        self.fallback = None;
        self.reveal_retried = false;
        let cleared = self.stage.clear();
        self.carry(cleared, effects);
        match self.phase {
            Phase::Running(_) => self.part(now, Next::Start, Parting::Asked, effects),
            Phase::Ending { .. } => {}
            Phase::Off | Phase::Paused { .. } | Phase::Failed => self.phase = Phase::Off,
        }
    }

    fn start(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let target = self.target();
        let compatibility = target == Target::SteamVr && self.settings.compatibility;
        effects.push(Effect::Start(match target {
            Target::SteamVr => Launch::SteamVr { compatibility },
            Target::Desktop => Launch::Desktop {
                locale: self.settings.locale.clone(),
                place: self.place(),
                look: self.window_look(),
            },
        }));
        self.phase = Phase::Running(Box::new(Run {
            target,
            compatibility,
            started: now,
            ready: None,
            sent: None,
            retry: compatibility.then(Retry::default),
            unanswered: None,
            whole: Vec::new(),
            applied: Vec::new(),
            drawing: BTreeMap::new(),
            drawn: BTreeMap::new(),
        }));
    }

    fn part(&mut self, now: Time, next: Next, parting: Parting, effects: &mut Vec<Effect>) {
        self.locked = false;
        self.moved = None;
        match parting {
            Parting::Gone => self.go_on(now, next, effects),
            Parting::Asked => {
                effects.push(Effect::Close);
                self.phase = Phase::Ending {
                    next,
                    kill: Some(now.after(FAREWELL_MS)),
                };
            }
            Parting::Forced => {
                effects.push(Effect::Kill);
                self.phase = Phase::Ending { next, kill: None };
            }
        }
    }

    fn go_on(&mut self, now: Time, next: Next, effects: &mut Vec<Effect>) {
        if !self.wanted {
            self.phase = Phase::Off;
            return;
        }
        match next {
            Next::Start => self.start(now, effects),
            Next::Pause(pause) => {
                self.phase = Phase::Paused {
                    until: now.after(pause),
                }
            }
            Next::Fail(cause) => {
                self.cause = Some(cause);
                self.reveal_retried = false;
                self.phase = Phase::Failed;
            }
        }
    }

    fn fail(&mut self, now: Time, cause: Cause, parting: Parting, effects: &mut Vec<Effect>) {
        let Phase::Running(run) = &self.phase else {
            return;
        };
        let mut parting = parting;
        let next = match run.ready {
            Some(ready) => {
                if now.since(ready) >= HEALTHY_MS {
                    self.restarts = 0;
                }
                if self.restarts < RESTARTS {
                    self.restarts += 1;
                    Next::Pause(PAUSE_MS * self.restarts)
                } else {
                    Next::Fail(cause)
                }
            }
            None if run.target == Target::Desktop
                && cause == Cause::WindowRevealLost
                && !self.reveal_retried =>
            {
                self.reveal_retried = true;
                Next::Start
            }
            None if run.target == Target::SteamVr
                && matches!(cause, Cause::SteamVrNotRunning | Cause::SteamVrNotInstalled) =>
            {
                self.fallback = Some(cause);
                if parting == Parting::Asked {
                    parting = Parting::Forced;
                }
                Next::Start
            }
            None => Next::Fail(cause),
        };
        effects.push(Effect::Failed(cause));
        self.part(now, next, parting, effects);
    }

    fn heard(&mut self, now: Time, message: FromRenderer, effects: &mut Vec<Effect>) {
        let Phase::Running(run) = &mut self.phase else {
            return;
        };
        match message {
            FromRenderer::Ready => {
                run.ready.get_or_insert(now);
                self.cause = None;
                self.reveal_retried = false;
            }
            FromRenderer::Applied { scene } => {
                if run.unanswered.is_some_and(|(number, _)| number == scene) {
                    run.unanswered = None;
                    run.applied = std::mem::take(&mut run.whole);
                    let before = std::mem::take(&mut run.drawn);
                    run.drawn = std::mem::take(&mut run.drawing);
                    let new = run.drawn.iter().filter(|(id, _)| !before.contains_key(id));
                    effects.extend(
                        new.map(|(id, channel)| Effect::Report(Report::Drawn(*id, *channel))),
                    );
                }
            }
            FromRenderer::Failed(failure) => {
                self.fail(
                    now,
                    Cause::parse(failure.reason.as_str()),
                    Parting::Asked,
                    effects,
                );
            }
            FromRenderer::Stopped { .. } => {
                self.switch_off(now, effects);
            }
            FromRenderer::Moved(bounds) => {
                if run.target == Target::Desktop && !self.locked {
                    self.moved = Some((
                        now.after(MOVE_REST_MS),
                        Position {
                            x: bounds.x,
                            y: bounds.y,
                        },
                    ));
                }
            }
            FromRenderer::Interaction(interaction) => {
                if run.target == Target::Desktop {
                    self.locked = interaction.mode == InteractionMode::PassThrough;
                }
            }
        }
    }

    fn exited(&mut self, now: Time, exit: Exit, effects: &mut Vec<Effect>) {
        match &self.phase {
            Phase::Ending { next, .. } => {
                let next = *next;
                let next = if exit == Exit::Unconfirmed {
                    effects.push(Effect::Failed(Cause::TerminationUnconfirmed));
                    Next::Fail(Cause::TerminationUnconfirmed)
                } else {
                    next
                };
                self.go_on(now, next, effects);
            }
            Phase::Running(run) => {
                let cause = match (run.ready, exit) {
                    (Some(_), _) => Cause::RuntimeCrashed,
                    (None, Exit::Code(Some(10))) => Cause::ContractMismatch,
                    (None, Exit::Code(Some(20))) => Cause::OpenVrInitFailed,
                    (None, Exit::Code(Some(21))) => Cause::RendererInitFailed,
                    (None, _) => Cause::Unknown,
                };
                self.fail(now, cause, Parting::Gone, effects);
            }
            Phase::Off | Phase::Paused { .. } | Phase::Failed => {}
        }
    }

    fn pass_time(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.stage(now, StageEvent::Tick, effects);
        if let Some((at, position)) = self.moved
            && at <= now
        {
            self.moved = None;
            self.settings.window.position = Some(position);
            effects.push(Effect::Report(Report::WindowMoved(Some(position))));
        }
        match &mut self.phase {
            Phase::Running(run) if run.deadline().is_some_and(|deadline| deadline <= now) => {
                let cause = if run.ready.is_some() {
                    Cause::NativeAcceptanceTimeout
                } else {
                    Cause::StartupTimeout
                };
                self.fail(now, cause, Parting::Forced, effects);
            }
            Phase::Ending { kill, .. } if kill.is_some_and(|kill| kill <= now) => {
                *kill = None;
                effects.push(Effect::Kill);
            }
            Phase::Paused { until } if *until <= now => self.start(now, effects),
            _ => {}
        }
    }

    fn configure(&mut self, now: Time, settings: Settings, effects: &mut Vec<Effect>) {
        let before = std::mem::replace(&mut self.settings, settings);
        if before.content != self.settings.content {
            self.stage(now, StageEvent::Content(self.settings.content), effects);
        }
        self.scale(now, &before.calibration, effects);
        let active = matches!(
            self.phase,
            Phase::Running(_) | Phase::Ending { .. } | Phase::Paused { .. }
        );
        if before.target != self.settings.target {
            self.fallback = None;
            if self.wanted && active {
                self.switch_off(now, effects);
            }
            return;
        }
        if self.runs_on(Target::SteamVr) && before.compatibility != self.settings.compatibility {
            self.part(now, Next::Start, Parting::Asked, effects);
            return;
        }
        if !self.runs_on(Target::Desktop) {
            return;
        }
        if before.window.size != self.settings.window.size {
            self.moved = None;
            let (width, height) = before.window.size.pixels();
            let (new_width, new_height) = self.settings.window.size.pixels();
            self.settings.window.position = before.window.position.map(|position| Position {
                x: position.x + (width - new_width) / 2.0,
                y: position.y + (height - new_height) / 2.0,
            });
            effects.push(Effect::Move(self.place()));
            if let Some(position) = self.settings.window.position {
                effects.push(Effect::Report(Report::WindowMoved(Some(position))));
            }
        }
        if before.window.background_alpha != self.settings.window.background_alpha
            || before.window.swap_languages != self.settings.window.swap_languages
        {
            effects.push(Effect::Look(self.window_look()));
        }
    }

    fn lock(&mut self, locked: bool, effects: &mut Vec<Effect>) {
        self.locked = locked;
        effects.push(Effect::Interaction(if locked {
            InteractionMode::PassThrough
        } else {
            InteractionMode::Edit
        }));
    }

    fn reset_window(&mut self, effects: &mut Vec<Effect>) {
        self.moved = None;
        self.settings.window.position = None;
        effects.push(Effect::Report(Report::WindowMoved(None)));
        if self.runs_on(Target::Desktop) {
            self.lock(false, effects);
            effects.push(Effect::Move(self.place()));
        }
    }

    fn scale(&mut self, now: Time, before: &Calibration, effects: &mut Vec<Effect>) {
        let scale = TextScale(self.settings.calibration.text_scale);
        if TextScale(before.text_scale) != scale {
            self.stage(now, StageEvent::TextScale(scale), effects);
        }
    }

    fn calibrate(&mut self, now: Time, edit: CalibrationEdit, effects: &mut Vec<Effect>) {
        if edit == CalibrationEdit::Apply {
            if let Some(calibration) = self.draft.take() {
                let before = std::mem::replace(&mut self.settings.calibration, calibration.clone());
                self.scale(now, &before, effects);
                effects.push(Effect::Report(Report::Calibrated(calibration)));
            }
            return;
        }
        let draft = self
            .draft
            .get_or_insert_with(|| self.settings.calibration.clone());
        match edit {
            CalibrationEdit::Begin | CalibrationEdit::Apply => {}
            CalibrationEdit::Anchor(anchor) => draft.anchor = anchor,
            CalibrationEdit::OffsetX(value) => draft.offset_x = value,
            CalibrationEdit::OffsetY(value) => draft.offset_y = value,
            CalibrationEdit::Distance(value) => draft.distance = value,
            CalibrationEdit::TextScale(value) => draft.text_scale = value,
            CalibrationEdit::BackgroundAlpha(value) => draft.background_alpha = value,
            CalibrationEdit::Cancel => self.draft = None,
        }
    }

    fn place(&self) -> Place {
        Place {
            position: self.settings.window.position,
            size: self.settings.window.size,
        }
    }

    fn window_look(&self) -> WindowLook {
        WindowLook {
            background_alpha: self.settings.window.background_alpha,
            swap_languages: self.settings.window.swap_languages,
        }
    }
}

impl Run {
    fn deadline(&self) -> Option<Time> {
        match self.ready {
            None => Some(self.started.after(STARTUP_MS)),
            Some(ready) => self
                .unanswered
                .map(|(_, sent)| sent.max(ready).after(ANSWER_MS)),
        }
    }
}
