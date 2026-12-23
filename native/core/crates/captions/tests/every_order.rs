use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::{Debug, Write};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::{
    Channel, Origin, Piece, Target as Language, TargetState, Text, Time, Turn, TurnId, TurnPhase,
    Voice,
};
use puripuly_captions::machine::{Effect, Event, Exit, Launch, Machine};
use puripuly_captions::stage::{Block, Stage, StageEffect, StageEvent};
use puripuly_captions::{
    Cause, Command, Content, Guide, GuideRequest, Lifecycle, ReadingSpan, Settings, Target,
    TextScale,
};
use puripuly_messages::renderer::{
    FailureReason, FromRenderer, Notice, RendererFailure, StopReason,
};

const HEALTHY_MS: i64 = 60_000;
const LIMIT: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Typed,
    Spoken,
    Piece,
}

fn source(kind: Kind, id: u64, version: u8) -> String {
    match (kind, version) {
        (Kind::Typed, _) | (Kind::Spoken, 0) => format!("line {id} ends."),
        (Kind::Spoken, _) => format!("line {id} goes on and ends."),
        _ => format!("line {id}, version {version} ends."),
    }
}

fn translation(kind: Kind, id: u64, version: u8) -> Option<String> {
    match (kind, version) {
        (Kind::Typed, 1) | (Kind::Spoken, 0 | 2) => {
            Some(format!("translation {id}, version {version}"))
        }
        (Kind::Piece, _) => Some(parts(id, version).join("\n")),
        _ => None,
    }
}

fn parts(id: u64, version: u8) -> Vec<String> {
    let count = if version == 1 { 2 } else { 1 };
    (0..count)
        .map(|part| format!("{id}{version}{part}a\n{id}{version}{part}b"))
        .collect()
}

fn told(kind: Kind, id: u64, version: u8) -> StageEvent {
    let source = Text {
        text: source(kind, id, version).into(),
        language: "ko".into(),
    };
    let translation = translation(kind, id, version);
    if kind == Kind::Piece {
        return StageEvent::Piece(Arc::new(Piece {
            id: TurnId(id),
            place: TurnId(id),
            source,
            heard: Arc::default(),
            target: "en".into(),
            translation: translation.map(Arc::from),
            preview: version == 0,
            as_original: false,
            absorbs: Vec::new(),
            needs: Vec::new(),
            voice: Voice::Undivided,
        }));
    }
    let phase = match (kind, version) {
        (Kind::Spoken, 0) => TurnPhase::Open,
        (Kind::Typed, 0) | (Kind::Spoken, 1) => TurnPhase::Closed,
        (Kind::Typed, 1) | (Kind::Spoken, 2) => TurnPhase::Complete,
        (Kind::Spoken, _) => TurnPhase::Cancelled,
        _ => TurnPhase::Failed,
    };
    let state = match (translation, phase) {
        (Some(text), _) => TargetState::Ready(text.into()),
        (None, TurnPhase::Failed) => TargetState::Failed,
        (None, TurnPhase::Cancelled) => TargetState::Cancelled,
        (None, _) => TargetState::Pending,
    };
    StageEvent::Turn(Arc::new(Turn {
        id: TurnId(id),
        place: TurnId(id),
        after: None,
        channel: Channel::Own,
        origin: if kind == Kind::Typed {
            Origin::Typed
        } else {
            Origin::Spoken
        },
        heard: Arc::default(),
        source,
        targets: vec![Language {
            language: "en".into(),
            state,
        }],
        phase,
        started: Time::ZERO,
    }))
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Said(u64, u8),
    Withdrawn(u64),
    Frozen(u64),
    Stopped,
    Read,
    Wait(u64),
    ToNextWake,
}

#[derive(Clone, Debug)]
struct Seen {
    line: (String, String),
    slot: usize,
    since: Time,
}

#[derive(Clone, Debug)]
struct Line {
    kind: Kind,
    first: u8,
    version: u8,
    came: Option<Time>,
    was_seen: bool,
    frozen: bool,
    ended: bool,
}

#[derive(Clone, Debug)]
struct Room {
    now: Time,
    kinds: &'static [Kind],
    stage: Stage,
    said: BTreeMap<u64, Line>,
    stopped: bool,
    left: BTreeSet<(u64, u32)>,
    over: BTreeSet<u64>,
    pushed_out: BTreeSet<u64>,
    seen: BTreeMap<(u64, u32), Seen>,
    asked: Option<Vec<GuideRequest>>,
}

impl Moment for Room {
    const MEMORY_MS: i64 = 8_000;

    fn now(&self) -> Time {
        self.now
    }
}

impl Room {
    fn next(&self, input: Input) -> Option<Self> {
        let mut room = self.clone();
        let event = match input {
            Input::Said(id, version) => room.say(id, version)?,
            Input::Withdrawn(id) => {
                let line = room.said.get_mut(&id).filter(|line| !line.ended)?;
                line.ended = true;
                match line.kind {
                    Kind::Piece if line.version > 0 => return None,
                    Kind::Piece => StageEvent::PieceGone(TurnId(id)),
                    _ => StageEvent::Withdrawn(TurnId(id)),
                }
            }
            Input::Frozen(id) => {
                let line = room.said.get_mut(&id)?;
                if line.version > 0 || line.ended || line.frozen {
                    return None;
                }
                line.frozen = !room.over.contains(&id);
                StageEvent::PieceFrozen {
                    piece: TurnId(id),
                    may_return: true,
                }
            }
            Input::Stopped => {
                if room.stopped || !room.said.values().any(|line| line.kind == Kind::Piece) {
                    return None;
                }
                room.stopped = true;
                StageEvent::PiecesStopped
            }
            Input::Read => {
                let request = room.asked.as_mut()?.pop()?;
                let text = request.text.to_string();
                let span = ReadingSpan {
                    start: 0,
                    end: text.chars().count(),
                    text,
                    reading: Some("a".into()),
                    language: None,
                    scheme: None,
                };
                StageEvent::Guide(request, Guide::Ready([span].into()))
            }
            Input::Wait(milliseconds) => {
                room.now = room.now.after(milliseconds);
                StageEvent::Tick
            }
            Input::ToNextWake => {
                room.now = room.stage.next_wake()?;
                StageEvent::Tick
            }
        };
        if let Input::Said(id, _) = input
            && self.over.contains(&id)
            && self.said[&id].frozen
            && !self.pushed_out.contains(&id)
        {
            room.over.remove(&id);
            room.left.retain(|(left, _)| *left != id);
        }
        for effect in room.stage.on_event(room.now, event) {
            match effect {
                StageEffect::Read(request) => {
                    if let Some(waiting) = &mut room.asked {
                        waiting.push(request);
                    }
                }
                StageEffect::Over(id) => {
                    room.over.insert(id.0);
                }
            }
        }
        room.check(input);
        Some(room)
    }

    fn say(&mut self, id: u64, version: u8) -> Option<StageEvent> {
        let kind = self.kinds[id as usize - 1];
        if version > 2 && kind != Kind::Spoken || self.stopped && kind == Kind::Piece {
            return None;
        }
        let in_order = !self.said.keys().any(|other| *other > id);
        let settled = |line: &Line| match kind {
            Kind::Typed => line.version > 0,
            Kind::Spoken => line.version > 1,
            Kind::Piece => false,
        };
        match self.said.get_mut(&id) {
            None if !in_order || version > 2 => return None,
            None => {
                self.said.insert(
                    id,
                    Line {
                        kind,
                        first: version,
                        version,
                        came: Some(self.now),
                        was_seen: false,
                        frozen: false,
                        ended: false,
                    },
                );
            }
            Some(line) if line.ended || settled(line) || line.version >= version => return None,
            Some(line) => {
                line.version = version;
                if line.frozen {
                    line.came = Some(self.now);
                }
                line.frozen = false;
                line.ended = version > 2;
            }
        }
        Some(told(kind, id, version))
    }

    fn may_show(&self, block: &Block) -> bool {
        let id = block.id.turn.0;
        let line = &self.said[&id];
        let version = match line.kind {
            Kind::Spoken if line.version == 1 => line.first,
            _ => line.version,
        };
        let source = source(line.kind, id, version);
        let shown = (&*block.primary.text, &*block.secondary.text);
        if line.kind != Kind::Piece {
            let translation = translation(line.kind, id, version).unwrap_or_default();
            return shown == (&*source, &*translation);
        }
        parts(id, line.version)
            .iter()
            .enumerate()
            .any(|(at, part)| {
                let original = if at == 0 { &*source } else { "" };
                shown == (&**part, original)
            })
    }

    fn check(&mut self, input: Input) {
        let picture = self.stage.picture().clone();
        assert!(picture.blocks.len() <= 2);
        assert!(picture.blocks.is_sorted_by_key(|block| block.appearance));
        let shown: BTreeMap<_, _> = picture
            .blocks
            .iter()
            .enumerate()
            .map(|(index, block)| {
                let slot = if picture.blocks.len() == 1 {
                    usize::from(picture.lower_slot)
                } else {
                    index
                };
                ((block.id.turn.0, block.id.part), (slot, block))
            })
            .collect();
        for (id, line) in &mut self.said {
            let shown = shown.keys().any(|(shown, _)| shown == id);
            line.was_seen |= shown;
            if line.was_seen || self.over.contains(id) || line.kind != Kind::Piece {
                line.came = None;
            }
        }
        let arrived = shown.keys().any(|id| !self.seen.contains_key(id));
        for (id, seen) in &self.seen {
            if !shown.contains_key(id) {
                self.left.insert(*id);
                if seen.since.after(8_000) > self.now {
                    self.pushed_out.insert(id.0);
                }
            }
        }
        for (id, (slot, block)) in &shown {
            assert!(!self.left.contains(id), "{id:?} came back");
            assert!(
                !self.said[&id.0].ended || self.stopped,
                "{id:?} was taken back"
            );
            assert!(!self.over.contains(&id.0), "{id:?} was over");
            assert!(self.may_show(block), "{block:?}");
            let line = (
                block.primary.text.to_string(),
                block.secondary.text.to_string(),
            );
            let before = self.seen.get(id);
            let kind = self.said[&id.0].kind;
            let expires = block.expires.unwrap_or_else(|| {
                assert!(kind == Kind::Spoken && self.said[&id.0].version < 2);
                self.now.after(8_000)
            });
            assert!(expires > self.now);
            let since = Time(expires.0 - 8_000);
            if kind != Kind::Spoken {
                let expected = before
                    .filter(|seen| seen.line == line)
                    .map_or(self.now, |seen| seen.since);
                assert_eq!(since, expected, "{id:?} after {input:?}");
            }
            if !arrived && let Some(before) = before {
                assert_eq!(before.slot, *slot, "{id:?} moved after {input:?}");
            }
        }
        for (id, line) in &self.said {
            let shown = shown.keys().any(|(shown, _)| shown == id);
            match line.kind {
                Kind::Piece => {
                    let late = line.came.is_some_and(|came| self.now >= came.after(1_000));
                    let waits = !line.ended && !line.frozen && !self.stopped;
                    assert!(!(late && waits), "{id} still waits after {input:?}");
                }
                Kind::Spoken
                    if line.version < 2 && line.first == 0 && !line.ended && line.was_seen =>
                {
                    assert!(shown, "{id} was pushed out after {input:?}");
                }
                Kind::Typed | Kind::Spoken => {}
            }
        }
        if self.stage.next_wake().is_none() {
            for (id, line) in &self.said {
                let returned = line.kind != Kind::Piece || line.ended || self.over.contains(id);
                let hidden = line.frozen && !line.was_seen;
                assert!(returned || hidden, "{id} never left after {input:?}");
            }
        }
        for (channel, through) in self.stage.frontiers() {
            let blocks = picture.blocks.iter();
            let mut same = blocks.filter(|block| block.channel == channel);
            assert!(same.all(|block| block.order > through));
        }
        if let Input::Said(id, version) = input
            && self.said[&id].kind == Kind::Typed
            && !self.left.contains(&(id, 0))
        {
            assert!(shown.contains_key(&(id, 0)), "{id} version {version}");
        }
        self.seen = shown
            .into_iter()
            .map(|(id, (slot, block))| {
                let line = (
                    block.primary.text.to_string(),
                    block.secondary.text.to_string(),
                );
                let since = block.expires.map_or(self.now, |at| Time(at.0 - 8_000));
                (id, Seen { line, slot, since })
            })
            .collect();
    }
}

fn explore_captions(kinds: &'static [Kind], guides: bool) {
    let mut inputs = vec![Input::ToNextWake, Input::Stopped];
    if guides {
        inputs.extend([Input::Read, Input::Wait(4_000)]);
    }
    for id in 1..=kinds.len() as u64 {
        inputs.push(Input::Withdrawn(id));
        inputs.push(Input::Frozen(id));
        inputs.extend((0..4).map(|version| Input::Said(id, version)));
    }
    let first = Room {
        now: Time::ZERO,
        kinds,
        stage: Stage::new(Content::default(), TextScale(1.0)),
        said: BTreeMap::new(),
        stopped: false,
        left: BTreeSet::new(),
        over: BTreeSet::new(),
        pushed_out: BTreeSet::new(),
        seen: BTreeMap::new(),
        asked: guides.then(Vec::new),
    };
    let states = explore(first, |room| {
        inputs
            .iter()
            .filter_map(|input| room.next(*input))
            .collect()
    });
    println!("{kinds:?}, guides {guides}: {states} states");
}

#[test]
fn typed_lines_and_a_piece_hold_in_every_order() {
    explore_captions(&[Kind::Typed, Kind::Piece, Kind::Typed], false);
}

#[test]
fn two_pieces_beside_speech_hold_in_every_order() {
    explore_captions(&[Kind::Spoken, Kind::Piece, Kind::Piece], false);
}

#[test]
fn captions_with_guides_hold_in_every_order() {
    explore_captions(&[Kind::Typed, Kind::Piece], true);
}

struct Fingerprint {
    now: i64,
    memory: i64,
    hasher: DefaultHasher,
    last_name: String,
}

impl Write for Fingerprint {
    fn write_str(&mut self, piece: &str) -> std::fmt::Result {
        if let Ok(number) = piece.parse::<i64>() {
            match self.last_name.as_str() {
                "Time" => (number - self.now).max(-self.memory).hash(&mut self.hasher),
                "scenes" | "unanswered" => {}
                _ => number.hash(&mut self.hasher),
            }
            self.last_name.clear();
        } else {
            piece.hash(&mut self.hasher);
            if piece.starts_with(char::is_alphabetic) && piece != "Some" {
                self.last_name = piece.to_owned();
            }
        }
        Ok(())
    }
}

trait Moment: Clone + Debug {
    const MEMORY_MS: i64;

    fn now(&self) -> Time;
}

fn explore<S: Moment>(first: S, next: impl Fn(&S) -> Vec<S>) -> usize {
    let key = |state: &S| {
        let mut print = Fingerprint {
            now: state.now().0 as i64,
            memory: S::MEMORY_MS,
            hasher: DefaultHasher::new(),
            last_name: String::new(),
        };
        write!(print, "{state:?}").unwrap();
        print.hasher.finish()
    };
    let mut known = HashSet::from([key(&first)]);
    let mut queue = VecDeque::from([first]);
    while let Some(state) = queue.pop_front() {
        for state in next(&state) {
            if known.insert(key(&state)) {
                assert!(known.len() < LIMIT, "not every order was tried");
                queue.push_back(state);
            }
        }
    }
    known.len()
}

#[derive(Clone, Copy, Debug)]
enum Happening {
    Set(bool),
    Target(Target),
    Compatibility(bool),
    Moved(f64),
    Notice,
    NotStarted(Cause),
    Ready,
    Applied,
    Failed(FailureReason),
    Stopped,
    Exited(i32),
    Unconfirmed,
    Wait(u64),
}

#[derive(Clone, Debug)]
struct House {
    now: Time,
    machine: Machine,
    settings: Settings,
    child: Option<Renderer>,
}

#[derive(Clone, Debug)]
struct Renderer {
    target: Target,
    started: Time,
    ready: bool,
    ending: bool,
    killed: bool,
    unanswered: Option<(u64, Time)>,
}

impl Moment for House {
    const MEMORY_MS: i64 = HEALTHY_MS;

    fn now(&self) -> Time {
        self.now
    }
}

impl House {
    fn next(&self, happening: Happening) -> Option<Self> {
        let mut house = self.clone();
        let alive = house.child.clone();
        let reachable = alive.as_ref().filter(|child| !child.killed);
        let was_wanted = house.machine.status().wanted;
        let event = match happening {
            Happening::Set(on) => Event::Command(Command::Set(on)),
            Happening::Target(target) => {
                house.settings.target = target;
                Event::Command(Command::Configure(house.settings.clone()))
            }
            Happening::Compatibility(on) => {
                house.settings.compatibility = on;
                Event::Command(Command::Configure(house.settings.clone()))
            }
            Happening::Moved(to) => {
                house.settings.calibration.offset_x = to;
                Event::Command(Command::Configure(house.settings.clone()))
            }
            Happening::Notice => Event::Notice(Some(Notice {
                text: "note".into(),
                ttl_ms: 1_000,
            })),
            Happening::NotStarted(cause) => {
                let child = alive
                    .as_ref()
                    .filter(|child| !child.ready && child.started == house.now)?;
                if cause == Cause::SteamVrNotRunning && child.target == Target::Desktop {
                    return None;
                }
                house.child = None;
                Event::NotStarted(cause)
            }
            Happening::Ready => {
                reachable.filter(|child| !child.ready)?;
                house.child.as_mut()?.ready = true;
                Event::Renderer(FromRenderer::Ready)
            }
            Happening::Applied => {
                let (scene, _) = reachable.filter(|child| child.ready)?.unanswered?;
                house.child.as_mut()?.unanswered = None;
                Event::Renderer(FromRenderer::Applied { scene })
            }
            Happening::Failed(reason) => {
                let child = reachable?;
                let steamvr = reason == FailureReason::SteamvrNotRunning;
                let window = reason == FailureReason::WindowRevealLost;
                if steamvr && child.target == Target::Desktop
                    || window && child.target == Target::SteamVr
                {
                    return None;
                }
                Event::Renderer(FromRenderer::Failed(RendererFailure {
                    reason,
                    phase: None,
                    native: None,
                    cleanup: None,
                }))
            }
            Happening::Stopped => {
                reachable.filter(|child| child.target == Target::SteamVr)?;
                Event::Renderer(FromRenderer::Stopped {
                    reason: StopReason::RuntimeQuit,
                })
            }
            Happening::Exited(code) => {
                alive.as_ref()?;
                house.child = None;
                Event::Exited(Exit::Code(Some(code)))
            }
            Happening::Unconfirmed => {
                alive.as_ref().filter(|child| child.killed)?;
                house.child = None;
                Event::Exited(Exit::Unconfirmed)
            }
            Happening::Wait(milliseconds) => {
                let until = house.now.after(milliseconds);
                house.now = house
                    .machine
                    .next_wake()
                    .map_or(until, |wake| wake.min(until));
                Event::Tick
            }
        };
        let running = alive.as_ref().is_some_and(|child| !child.ending);
        let effects = house.machine.on_event(house.now, event);
        house.carry_out(happening, &effects);

        let status = house.machine.status();
        let may_turn_off = matches!(
            happening,
            Happening::Set(false) | Happening::Stopped | Happening::Target(_)
        );
        assert!(
            status.wanted || !was_wanted || may_turn_off,
            "{happening:?} turned captions off"
        );
        if matches!(happening, Happening::Stopped) && running {
            assert!(!status.wanted && status.cause == self.machine.status().cause);
        }
        let notices = effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Notice(_)))
            .count();
        let takes = matches!(happening, Happening::Notice)
            && alive.is_some_and(|child| {
                child.ready && !child.ending && child.target == Target::SteamVr
            });
        assert_eq!(notices, usize::from(takes), "{happening:?}");
        house.check(happening);
        Some(house)
    }

    fn carry_out(&mut self, happening: Happening, effects: &[Effect]) {
        for effect in effects {
            match effect {
                Effect::Start(launch) => {
                    assert!(
                        self.child.is_none(),
                        "a second renderer after {happening:?}"
                    );
                    assert!(
                        self.machine.status().wanted,
                        "started although captions are off"
                    );
                    self.child = Some(Renderer {
                        target: match launch {
                            Launch::SteamVr { .. } => Target::SteamVr,
                            Launch::Desktop { .. } => Target::Desktop,
                        },
                        started: self.now,
                        ready: false,
                        ending: false,
                        killed: false,
                        unanswered: None,
                    });
                }
                Effect::Close => self.child.as_mut().unwrap().ending = true,
                Effect::Kill => {
                    let child = self.child.as_mut().unwrap();
                    child.ending = true;
                    child.killed = true;
                }
                Effect::Notice(_) | Effect::Move(_) | Effect::Look(_) | Effect::Interaction(_) => {
                    assert!(self.child.as_ref().is_some_and(|child| !child.ending));
                }
                Effect::Failed(_) | Effect::Read(_) | Effect::Report(_) => {}
            }
        }
        if let Some(frame) = self.machine.next_frame(self.now) {
            let child = self.child.as_mut().unwrap();
            assert!(
                !child.ending && child.unanswered.is_none(),
                "two scenes at once after {happening:?}"
            );
            assert!(
                frame
                    .picture
                    .blocks
                    .iter()
                    .all(|block| block.expires > Some(self.now))
            );
            child.unanswered = Some((frame.number, self.now));
        }
        assert!(self.machine.next_frame(self.now).is_none());
    }

    fn check(&self, happening: Happening) {
        let status = self.machine.status();
        let alive = self.child.is_some();
        match status.lifecycle {
            Lifecycle::Off | Lifecycle::Failed => {
                assert!(!alive, "{happening:?} left a renderer behind")
            }
            Lifecycle::Connected | Lifecycle::Stopping => assert!(alive),
            Lifecycle::Starting | Lifecycle::Recovering => {
                assert!(
                    alive || self.machine.next_wake().is_some(),
                    "stuck after {happening:?}"
                );
            }
        }
        assert!(status.fallback.is_none() || self.settings.target == Target::SteamVr);
        if let Some(child) = &self.child {
            let limit = match (child.killed, child.ending, child.ready, child.unanswered) {
                (true, ..) | (_, false, true, None) => None,
                (_, true, ..) => Some(self.now.after(3_000)),
                (_, _, false, _) => Some(child.started.after(15_000)),
                (_, _, true, Some(_)) => Some(self.now.after(2_000)),
            };
            if let Some(limit) = limit {
                let wake = self.machine.next_wake();
                assert!(
                    wake.is_some_and(|wake| wake <= limit),
                    "nothing ends a silent renderer after {happening:?}"
                );
            }
            if child.ready && !child.ending {
                assert_eq!(status.effective, Some(child.target));
            }
        }
    }
}

#[test]
fn a_renderer_is_supervised_in_every_order() {
    let happenings = [
        Happening::Set(true),
        Happening::Set(false),
        Happening::Target(Target::SteamVr),
        Happening::Target(Target::Desktop),
        Happening::Compatibility(true),
        Happening::Compatibility(false),
        Happening::Moved(0.0),
        Happening::Moved(1.0),
        Happening::Notice,
        Happening::NotStarted(Cause::MissingExecutable),
        Happening::NotStarted(Cause::SteamVrNotRunning),
        Happening::Ready,
        Happening::Applied,
        Happening::Failed(FailureReason::RenderFailed),
        Happening::Failed(FailureReason::SteamvrNotRunning),
        Happening::Failed(FailureReason::WindowRevealLost),
        Happening::Stopped,
        Happening::Exited(1),
        Happening::Unconfirmed,
        Happening::Wait(60_000),
    ];
    let settings = Settings::default();
    let first = House {
        now: Time::ZERO,
        machine: Machine::new(settings.clone()),
        settings,
        child: None,
    };
    let states = explore(first, |house| {
        happenings
            .iter()
            .filter_map(|happening| house.next(*happening))
            .collect()
    });
    println!("supervision: {states} states");
}

struct Crashing {
    now: Time,
    machine: Machine,
}

impl Crashing {
    fn does(&mut self, wait: u64, event: Event) -> bool {
        self.now = self.now.after(wait);
        let effects = self.machine.on_event(self.now, event);
        if let Some(frame) = self.machine.next_frame(self.now) {
            self.machine.on_event(
                self.now,
                Event::Renderer(FromRenderer::Applied {
                    scene: frame.number,
                }),
            );
        }
        effects
            .iter()
            .any(|effect| matches!(effect, Effect::Start(_)))
    }

    fn comes_back_after(&mut self, healthy: u64) -> bool {
        self.does(0, Event::Renderer(FromRenderer::Ready));
        self.does(healthy, Event::Exited(Exit::Code(Some(1))));
        self.does(200, Event::Tick)
    }
}

#[test]
fn restarts_are_counted_until_a_minute_passes() {
    let machine = Machine::new(Settings {
        target: Target::Desktop,
        ..Settings::default()
    });
    let mut renderer = Crashing {
        now: Time::ZERO,
        machine,
    };
    assert!(renderer.does(0, Event::Command(Command::Set(true))));
    for healthy in [100, 100, 100, 60_000, 100, 100] {
        assert!(renderer.comes_back_after(healthy));
    }
    assert!(!renderer.comes_back_after(59_999));
    let status = renderer.machine.status();
    assert_eq!(
        (status.lifecycle, status.cause),
        (Lifecycle::Failed, Some(Cause::RuntimeCrashed))
    );
}
