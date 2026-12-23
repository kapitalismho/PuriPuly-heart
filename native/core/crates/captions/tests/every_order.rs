use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::{Debug, Write};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use puripuly_base::{
    Channel, Target as Language, TargetState, Text, Time, Turn, TurnId, TurnPhase,
};
use puripuly_captions::machine::{Effect, Event, Exit, Launch, Machine};
use puripuly_captions::stage::{Stage, StageEvent};
use puripuly_captions::{
    Cause, Command, Content, Guide, GuideRequest, Lifecycle, ReadingSpan, Settings, Target,
};
use puripuly_messages::renderer::{
    FailureReason, FromRenderer, Notice, RendererFailure, StopReason,
};

const HEALTHY_MS: i64 = 60_000;
const LIMIT: usize = 400_000;

fn turn(id: u64, version: u8) -> Arc<Turn> {
    let (state, phase) = match version {
        0 => (TargetState::Pending, TurnPhase::Closed),
        1 => (
            TargetState::Ready(format!("translation {id}").into()),
            TurnPhase::Complete,
        ),
        _ => (TargetState::Failed, TurnPhase::Failed),
    };
    Arc::new(Turn {
        id: TurnId(id),
        channel: if id == 2 { Channel::Peer } else { Channel::Own },
        typed: true,
        source: Text {
            text: format!("line {id}").into(),
            language: "ko".into(),
        },
        targets: vec![Language {
            language: "en".into(),
            state,
        }],
        phase,
        started: Time::ZERO,
    })
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Said(u64, u8),
    Withdrawn(u64),
    Read,
    Wait(u64),
    ToNextWake,
}

#[derive(Clone, Debug)]
struct Seen {
    line: (String, String),
    since: Time,
    slot: usize,
}

#[derive(Clone, Debug)]
struct Room {
    now: Time,
    stage: Stage,
    said: BTreeMap<u64, u8>,
    withdrawn: BTreeSet<u64>,
    gone: BTreeSet<u64>,
    seen: BTreeMap<u64, Seen>,
    asked: Option<Vec<GuideRequest>>,
}

impl Moment for Room {
    fn now(&self) -> Time {
        self.now
    }
}

impl Room {
    fn next(&self, input: Input) -> Option<Self> {
        let mut room = self.clone();
        let event = match input {
            Input::Said(id, version) => {
                let known = room.said.insert(id, version);
                let first = known.is_none();
                let in_order = !room.said.keys().any(|other| first && *other > id);
                if !in_order
                    || known.is_some_and(|known| known >= version)
                    || room.withdrawn.contains(&id)
                {
                    return None;
                }
                StageEvent::Turn(turn(id, version))
            }
            Input::Withdrawn(id) => {
                if !room.said.contains_key(&id) || !room.withdrawn.insert(id) {
                    return None;
                }
                StageEvent::Withdrawn(TurnId(id))
            }
            Input::Read => {
                let request = room.asked.as_mut()?.pop()?;
                let text = request.text.to_string();
                let span = ReadingSpan {
                    start: 0,
                    end: text.chars().count(),
                    text,
                    reading: None,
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
        let asked = room.stage.on_event(room.now, event);
        if let Some(waiting) = &mut room.asked {
            waiting.extend(asked);
        }
        room.check(input);
        Some(room)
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
                (block.turn.0, (slot, block))
            })
            .collect();
        let arrived = shown.keys().any(|id| !self.seen.contains_key(id));
        for id in self.seen.keys() {
            if !shown.contains_key(id) {
                self.gone.insert(*id);
            }
        }
        for (id, (slot, block)) in &shown {
            assert!(
                !self.withdrawn.contains(id) && !self.gone.contains(id),
                "{id} came back"
            );
            let version = self.said[id];
            let translation = if version == 1 {
                format!("translation {id}")
            } else {
                String::new()
            };
            let expected = match block.channel {
                Channel::Own => (format!("line {id}"), translation),
                Channel::Peer => (translation, format!("line {id}")),
            };
            assert_eq!(
                (&*block.primary.text, &*block.secondary.text),
                (&*expected.0, &*expected.1)
            );
            let before = self.seen.get(id);
            let since = before
                .filter(|seen| seen.line == expected)
                .map_or(self.now, |seen| seen.since);
            assert_eq!(block.expires, since.after(8_000), "{id} after {input:?}");
            assert!(block.expires > self.now);
            if !arrived && let Some(before) = before {
                assert_eq!(before.slot, *slot, "{id} moved after {input:?}");
            }
        }
        if matches!(input, Input::Read) {
            assert_eq!(
                self.seen.keys().collect::<Vec<_>>(),
                shown.keys().collect::<Vec<_>>()
            );
        }
        for (channel, through) in self.stage.frontiers() {
            assert!(
                picture
                    .blocks
                    .iter()
                    .all(|block| block.channel != channel || block.turn > through)
            );
        }
        self.seen = shown
            .into_iter()
            .map(|(id, (slot, block))| {
                let line = (
                    block.primary.text.to_string(),
                    block.secondary.text.to_string(),
                );
                (
                    id,
                    Seen {
                        line,
                        since: Time(block.expires.0 - 8_000),
                        slot,
                    },
                )
            })
            .collect();
        if let Input::Said(id, version) = input
            && !self.gone.contains(&id)
        {
            let has_words = id != 2 || version > 0;
            assert_eq!(
                self.seen.contains_key(&id),
                has_words,
                "{id} version {version}"
            );
        }
    }
}

fn explore_captions(lines: u64, guides: bool) {
    let mut inputs = vec![Input::Wait(4_000), Input::ToNextWake];
    if guides {
        inputs.push(Input::Read);
    }
    for id in 1..=lines {
        inputs.push(Input::Withdrawn(id));
        inputs.extend((0..3).map(|version| Input::Said(id, version)));
    }
    let first = Room {
        now: Time::ZERO,
        stage: Stage::new(Content::default()),
        said: BTreeMap::new(),
        withdrawn: BTreeSet::new(),
        gone: BTreeSet::new(),
        seen: BTreeMap::new(),
        asked: guides.then(Vec::new),
    };
    let states = explore(first, |room| {
        inputs
            .iter()
            .filter_map(|input| room.next(*input))
            .collect()
    });
    println!("{lines} lines, guides {guides}: {states} states");
}

#[test]
fn three_captions_hold_in_every_order() {
    explore_captions(3, false);
}

#[test]
fn two_captions_with_guides_hold_in_every_order() {
    explore_captions(2, true);
}

struct Fingerprint {
    now: i64,
    hasher: DefaultHasher,
    last_name: String,
}

impl Write for Fingerprint {
    fn write_str(&mut self, piece: &str) -> std::fmt::Result {
        if let Ok(number) = piece.parse::<i64>() {
            match self.last_name.as_str() {
                "Time" => (number - self.now).max(-HEALTHY_MS).hash(&mut self.hasher),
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
    fn now(&self) -> Time;
}

fn explore<S: Moment>(first: S, next: impl Fn(&S) -> Vec<S>) -> usize {
    let key = |state: &S| {
        let mut print = Fingerprint {
            now: state.now().0 as i64,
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
                    .all(|block| block.expires > self.now)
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
