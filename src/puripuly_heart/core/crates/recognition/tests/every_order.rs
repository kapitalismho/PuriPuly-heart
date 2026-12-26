use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::Write;
use std::hash::Hasher;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Heard, Interruption, Outcome, Position, Recognized, Recognizer, SegmentId,
    SourceLanguage, SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_recognition::machine::{Choice, Effect, Event, Machine, SessionId, Stop};
use puripuly_recognition::{Manners, News, Order, Phase, Refusal, Speech, Terms};

const LIMIT: usize = 400_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kind {
    continuous: bool,
    overlapping: bool,
    at_once: usize,
}

const TURNS: Kind = Kind {
    continuous: false,
    overlapping: false,
    at_once: 1,
};
const TWO_AT_ONCE: Kind = Kind {
    at_once: 2,
    ..TURNS
};
const CONTINUOUS: Kind = Kind {
    continuous: true,
    overlapping: true,
    at_once: 1,
};
const CONTINUOUS_ALONE: Kind = Kind {
    overlapping: false,
    ..CONTINUOUS
};

#[derive(Clone, Copy, Debug)]
struct Budget {
    segments: u64,
    sounds: u8,
    gaps: u8,
    breaks: u8,
    stops: u8,
    starts: u8,
    changes: u8,
    losses: u8,
    retirings: u8,
    wakes: u8,
}

const NOTHING: Budget = Budget {
    segments: 2,
    sounds: 1,
    gaps: 0,
    breaks: 0,
    stops: 0,
    starts: 0,
    changes: 0,
    losses: 0,
    retirings: 0,
    wakes: 0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Begin,
    Sound,
    End,
    Break,
    Gap,
    Start,
    Stop(Stop),
    Change,
    Wake,
    Ready(u64),
    Take(u64),
    Answer(u64),
    Lose(u64),
    Retiring(u64),
    Release(u64),
}

#[derive(Clone, Debug)]
struct Sim {
    kind: Kind,
    orders: VecDeque<Order>,
    ready: bool,
    lost: bool,
    finish: bool,
    close: bool,
    told_to_end: bool,
    told_to_close: bool,
    due: VecDeque<SegmentId>,
    owed: usize,
    units: u64,
    reached: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Power {
    Off,
    On,
    Finishing,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    machine: Machine,
    kinds: [Kind; 2],
    alternates: bool,
    rests: bool,
    never_released: Option<u64>,
    expired: BTreeSet<u64>,
    units: BTreeSet<SpeechId>,
    left: Budget,
    power: Power,
    sims: BTreeMap<u64, Sim>,
    begun: u64,
    open: Option<SegmentId>,
    position: u64,
    sound_of: BTreeMap<u64, u64>,
    sent: BTreeSet<u64>,
    unclosed: VecDeque<(u64, bool)>,
}

fn choice(number: u64, kind: Kind) -> Event {
    Event::Choose(Arc::new(Choice {
        number,
        recognizer: Arc::new(Recognizer {
            provider: "stand-in".into(),
            revision: number,
            source: SourceLanguage::Fixed("ko".into()),
        }),
        terms: Terms {
            overlapping: kind.overlapping,
            ..Terms::default()
        },
    }))
}

fn lost(rests: bool) -> News {
    News::Lost(Refusal {
        failure: Failure::new("test", "receive", "stt.gone", FailureCategory::Connectivity),
        again: true,
        rest: rests.then_some(Duration::from_secs(30)),
    })
}

impl World {
    fn new(kinds: [Kind; 2], left: Budget) -> Self {
        let mut world = Self {
            now: Time::ZERO,
            machine: Machine::new(Channel::Own),
            kinds,
            alternates: false,
            rests: false,
            never_released: None,
            expired: BTreeSet::new(),
            units: BTreeSet::new(),
            left,
            power: Power::On,
            sims: BTreeMap::new(),
            begun: 0,
            open: None,
            position: 0,
            sound_of: BTreeMap::new(),
            sent: BTreeSet::new(),
            unclosed: VecDeque::new(),
        };
        world.send(choice(0, kinds[0]));
        world.send(Event::Start);
        world
    }

    fn block(&mut self) -> Block {
        let at = Position(self.position);
        self.position += 1;
        Block {
            at,
            heard: self.now,
            samples: Arc::new([0.0]),
            likeness: 1.0,
            voiced: self.open.is_some(),
        }
    }

    fn inputs(&self) -> Vec<Input> {
        let left = &self.left;
        let mut inputs = Vec::new();
        if self.power == Power::On {
            match self.open {
                Some(_) => {
                    inputs.push(Input::End);
                    if left.breaks > 0 {
                        inputs.push(Input::Break);
                    }
                }
                None if left.segments > 0 => inputs.push(Input::Begin),
                None => {}
            }
            if left.sounds > 0 && self.begun > 0 {
                inputs.push(Input::Sound);
            }
            if left.gaps > 0 && self.open.is_none() {
                inputs.push(Input::Gap);
            }
        }
        if left.stops > 0 && self.power == Power::On {
            inputs.push(Input::Stop(Stop::Now));
            inputs.push(Input::Stop(Stop::WhenFinished));
        }
        if left.starts > 0 && self.power != Power::On {
            inputs.push(Input::Start);
        }
        if left.changes > 0 {
            inputs.push(Input::Change);
        }
        if left.wakes > 0 && self.machine.next_wake().is_some() {
            inputs.push(Input::Wake);
        }
        for (id, sim) in &self.sims {
            if !sim.ready && !sim.lost && !sim.close {
                inputs.push(Input::Ready(*id));
            }
            if !sim.lost && !sim.orders.is_empty() && !sim.close && (sim.ready || self.closes(sim))
            {
                inputs.push(Input::Take(*id));
            }
            if !sim.lost && !sim.close && !sim.due.is_empty() {
                inputs.push(Input::Answer(*id));
            }
            if left.losses > 0 && !sim.lost && !sim.close {
                inputs.push(Input::Lose(*id));
            }
            if left.retirings > 0 && sim.ready && !sim.lost && !sim.finish && !sim.close {
                inputs.push(Input::Retiring(*id));
            }
            let released = self.never_released != Some(*id);
            if released && (sim.lost || sim.told_to_close || sim.finish && sim.due.is_empty()) {
                inputs.push(Input::Release(*id));
            }
        }
        inputs
    }

    fn closes(&self, sim: &Sim) -> bool {
        sim.orders
            .iter()
            .any(|order| matches!(order, Order::Finish | Order::Close))
    }

    fn step(&mut self, input: Input) {
        match input {
            Input::Begin => {
                self.left.segments -= 1;
                let block = self.block();
                self.send(Event::Heard(Heard::Sound {
                    segment: None,
                    block: block.clone(),
                }));
                self.begun += 1;
                let segment = SegmentId {
                    channel: Channel::Own,
                    number: self.begun,
                };
                self.open = Some(segment);
                self.sound_of.insert(block.at.0, self.begun);
                self.send(Event::Heard(Heard::Began {
                    segment,
                    onset: true,
                    ends_after_ms: 700,
                    from: block.at,
                    lead: vec![block],
                }));
            }
            Input::Sound => {
                self.left.sounds -= 1;
                let block = self.block();
                if let Some(segment) = self.open {
                    self.sound_of.insert(block.at.0, segment.number);
                }
                let segment = self.open;
                self.send(Event::Heard(Heard::Sound { segment, block }));
            }
            Input::End => self.end(Boundary::Silence),
            Input::Break => {
                self.left.breaks -= 1;
                self.end(Boundary::Interrupted);
                self.gap();
            }
            Input::Gap => {
                self.left.gaps -= 1;
                self.gap();
            }
            Input::Start => {
                self.left.starts -= 1;
                self.power = Power::On;
                self.send(Event::Start);
            }
            Input::Stop(stop) => {
                self.left.stops -= 1;
                self.power = match stop {
                    Stop::Now => Power::Off,
                    Stop::WhenFinished => Power::Finishing,
                };
                self.open = None;
                self.send(Event::Stop(stop));
                if stop == Stop::Now {
                    assert!(self.unclosed.is_empty(), "work outlived a stop by hand");
                    assert!(self.sims.values().all(|sim| sim.told_to_close || sim.lost));
                }
            }
            Input::Change => {
                self.left.changes -= 1;
                self.send(choice(1, self.kinds[1]));
            }
            Input::Wake => {
                self.left.wakes -= 1;
                self.wake();
            }
            Input::Ready(id) => {
                let sim = self.sims.get_mut(&id).unwrap();
                sim.ready = true;
                let manners = Manners {
                    continuous: sim.kind.continuous,
                    at_once: sim.kind.at_once,
                    longest_session: Some(Duration::from_secs(90)),
                    ..Manners::default()
                };
                self.news(id, News::Ready(manners));
            }
            Input::Take(id) => self.take(id),
            Input::Answer(id) => {
                let sim = self.sims.get_mut(&id).unwrap();
                let segment = sim.due.pop_front().unwrap();
                sim.owed -= 1;
                sim.units += 1;
                let speech = if sim.kind.continuous {
                    Speech::Unit(sim.units)
                } else {
                    Speech::Segment(segment)
                };
                let transcript = Transcript {
                    text: segment.number.to_string().into(),
                    ..Transcript::default()
                };
                self.news(
                    id,
                    News::Closed {
                        speech,
                        outcome: Outcome::Final(transcript),
                        joined: Vec::new(),
                    },
                );
            }
            Input::Lose(id) => {
                self.left.losses -= 1;
                self.sims.get_mut(&id).unwrap().lost = true;
                self.news(id, lost(self.rests));
            }
            Input::Retiring(id) => {
                self.left.retirings -= 1;
                self.news(id, News::Retiring);
            }
            Input::Release(id) => {
                self.sims.remove(&id);
                self.news(id, News::Released);
            }
        }
        let status = self.machine.status();
        assert!(self.power == Power::On || !matches!(status.phase, Phase::Resting { .. }));
        assert_ne!(status.phase, Phase::Failed, "an outage ended the channel");
        assert!(status.phase != Phase::Ready || status.failure.is_none());
        if self.power != Power::On && self.sims.is_empty() && self.unclosed.is_empty() {
            assert_eq!((status.phase, status.failure), (Phase::Off, None));
            assert_eq!(self.machine.next_wake(), None);
        }
        if let Some(wake) = self.machine.next_wake() {
            assert!(wake > self.now, "a wake-up that never ends after {input:?}");
        }
    }

    fn wake(&mut self) {
        self.now = self.machine.next_wake().unwrap();
        self.send(Event::Tick);
    }

    fn gap(&mut self) {
        self.position += 10;
        self.send(Event::Heard(Heard::Interrupted(Interruption::Lost {
            samples: Some(10),
        })));
    }

    fn end(&mut self, boundary: Boundary) {
        let segment = self.open.take().unwrap();
        self.send(Event::Heard(Heard::Ended {
            segment,
            boundary,
            silence_ms: 700,
            unfinished: false,
            at: self.now,
        }));
    }

    fn take(&mut self, id: u64) {
        let sim = self.sims.get_mut(&id).unwrap();
        match sim.orders.pop_front().unwrap() {
            Order::Sound { segment, block } => {
                assert!(block.at.0 >= sim.reached, "sound out of order");
                sim.reached = block.at.0 + 1;
                assert!(self.sent.insert(block.at.0), "sound sent twice");
                let of = self.sound_of.get(&block.at.0);
                assert!(
                    of.is_none_or(|of| !self.expired.contains(of)),
                    "sound sent after its segment expired"
                );
                let segment = segment.filter(|_| !sim.kind.continuous);
                let up_to = Position(block.at.0 + 1);
                self.news(id, News::Sent { segment, up_to });
            }
            Order::End { segment, .. } => sim.due.push_back(segment),
            Order::Finish => sim.finish = true,
            Order::Close => sim.close = true,
            Order::Begin { .. }
            | Order::Wanted { .. }
            | Order::Join { .. }
            | Order::Interrupted(_) => {
                if !sim.orders.is_empty() {
                    self.take(id);
                }
            }
        }
    }

    fn news(&mut self, id: u64, news: News) {
        self.send(Event::News(SessionId(id), Box::new(news)));
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Open(id, choice) => {
                    assert_ne!(self.power, Power::Off, "opened while off");
                    assert!(
                        self.power == Power::On || !self.unclosed.is_empty(),
                        "opened without work after a stop"
                    );
                    let kind = if self.alternates {
                        self.kinds[id.0 as usize % 2]
                    } else {
                        self.kinds[choice.number as usize]
                    };
                    let alone = self.sims.is_empty();
                    let shared = kind.overlapping
                        && self.sims.values().all(|sim| sim.kind.overlapping)
                        && self
                            .sims
                            .values()
                            .all(|sim| sim.told_to_end || sim.told_to_close || sim.lost);
                    assert!(alone || shared, "two sessions at once");
                    self.sims.insert(
                        id.0,
                        Sim {
                            kind,
                            orders: VecDeque::new(),
                            ready: false,
                            lost: false,
                            finish: false,
                            close: false,
                            told_to_end: false,
                            told_to_close: false,
                            due: VecDeque::new(),
                            owed: 0,
                            units: 0,
                            reached: 0,
                        },
                    );
                }
                Effect::Order(id, order) => {
                    let sim = self.sims.get_mut(&id.0).expect("order to an ended session");
                    assert!(!sim.told_to_close, "{order:?} after a close");
                    assert!(!sim.told_to_end || order == Order::Close);
                    match order {
                        Order::Begin { .. } if !sim.kind.continuous => {
                            assert!(sim.owed < sim.kind.at_once, "too many at once");
                            sim.owed += 1;
                        }
                        Order::End { .. } if sim.kind.continuous => sim.owed += 1,
                        Order::Finish => {
                            assert!(
                                sim.kind.continuous || sim.owed == 0,
                                "finished while a result is due"
                            );
                            sim.told_to_end = true;
                        }
                        Order::Close => sim.told_to_close = true,
                        _ => {}
                    }
                    if !sim.lost {
                        sim.orders.push_back(order);
                    }
                }
                Effect::Say(recognized) => self.said(recognized),
                Effect::Left { .. } | Effect::Note(_) => {}
            }
        }
    }

    fn said(&mut self, recognized: Recognized) {
        match recognized {
            Recognized::Began { segment, .. } => self.unclosed.push_back((segment.number, false)),
            Recognized::Ended { segment, .. } => {
                let last = self.unclosed.back_mut().expect("ended after its close");
                assert_eq!(last.0, segment.number);
                last.1 = true;
            }
            Recognized::Closed {
                speech: SpeechId::Segment(segment),
                outcome,
                ..
            } => {
                if outcome == Outcome::Expired {
                    self.expired.insert(segment.number);
                }
                let (number, ended) = self.unclosed.pop_front().expect("closed twice");
                assert_eq!(number, segment.number, "closed out of order");
                assert!(ended || outcome == Outcome::Cancelled, "closed while open");
                if let Outcome::Final(transcript) = &outcome {
                    assert_eq!(*transcript.text, number.to_string());
                }
                if matches!(outcome, Outcome::Final(_) | Outcome::Streamed) {
                    let whole = self
                        .sound_of
                        .iter()
                        .filter(|(_, of)| **of == number)
                        .all(|(at, _)| self.sent.contains(at));
                    assert!(whole, "sound of segment {number} was lost");
                }
            }
            Recognized::Closed { speech, .. } => {
                assert!(self.units.insert(speech), "two units with one name");
            }
            _ => {}
        }
    }

    fn comes_to_an_end(mut self) {
        self.left = NOTHING;
        self.left.segments = 0;
        self.left.sounds = 0;
        for _ in 0..300 {
            let settled = self.unclosed.is_empty()
                && (self.power == Power::On
                    || self.sims.is_empty()
                    || self.never_released.is_some() && self.machine.status().phase == Phase::Off);
            if settled {
                if self.power != Power::On {
                    assert_eq!(self.machine.status().phase, Phase::Off);
                }
                return;
            }
            match self.inputs().first() {
                Some(input) => self.step(*input),
                None => self.wake(),
            }
        }
        panic!("work never ended: {self:#?}");
    }
}

struct Fingerprint {
    now: u64,
    bytes: Vec<u8>,
    after_time: bool,
}

impl Write for Fingerprint {
    fn write_str(&mut self, piece: &str) -> std::fmt::Result {
        if piece.len() == 32 && piece.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Ok(());
        }
        let first = piece.as_bytes().first().copied().unwrap_or(0);
        if matches!(first, b'0'..=b'9' | b'+')
            && let Ok(number) = piece.parse::<u64>()
        {
            if self.after_time {
                let since = i128::from(number) - i128::from(self.now);
                self.bytes.extend_from_slice(&since.to_ne_bytes());
            } else {
                self.bytes.extend_from_slice(&number.to_ne_bytes());
            }
            return Ok(());
        }
        self.bytes.extend_from_slice(piece.as_bytes());
        self.bytes.push(0xff);
        if first.is_ascii_alphabetic()
            || !first.is_ascii() && piece.starts_with(char::is_alphabetic)
        {
            self.after_time = piece == "Time";
        }
        Ok(())
    }
}

fn key(world: &World, bytes: &mut Vec<u8>) -> u64 {
    bytes.clear();
    let mut print = Fingerprint {
        now: world.now.0,
        bytes: std::mem::take(bytes),
        after_time: false,
    };
    write!(print, "{world:?}").unwrap();
    *bytes = print.bytes;
    let mut hasher = DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

#[derive(Default)]
struct Trail {
    steps: Vec<(Option<usize>, Input)>,
    from: Option<usize>,
    then: Option<Input>,
}

impl Drop for Trail {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let mut path = Vec::from_iter(self.then);
        let mut at = self.from;
        while let Some(step) = at {
            let (before, input) = self.steps[step];
            path.push(input);
            at = before;
        }
        path.reverse();
        eprintln!("after {path:?}");
    }
}

fn explore(name: &str, first: World) {
    let mut bytes = Vec::new();
    let mut known = HashSet::from([key(&first, &mut bytes)]);
    let mut queue = VecDeque::from([(first, None)]);
    let mut trail = Trail::default();
    while let Some((world, at)) = queue.pop_front() {
        trail.from = at;
        for input in world.inputs() {
            let mut next = world.clone();
            trail.then = Some(input);
            next.step(input);
            let key = key(&next, &mut bytes);
            if known.insert(key) {
                assert!(known.len() < LIMIT, "{name}: not every order was tried");
                if key.is_multiple_of(32) {
                    next.clone().comes_to_an_end();
                }
                queue.push_back((next, Some(trail.steps.len())));
                trail.steps.push((at, input));
            }
        }
        trail.then = None;
    }
    println!("{name}: {} states", known.len());
}

fn explore_all(name: &str, kinds: [Kind; 2]) {
    let budgets = [
        (
            "lost",
            Budget {
                losses: 2,
                ..NOTHING
            },
        ),
        (
            "late",
            Budget {
                losses: 1,
                wakes: 1,
                ..NOTHING
            },
        ),
        (
            "stopped",
            Budget {
                losses: 1,
                stops: 1,
                starts: 1,
                ..NOTHING
            },
        ),
        (
            "changed",
            Budget {
                losses: 1,
                changes: 1,
                ..NOTHING
            },
        ),
        (
            "broken off",
            Budget {
                breaks: 1,
                gaps: 1,
                losses: 1,
                ..NOTHING
            },
        ),
        (
            "retiring",
            Budget {
                retirings: 1,
                sounds: 1,
                wakes: 1,
                ..NOTHING
            },
        ),
    ];
    for (what, budget) in budgets {
        explore(&format!("{name}, {what}"), World::new(kinds, budget));
    }
}

#[test]
fn a_service_with_turns_holds_in_every_order() {
    explore_all("turns", [TURNS, TURNS]);
}

#[test]
fn a_service_with_two_turns_at_once_holds_in_every_order() {
    explore_all("two at once", [TWO_AT_ONCE, CONTINUOUS]);
}

#[test]
fn a_continuous_service_holds_in_every_order() {
    explore_all("continuous", [CONTINUOUS, CONTINUOUS]);
}

#[test]
fn a_continuous_service_alone_holds_in_every_order() {
    explore_all("continuous alone", [CONTINUOUS_ALONE, TURNS]);
}

#[test]
fn a_service_that_changes_its_kind_between_sessions_holds_in_every_order() {
    for kinds in [[TURNS, CONTINUOUS_ALONE], [CONTINUOUS_ALONE, TURNS]] {
        let budget = Budget {
            losses: 2,
            retirings: 1,
            wakes: 1,
            ..NOTHING
        };
        let mut world = World::new(kinds, budget);
        world.alternates = true;
        explore("changing kinds", world);
    }
}

#[test]
fn an_outage_leaves_no_segment_without_a_result_in_any_order() {
    for (kind, rests, wakes) in [
        (TURNS, false, 3),
        (TURNS, true, 3),
        (CONTINUOUS_ALONE, false, 2),
    ] {
        let budget = Budget {
            sounds: 0,
            losses: 3,
            wakes,
            stops: 1,
            ..NOTHING
        };
        let mut world = World::new([kind, kind], budget);
        world.rests = rests;
        explore("outage", world);
    }
}

#[test]
fn a_session_that_is_never_released_holds_nothing_up() {
    for kinds in [[TURNS, TURNS], [CONTINUOUS_ALONE, TURNS]] {
        let budget = Budget {
            sounds: 0,
            losses: 1,
            changes: 1,
            stops: 1,
            starts: 1,
            wakes: 2,
            ..NOTHING
        };
        let mut world = World::new(kinds, budget);
        world.never_released = Some(1);
        explore("never released", world);
    }
}
