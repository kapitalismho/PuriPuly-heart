use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::{Debug, Write};
use std::hash::{DefaultHasher, Hash, Hasher};

use puripuly_base::Time;
use puripuly_settings::Hand;
use puripuly_voice::machine::{Effect, Event, LONGEST_SAMPLES, Machine, Microphone};
use puripuly_voice::wire::{Frame, Kind, Lack, Undone};
use puripuly_voice::{
    Control, Decision, Done, Goal, Happened, LastCommand, LastDecision, Receipt, Said, Turn,
    Verdict, Wanted,
};
use uuid::Uuid;

const LIMIT: usize = 200_000;
const SECRET: &str = "open sesame";
const AWAY_ON_ITS_OWN_AT_MOST: u64 = 6_250;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Input {
    Started,
    Rearmed,
    Candidate,
    Admitted,
    Released,
    Outside,
    Brush,
    Lost,
    StillHeld,
    Opened,
    TooLong,
    Interrupted,
    MicrophoneFailed,
    Recognized,
    NotRecognized,
    Accepted,
    Rejected,
    CarriedOut,
    Ended,
    Time,
    Line,
    Reserved,
    Hand,
    Off,
    StartAgain,
    Close,
}

const INPUTS: [Input; 26] = [
    Input::Started,
    Input::Rearmed,
    Input::Candidate,
    Input::Admitted,
    Input::Released,
    Input::Outside,
    Input::Brush,
    Input::Lost,
    Input::StillHeld,
    Input::Opened,
    Input::TooLong,
    Input::Interrupted,
    Input::MicrophoneFailed,
    Input::Recognized,
    Input::NotRecognized,
    Input::Accepted,
    Input::Rejected,
    Input::CarriedOut,
    Input::Ended,
    Input::Time,
    Input::Line,
    Input::Reserved,
    Input::Hand,
    Input::Off,
    Input::StartAgain,
    Input::Close,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrist {
    Silent,
    Unready,
    Ready,
    Near,
    Held,
    Undone,
    LetGo,
}

#[derive(Clone, Debug)]
struct Watcher {
    session: Uuid,
    leaving: bool,
    wrist: Wrist,
    since: Time,
    seq: u64,
    epoch: u64,
    turn: u64,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    machine: Machine,
    left: BTreeMap<Input, u8>,
    watcher: Option<Watcher>,
    line: bool,
    reserved: bool,
    hand: Hand,
    away: bool,
    unseen_since: Option<Time>,
    listened: Option<Turn>,
    recording: Option<Turn>,
    last_command: Option<LastCommand>,
    last_decision: Option<LastDecision>,
    opening: BTreeSet<Order>,
    recognizing: BTreeSet<Order>,
    deciding: BTreeSet<Order>,
    running: BTreeSet<Order>,
    stopped: BTreeSet<Order>,
    began: Vec<Turn>,
    told: Option<Turn>,
    ran: usize,
    closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Order(u128, u64, u64);

impl From<Turn> for Order {
    fn from(turn: Turn) -> Self {
        Self(turn.session.as_u128(), turn.epoch, turn.number)
    }
}

impl From<Order> for Turn {
    fn from(order: Order) -> Self {
        Self {
            session: Uuid::from_u128(order.0),
            epoch: order.1,
            number: order.2,
        }
    }
}

impl World {
    fn new(left: &[(Input, u8)]) -> Self {
        let mut allowed = BTreeMap::from([
            (Input::Outside, 0),
            (Input::Brush, 0),
            (Input::Lost, 0),
            (Input::StillHeld, 0),
            (Input::TooLong, 0),
            (Input::Interrupted, 0),
            (Input::MicrophoneFailed, 0),
            (Input::NotRecognized, 0),
            (Input::Rejected, 0),
            (Input::Ended, 0),
            (Input::Time, 0),
            (Input::Line, 0),
            (Input::Reserved, 0),
            (Input::Hand, 0),
            (Input::Off, 0),
            (Input::StartAgain, 0),
            (Input::Close, 0),
        ]);
        allowed.extend(left.iter().copied());
        let mut world = Self {
            now: Time(100_000),
            machine: Machine::new(Uuid::nil()),
            left: allowed,
            watcher: None,
            line: true,
            reserved: false,
            hand: Hand::Left,
            away: false,
            unseen_since: None,
            listened: None,
            recording: None,
            last_command: None,
            last_decision: None,
            opening: BTreeSet::new(),
            recognizing: BTreeSet::new(),
            deciding: BTreeSet::new(),
            running: BTreeSet::new(),
            stopped: BTreeSet::new(),
            began: Vec::new(),
            told: None,
            ran: 0,
            closed: false,
        };
        world.happens(Event::LineVisible(true), None);
        world.happens(Event::Wanted(Some(Hand::Left)), None);
        world
    }

    fn frame(&mut self, input: Input) -> Option<Event> {
        let watcher = self.watcher.as_mut().filter(|watcher| !watcher.leaving)?;
        let (kind, wrist) = match (input, watcher.wrist) {
            (Input::Started, Wrist::Silent) => {
                watcher.since = self.now;
                let clock_ms = self.now.0 as i64;
                (Kind::Started { clock_ms }, Wrist::Unready)
            }
            (Input::Rearmed, Wrist::Unready) => {
                watcher.epoch += 1;
                (Kind::Rearmed, Wrist::Ready)
            }
            (Input::Rearmed, Wrist::Undone | Wrist::LetGo) => (Kind::Rearmed, Wrist::Ready),
            (Input::Candidate, Wrist::Ready) => {
                watcher.turn += 1;
                (Kind::Candidate, Wrist::Near)
            }
            (Input::StillHeld, Wrist::Unready | Wrist::Undone | Wrist::LetGo) => {
                watcher.turn += 1;
                (Kind::Candidate, Wrist::Near)
            }
            (Input::Admitted, Wrist::Near) => (Kind::Admitted, Wrist::Held),
            (Input::Released, Wrist::Held) => (Kind::Released, Wrist::LetGo),
            (Input::Outside, Wrist::Near | Wrist::Held) => {
                (Kind::Cancelled(Undone::Outside), Wrist::Undone)
            }
            (Input::Brush, Wrist::Near) => (Kind::Cancelled(Undone::Brush), Wrist::Undone),
            (
                Input::Lost,
                Wrist::Ready | Wrist::Near | Wrist::Held | Wrist::Undone | Wrist::LetGo,
            ) => {
                watcher.turn = 0;
                (Kind::Lost(Lack::Tracking), Wrist::Unready)
            }
            _ => return None,
        };
        watcher.wrist = wrist;
        watcher.seq += 1;
        Some(Event::Input(Ok(Frame {
            seq: watcher.seq,
            ms: self.now.0 - watcher.since.0,
            epoch: watcher.epoch,
            turn: watcher.turn,
            kind,
        })))
    }

    fn next(&self, input: Input) -> Option<Self> {
        let mut world = self.clone();
        if let Some(left) = world.left.get_mut(&input) {
            *left = left.checked_sub(1)?;
        }
        let microphone = |news| {
            let turn = self.listened?;
            (!self.opening.contains(&turn.into())).then_some((turn, news))
        };
        let (event, turn) = match input {
            Input::Opened => {
                let turn = world.opening.pop_first()?.into();
                (Event::Microphone(turn, Microphone::Open), Some(turn))
            }
            Input::TooLong | Input::Interrupted => {
                let news = match input {
                    Input::TooLong => Microphone::Sound(LONGEST_SAMPLES + 1),
                    _ => Microphone::Interrupted,
                };
                let (turn, news) = microphone(news)?;
                (Event::Microphone(turn, news), Some(turn))
            }
            Input::MicrophoneFailed => {
                let turn = world.opening.pop_first()?.into();
                (Event::Microphone(turn, Microphone::Failed), Some(turn))
            }
            Input::Recognized | Input::NotRecognized => {
                let turn = world.recognizing.pop_first()?.into();
                let result = if input == Input::Recognized {
                    Ok(Said(SECRET.into()))
                } else {
                    Err("recognition_failed".into())
                };
                (Event::Recognized(turn, result), Some(turn))
            }
            Input::Accepted | Input::Rejected => {
                let turn = world.deciding.pop_first()?.into();
                let verdict = if input == Input::Accepted {
                    Verdict::Accepted(Wanted {
                        goals: vec![Goal::Switch(Control::Talk, true)],
                        omissions: Vec::new(),
                    })
                } else {
                    Verdict::Rejected("no_intent".into())
                };
                let route = Some("local");
                (
                    Event::Decided(turn, Decision { verdict, route }),
                    Some(turn),
                )
            }
            Input::CarriedOut => {
                let turn = world.running.pop_first()?.into();
                let receipt = Receipt {
                    status: Done::Applied,
                    reason: None,
                    goals: Vec::new(),
                };
                (Event::CarriedOut(turn, receipt), Some(turn))
            }
            Input::Ended => {
                world.watcher.take()?;
                (Event::ProgramEnded("child_exited"), None)
            }
            Input::Time => {
                world.now = self.machine.next_wake()?.max(self.now);
                (Event::Tick, None)
            }
            Input::Line => {
                world.line = !self.line;
                (Event::LineVisible(world.line), None)
            }
            Input::Reserved => {
                world.reserved = !self.reserved;
                (Event::MicrophoneReserved(world.reserved), None)
            }
            Input::Hand => {
                world.hand = match self.hand {
                    Hand::Left => Hand::Right,
                    Hand::Right => Hand::Left,
                };
                (Event::Wanted(Some(world.hand)), None)
            }
            Input::Off => (Event::Wanted(None), None),
            Input::StartAgain => (Event::StartAgain, None),
            Input::Close => {
                world.closed = true;
                (Event::Close, None)
            }
            _ => (world.frame(input)?, None),
        };
        world.happens(event, turn);
        world.check(input);
        Some(world)
    }

    fn happens(&mut self, event: Event, about: Option<Turn>) {
        let quiet = about.is_some_and(|turn| self.told.is_some_and(|told| later(told, turn)));
        let result = self.machine.status().result;
        let rogue = matches!(&event, Event::Input(Ok(frame)) if frame.kind == Kind::Candidate)
            && self.machine.status().state != "rearmed";
        for effect in self.machine.on_event(self.now, event) {
            let spoken = matches!(effect, Effect::Decide(..));
            assert!(spoken || !format!("{effect:?}").contains(SECRET));
            match effect {
                Effect::Launch(session, _) => {
                    assert!(self.watcher.is_none(), "two controller programs at once");
                    assert!(!self.closed);
                    self.watcher = Some(Watcher {
                        session,
                        leaving: false,
                        wrist: Wrist::Silent,
                        since: self.now,
                        seq: 0,
                        epoch: 0,
                        turn: 0,
                    });
                }
                Effect::CloseProgram | Effect::KillProgram => {
                    self.watcher.as_mut().unwrap().leaving = true;
                }
                Effect::TakeMicrophone => {
                    assert!(!rogue, "a button that stayed down began a command");
                    assert!(!self.away, "the microphone is taken twice");
                    self.away = true;
                }
                Effect::GiveBackMicrophone => {
                    assert!(std::mem::take(&mut self.away));
                }
                Effect::Record(turn) => {
                    assert!(self.away && !self.reserved);
                    assert_eq!(turn.session, self.watcher.as_ref().unwrap().session);
                    self.listened = Some(turn);
                    self.recording = Some(turn);
                    self.opening.insert(turn.into());
                }
                Effect::SoundComplete(turn) | Effect::Forget(turn) => {
                    self.recording.take_if(|recording| *recording == turn);
                }
                Effect::Happened(Happened::Command(last)) => self.last_command = Some(last),
                Effect::Happened(Happened::Decision(last)) => self.last_decision = Some(last),
                Effect::Began(turn) => {
                    assert!(!self.began.contains(&turn));
                    let unstopped = self.running.difference(&self.stopped).count();
                    assert_eq!(unstopped, 0, "an old command still runs");
                    self.began.push(turn);
                    self.told = Some(turn);
                }
                Effect::Recognize(turn) => {
                    assert_eq!(self.began.last(), Some(&turn));
                    self.recognizing.insert(turn.into());
                }
                Effect::Decide(turn, _) => {
                    assert_eq!(self.began.last(), Some(&turn));
                    self.deciding.insert(turn.into());
                }
                Effect::Run(plan) => {
                    assert_eq!(self.began.last(), Some(&plan.turn));
                    assert!(self.running.difference(&self.stopped).count() == 0);
                    self.running.insert(plan.turn.into());
                    self.ran += 1;
                }
                Effect::Stop(turn, _) => {
                    assert!(self.running.contains(&turn.into()));
                    self.stopped.insert(turn.into());
                }
                Effect::Show(_) | Effect::ClearNotice | Effect::Cue(_) => {
                    assert!(!quiet, "an older command spoke after a newer one began");
                }
                Effect::StopDeciding | Effect::Note(_) => {}
            }
        }
        if quiet {
            assert_eq!(self.machine.status().result, result);
        }
    }

    fn check(&mut self, input: Input) {
        let status = self.machine.status();
        assert!(!format!("{status:?}").contains(SECRET));
        let watcher = self.watcher.as_ref().filter(|watcher| !watcher.leaving);
        let wrist = watcher.map_or(Wrist::Silent, |watcher| watcher.wrist);
        match wrist {
            Wrist::Near | Wrist::Held | Wrist::Undone => {
                assert!(self.away, "Talk hears the hold after {input:?}");
            }
            Wrist::Ready => assert!(!self.away),
            Wrist::Silent | Wrist::Unready | Wrist::LetGo => {}
        }
        if self.away && matches!(wrist, Wrist::Silent | Wrist::Unready) {
            let since = *self.unseen_since.get_or_insert(self.now);
            assert!(self.now.0 - since.0 < AWAY_ON_ITS_OWN_AT_MOST);
        } else {
            self.unseen_since = None;
        }
        assert!(!self.closed || !self.away);
        assert!(!self.reserved || self.recording.is_none());
        assert_eq!(status.last_command, self.last_command);
        assert_eq!(status.last_decision, self.last_decision);
        if input == Input::Time {
            assert!(self.machine.next_wake().is_none_or(|at| at > self.now));
        }
        if self.closed && self.watcher.is_none() {
            assert!(self.machine.is_closed());
        }
        let busy = self.machine.is_busy();
        let waits = !self.recognizing.is_empty() || !self.deciding.is_empty();
        assert!(!busy || waits, "waits for nothing after {input:?}");
    }

    fn fingerprint(&self) -> u64 {
        struct Hashed(DefaultHasher);
        impl Write for Hashed {
            fn write_str(&mut self, text: &str) -> std::fmt::Result {
                text.hash(&mut self.0);
                Ok(())
            }
        }
        let mut hashed = Hashed(DefaultHasher::new());
        write!(hashed, "{self:?}").unwrap();
        hashed.0.finish()
    }
}

fn later(one: Turn, other: Turn) -> bool {
    Order::from(one) > Order::from(other)
}

fn explore(left: &[(Input, u8)]) {
    let first = World::new(left);
    let mut known = HashSet::from([first.fingerprint()]);
    let mut waiting = VecDeque::from([first]);
    let (mut ran, mut twice) = (0, 0);
    while let Some(world) = waiting.pop_front() {
        ran += usize::from(world.ran == 1);
        twice += usize::from(world.ran > 1);
        for input in INPUTS {
            if let Some(next) = world.next(input)
                && known.insert(next.fingerprint())
            {
                waiting.push_back(next);
                assert!(known.len() < LIMIT);
            }
        }
    }
    println!("{} states, {ran} ran one, {twice} ran two", known.len());
    assert!(ran > 0);
}

#[test]
fn commands_one_after_another() {
    explore(&[
        (Input::Candidate, 3),
        (Input::Rejected, 1),
        (Input::NotRecognized, 1),
        (Input::Brush, 1),
        (Input::Outside, 1),
        (Input::Time, 1),
    ]);
}

#[test]
fn a_controller_that_comes_and_goes() {
    explore(&[
        (Input::Candidate, 2),
        (Input::Lost, 2),
        (Input::StillHeld, 1),
        (Input::Time, 1),
    ]);
    explore(&[
        (Input::Candidate, 2),
        (Input::Lost, 1),
        (Input::Ended, 1),
        (Input::StartAgain, 1),
    ]);
}

#[test]
fn a_microphone_that_fails() {
    explore(&[
        (Input::Candidate, 2),
        (Input::TooLong, 1),
        (Input::Interrupted, 1),
        (Input::MicrophoneFailed, 1),
        (Input::Reserved, 2),
        (Input::Line, 1),
        (Input::Time, 2),
    ]);
}

#[test]
fn settings_that_change_and_the_end() {
    explore(&[
        (Input::Candidate, 2),
        (Input::Hand, 1),
        (Input::Off, 1),
        (Input::Ended, 2),
        (Input::Close, 1),
        (Input::Time, 1),
    ]);
}
