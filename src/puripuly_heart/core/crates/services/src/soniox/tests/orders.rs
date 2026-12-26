use puripuly_base::speech::{Boundary, Outcome};
use puripuly_base::{Channel, Time};
use puripuly_network::{Closed, SocketError};
use puripuly_recognition::{News, Order, Speech};

use super::far::{Far, Line};
use super::unopened;
use crate::samples::{begin, end, heard, sound};
use crate::session::{Effect, Event, Machine};
use crate::soniox::assembly::Hearing;
use crate::soniox::machine::Soniox;
use crate::wire::WireEvent;

const DEEPEST: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Speak,
    Opens,
    Refuses,
    Takes,
    Answers,
    Cut,
    Gone,
    Waits,
}

const ACTS: [Act; 8] = [
    Act::Opens,
    Act::Gone,
    Act::Takes,
    Act::Answers,
    Act::Speak,
    Act::Waits,
    Act::Refuses,
    Act::Cut,
];

#[derive(Clone)]
struct World {
    now: Time,
    machine: Soniox,
    far: Far,
    spoken: usize,
    sayings: Vec<Event>,
    cuts: u8,
    refusals: u8,
    waits: u8,
    closed: Vec<(u64, String)>,
    lost: bool,
    over: bool,
    path: Vec<Act>,
}

impl World {
    fn new(far: Far, last: Order) -> Self {
        let mut sayings = vec![
            begin(1),
            sound(1, 0, &[1.0 / 32_767.0]),
            end(1, Boundary::Deadline, 10_000),
            begin(2),
            sound(2, 1, &[2.0 / 32_767.0]),
            end(2, Boundary::Silence, 1_000),
        ];
        if last == Order::Close {
            sayings.truncate(3);
        }
        sayings.push(Event::Order(last));
        Self {
            now: Time::ZERO,
            machine: unopened(
                Channel::Peer,
                Hearing {
                    languages: false,
                    speakers: false,
                },
            ),
            far,
            spoken: 0,
            sayings,
            cuts: 2,
            refusals: 1,
            waits: 2,
            closed: Vec::new(),
            lost: false,
            over: false,
            path: Vec::new(),
        }
    }

    fn can(&self, act: Act) -> bool {
        let open = self.far.line == Line::Open;
        !self.over
            && match act {
                Act::Speak => match self.sayings.get(self.spoken) {
                    Some(Event::Order(Order::Begin { .. })) => self.spoken == self.closed.len() * 3,
                    saying => saying.is_some(),
                },
                Act::Opens => self.far.line == Line::Connecting,
                Act::Refuses => self.far.line == Line::Connecting && self.refusals > 0,
                Act::Takes => open && !self.far.up.is_empty(),
                Act::Answers => open && !self.far.down.is_empty(),
                Act::Cut => open && self.cuts > 0,
                Act::Gone => self.far.line == Line::Dying,
                Act::Waits => self.waits > 0 && self.machine.wake().is_some(),
            }
    }

    fn act(&mut self, act: Act) {
        self.path.push(act);
        let wire = Event::Wire;
        match act {
            Act::Speak => {
                self.spoken += 1;
                self.tell(self.sayings[self.spoken - 1].clone());
            }
            Act::Opens => {
                self.far.line = Line::Open;
                self.tell(wire(WireEvent::Opened));
            }
            Act::Refuses => {
                self.refusals -= 1;
                self.far.line = Line::Dying;
                self.tell(wire(WireEvent::Refused(SocketError::Refused {
                    status: 503,
                    body: String::new(),
                })));
            }
            Act::Takes => self.far.take(),
            Act::Answers => {
                let answer = self.far.down.pop_front().unwrap();
                self.tell(heard(&answer));
            }
            Act::Cut => {
                self.cuts -= 1;
                self.far.cut();
                self.tell(wire(WireEvent::Lost {
                    writing: self.cuts == 0,
                    error: SocketError::Closed(Closed {
                        code: None,
                        reason: String::new(),
                    }),
                }));
            }
            Act::Gone => {
                self.far.line = Line::None;
                self.tell(wire(WireEvent::Gone));
            }
            Act::Waits => {
                self.waits = self.waits.saturating_sub(1);
                self.now = self.now.max(self.machine.wake().unwrap());
                self.tell(Event::Tick);
            }
        }
        self.check();
    }

    fn tell(&mut self, event: Event) {
        let effects = self.machine.on_event(self.now, event);
        let mut said = 0;
        for effect in effects {
            match effect {
                Effect::Open(_) => {
                    assert_eq!(self.far.line, Line::None, "{:?}", self.path);
                    self.far.line = Line::Connecting;
                }
                Effect::Say(frame) => {
                    said += 1;
                    self.far.say(frame);
                }
                Effect::Hang(_) if self.far.line != Line::None => self.far.cut(),
                Effect::News(News::Closed {
                    speech, outcome, ..
                }) => {
                    let Speech::Segment(id) = speech else {
                        panic!("{speech:?}");
                    };
                    let Outcome::Final(transcript) = outcome else {
                        panic!("{:?}", self.path);
                    };
                    self.closed.push((id.number, transcript.text.to_string()));
                }
                Effect::News(News::Lost(refusal)) => {
                    let unclear = "stt.soniox_protocol_ambiguity";
                    assert_ne!(&*refusal.failure.code, unclear, "{:?}", self.path);
                    assert!(!self.lost, "{:?}", self.path);
                    self.lost = true;
                }
                Effect::End => {
                    assert_eq!(self.far.line, Line::None, "{:?}", self.path);
                    self.over = true;
                }
                _ => {}
            }
        }
        for _ in 0..said {
            self.tell(Event::Wire(WireEvent::Said));
        }
    }

    fn check(&self) {
        let path = &self.path;
        let whole = [1, 0, 0, 2, 0];
        assert!(
            whole.starts_with(&self.far.taken),
            "{path:?} {:?}",
            self.far.taken
        );
        let expected = [(1, "a".to_owned()), (2, "b".to_owned())];
        assert!(
            expected.starts_with(&self.closed),
            "{path:?} {:?}",
            self.closed
        );
    }

    fn settle(mut self) -> (usize, bool) {
        self.cuts = 0;
        self.refusals = 0;
        for _ in 0..200 {
            if self.over {
                let done = self.closed.len();
                let left = self.sayings.last() == Some(&Event::Order(Order::Close));
                assert!(done == 2 || self.lost || left, "{:?}", self.path);
                assert!(done < 2 || !self.lost || left, "{:?}", self.path);
                return (done, self.lost);
            }
            self.waits = 1;
            let act = ACTS.into_iter().find(|act| self.can(*act));
            self.act(act.unwrap_or_else(|| panic!("stuck after {:?}", self.path)));
        }
        panic!("never over after {:?}", self.path);
    }
}

#[derive(Default)]
struct Seen {
    leaves: usize,
    whole: usize,
    lost: usize,
    resumed: usize,
}

fn walk(world: &World, deep: usize, seen: &mut Seen) {
    if deep == 0 || world.over {
        let resumed = world.path.contains(&Act::Cut);
        let segments = world.sayings.len() / 3;
        let (done, lost) = world.clone().settle();
        seen.leaves += 1;
        seen.whole += usize::from(done == segments);
        seen.lost += usize::from(lost);
        seen.resumed += usize::from(resumed && done == segments);
        return;
    }
    for act in ACTS {
        if world.can(act) {
            let mut next = world.clone();
            next.act(act);
            walk(&next, deep - 1, seen);
        }
    }
}

#[test]
fn every_order_loses_nothing_and_says_nothing_twice() {
    for (offers, forgets, last) in [
        (true, false, Order::Finish),
        (true, true, Order::Finish),
        (true, false, Order::Close),
        (false, false, Order::Finish),
    ] {
        let mut seen = Seen::default();
        let mut far = Far::new(offers);
        far.forgets = forgets;
        let world = World::new(far, last.clone());
        let started = std::time::Instant::now();
        walk(&world, DEEPEST, &mut seen);
        let mut talking = world;
        for act in [Act::Opens, Act::Answers, Act::Speak, Act::Speak] {
            if talking.can(act) {
                talking.act(act);
            }
        }
        walk(&talking, DEEPEST, &mut seen);
        println!(
            "{offers} {forgets} {last:?}: {} orders, {} whole, {} lost, {} resumed, {:?}",
            seen.leaves,
            seen.whole,
            seen.lost,
            seen.resumed,
            started.elapsed()
        );
        assert!(seen.whole > 0 && seen.lost > 0);
        assert_eq!(seen.resumed > 0, offers);
    }
}
