use std::collections::{BTreeMap, BTreeSet, HashSet};

use puripuly_translation::Readiness;
use puripuly_translation::chatgpt::pool::{Effect, Event, Pool, Slot, Ticket};

const MOST: usize = 2;
const TICKETS: u64 = 3;
const TOKENS: u64 = 1;
const CHANGES: u8 = 2;
const FAILURES: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Line {
    Opening { since: u64 },
    Idle { generation: u64, proven: u64 },
    Busy { asked: u64 },
    Closing,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct World {
    pool: Pool,
    lines: BTreeMap<Slot, Line>,
    waiting: BTreeSet<Ticket>,
    asked: u64,
    given: u64,
    generation: u64,
    readiness: Readiness,
    changes: u8,
    failures: u8,
}

impl World {
    fn new() -> Self {
        Self {
            pool: Pool::new(MOST, 0),
            lines: BTreeMap::new(),
            waiting: BTreeSet::new(),
            asked: 0,
            given: 0,
            generation: 0,
            readiness: Readiness::Resting,
            changes: 0,
            failures: 0,
        }
    }

    fn possible(&self) -> Vec<Event> {
        let mut events: Vec<Event> = self.waiting.iter().copied().map(Event::Left).collect();
        if self.asked < TICKETS {
            let ticket = Ticket(self.asked);
            events.extend([false, true].map(|twice| Event::Asked { ticket, twice }));
        }
        if self.generation < TOKENS {
            events.push(Event::TokenIs(self.generation + 1));
        }
        if self.changes < CHANGES {
            let all = [Readiness::Resting, Readiness::Standby, Readiness::Active];
            events.extend(all.map(Event::Keep));
        }
        for (&slot, line) in &self.lines {
            match line {
                Line::Opening { since } => {
                    for generation in *since..=self.generation {
                        events.push(Event::Opened { slot, generation });
                    }
                    if self.failures < FAILURES {
                        events.push(Event::NotOpened(slot));
                    }
                }
                Line::Idle { .. } if self.failures < FAILURES => {
                    events.extend([false, true].map(|lasted| Event::Lost { slot, lasted }));
                }
                Line::Idle { .. } => {}
                Line::Busy { .. } => {
                    events.push(Event::Answered(slot));
                    if self.failures < FAILURES {
                        events.extend([Event::Broken(slot), Event::Silent(slot)]);
                    }
                }
                Line::Closing => events.push(Event::Closed(slot)),
            }
        }
        events
    }

    fn after(&self, event: Event, generations: &BTreeMap<Slot, u64>) -> Self {
        let mut world = self.clone();
        match event {
            Event::Keep(readiness) => {
                world.readiness = readiness;
                world.changes += 1;
            }
            Event::TokenIs(generation) => world.generation = generation,
            Event::Asked { ticket, .. } => {
                world.asked += 1;
                world.waiting.insert(ticket);
            }
            Event::Left(ticket) => {
                world.waiting.remove(&ticket);
            }
            Event::Opened { slot, generation } => {
                let proven = world.given;
                world.lines.insert(slot, Line::Idle { generation, proven });
            }
            Event::Answered(slot) => {
                let (generation, proven) = (generations[&slot], world.given);
                world.lines.insert(slot, Line::Idle { generation, proven });
            }
            Event::Broken(slot) => {
                world.failures += 1;
                world.lines.insert(slot, Line::Closing);
            }
            Event::NotOpened(slot) | Event::Silent(slot) | Event::Lost { slot, .. } => {
                world.failures += 1;
                world.lines.remove(&slot);
            }
            Event::Closed(slot) => {
                world.lines.remove(&slot);
            }
        }
        let waited = world.waiting.len();
        let silent = match event {
            Event::Silent(slot) => self.lines.get(&slot).copied(),
            _ => None,
        };
        for effect in world.pool.on_event(event) {
            world.carry_out(event, effect);
        }
        if matches!(event, Event::NotOpened(_)) {
            let refused = waited - world.waiting.len();
            assert_eq!(
                refused,
                waited.min(1),
                "a failed opening is kept from the first"
            );
        }
        if let Some(Line::Busy { asked }) = silent {
            for line in world.lines.values() {
                let older = matches!(line, Line::Idle { proven, .. } if *proven < asked);
                assert!(!older, "older than a line that met silence");
            }
        }
        if let Event::Lost { lasted, .. } = event
            && world.readiness == Readiness::Active
            && world.waiting.is_empty()
        {
            let there = world.lines.len();
            assert_eq!(there == MOST, lasted, "{there} after losing one");
        }
        world.check(event);
        world
    }

    fn carry_out(&mut self, event: Event, effect: Effect) {
        match effect {
            Effect::Open(slot) => {
                let since = self.generation;
                assert_eq!(self.lines.insert(slot, Line::Opening { since }), None);
                assert!(self.lines.len() <= MOST, "too many connections");
            }
            Effect::Close(slot) => match self.lines[&slot] {
                Line::Opening { .. } => {
                    self.lines.remove(&slot);
                }
                Line::Idle { .. } => {
                    self.lines.insert(slot, Line::Closing);
                }
                line => panic!("closed while {line:?}"),
            },
            Effect::Give {
                ticket,
                first,
                second,
            } => {
                assert!(self.waiting.remove(&ticket), "given to nobody");
                for slot in [Some(first), second].into_iter().flatten() {
                    self.given += 1;
                    let asked = self.given;
                    let line = self.lines.insert(slot, Line::Busy { asked });
                    let usable = matches!(line, Some(Line::Idle { generation, .. }) if generation == self.generation);
                    assert!(usable, "not usable");
                }
            }
            Effect::Refuse(ticket) => {
                assert!(
                    matches!(event, Event::NotOpened(_)),
                    "refused after {event:?}"
                );
                assert!(self.waiting.remove(&ticket), "refused nobody");
            }
        }
    }

    fn check(&self, event: Event) {
        let count =
            |wanted: fn(&Line) -> bool| self.lines.values().filter(|line| wanted(line)).count();
        let idle = count(|line| matches!(line, Line::Idle { .. }));
        let opening = count(|line| matches!(line, Line::Opening { .. }));
        for line in self.lines.values() {
            if let Line::Idle { generation, .. } = line {
                assert_eq!(*generation, self.generation, "an old token stays open");
            }
        }
        if self.waiting.is_empty() {
            let wanted = match self.readiness {
                Readiness::Resting => 0,
                Readiness::Standby => 1,
                Readiness::Active => MOST,
            };
            assert!(idle <= wanted, "more ready than wanted after {event:?}");
            assert!(opening <= wanted, "opens more than wanted after {event:?}");
        } else {
            assert_eq!(idle, 0, "somebody waits beside a usable connection");
            assert!(
                opening >= self.waiting.len() || self.lines.len() == MOST,
                "somebody waits for nothing after {event:?}"
            );
        }
        if event == Event::Keep(Readiness::Active) && self.failures == 0 {
            assert_eq!(self.lines.len(), MOST, "not getting ready");
        }
    }
}

#[test]
fn in_every_order_the_connections_stay_few_current_and_useful() {
    let mut seen = HashSet::new();
    let mut open = vec![(World::new(), BTreeMap::new())];
    while let Some((world, generations)) = open.pop() {
        for event in world.possible() {
            let mut generations = generations.clone();
            if let Event::Opened { slot, generation } = event {
                generations.insert(slot, generation);
            }
            let next = world.after(event, &generations);
            generations.retain(|slot, _| next.lines.contains_key(slot));
            if seen.insert((next.clone(), generations.clone())) {
                open.push((next, generations));
            }
        }
    }
    println!("{} states", seen.len());
    assert!(seen.len() > 10_000, "{}", seen.len());
}

#[test]
fn a_connection_kept_ready_that_fails_is_tried_again_only_after_a_rest() {
    for (readiness, kept_ready) in [(Readiness::Standby, 1), (Readiness::Active, 3)] {
        let mut pool = Pool::new(3, 0);
        let opened = pool.on_event(Event::Keep(readiness));
        assert_eq!(opened.len(), kept_ready);
        for effect in opened {
            let Effect::Open(slot) = effect else {
                panic!("{effect:?}")
            };
            assert_eq!(pool.on_event(Event::NotOpened(slot)), []);
        }
        assert_eq!(pool.on_event(Event::Keep(readiness)), []);
        assert_eq!(pool.on_event(Event::Keep(Readiness::Resting)), []);
        let again = pool.on_event(Event::Keep(Readiness::Standby));
        assert!(matches!(again[..], [Effect::Open(_)]), "{again:?}");
    }
}
