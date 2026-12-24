use std::collections::VecDeque;

pub const MOST_CONNECTIONS: usize = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Readiness {
    #[default]
    Resting,
    Standby,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    Keep(Readiness),
    TokenIs(u64),
    Asked { ticket: Ticket, twice: bool },
    Left(Ticket),
    Opened { slot: Slot, generation: u64 },
    NotOpened(Slot),
    Answered(Slot),
    Broken(Slot),
    Silent(Slot),
    Lost { slot: Slot, lasted: bool },
    Closed(Slot),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    Open(Slot),
    Close(Slot),
    Give {
        ticket: Ticket,
        first: Slot,
        second: Option<Slot>,
    },
    Refuse(Ticket),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum State {
    Opening { spare: bool },
    Idle { generation: u64, proven: u64 },
    Busy { generation: u64, asked: u64 },
    Closing,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pool {
    most: usize,
    readiness: Readiness,
    generation: u64,
    spares_fail: bool,
    connections: Vec<(Slot, State)>,
    waiting: VecDeque<(Ticket, bool)>,
    next: u64,
    given: u64,
}

impl Pool {
    pub fn new(most: usize, generation: u64) -> Self {
        Self {
            most,
            readiness: Readiness::Resting,
            generation,
            spares_fail: false,
            connections: Vec::new(),
            waiting: VecDeque::new(),
            next: 0,
            given: 0,
        }
    }

    pub fn on_event(&mut self, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        let mut refill = true;
        match event {
            Event::Keep(readiness) => {
                self.spares_fail &= readiness == self.readiness;
                self.readiness = readiness;
            }
            Event::TokenIs(generation) => {
                self.spares_fail &= generation == self.generation;
                self.generation = generation;
            }
            Event::Asked { ticket, twice } => self.waiting.push_back((ticket, twice)),
            Event::Left(ticket) => self.waiting.retain(|(waiting, _)| *waiting != ticket),
            Event::Opened { slot, generation } => {
                refill = false;
                if let Some(State::Opening { .. }) = self.take(slot) {
                    self.push_idle(slot, generation);
                }
            }
            Event::NotOpened(slot) => {
                if let Some(State::Opening { spare }) = self.take(slot) {
                    self.spares_fail |= spare;
                    let first = self.waiting.pop_front();
                    effects.extend(first.map(|(ticket, _)| Effect::Refuse(ticket)));
                }
            }
            Event::Answered(slot) => {
                if let Some(State::Busy { generation, .. }) = self.take(slot) {
                    self.push_idle(slot, generation);
                }
            }
            Event::Broken(slot) => {
                if self.take(slot).is_some() {
                    self.connections.push((slot, State::Closing));
                }
            }
            Event::Silent(slot) => {
                if let Some(State::Busy { asked, .. }) = self.take(slot) {
                    self.close(
                        &mut effects,
                        |_, state| matches!(state, State::Idle { proven, .. } if proven < asked),
                    );
                }
            }
            Event::Lost { slot, lasted } => {
                refill = lasted;
                self.take(slot);
            }
            Event::Closed(slot) => {
                self.take(slot);
            }
        }
        let current = self.generation;
        self.close(
            &mut effects,
            |_, state| matches!(state, State::Idle { generation, .. } if generation != current),
        );
        self.give(&mut effects);
        self.settle(refill, &mut effects);
        effects
    }

    fn give(&mut self, effects: &mut Vec<Effect>) {
        let mut given = Vec::new();
        while !self.waiting.is_empty() {
            let Some(first) = self.engage() else { break };
            let (ticket, twice) = self.waiting.pop_front().expect("somebody waits");
            given.push((ticket, first, twice));
        }
        for (ticket, first, twice) in given {
            let spare = twice && self.waiting.is_empty();
            let second = spare.then(|| self.engage()).flatten();
            effects.push(Effect::Give {
                ticket,
                first,
                second,
            });
        }
    }

    fn settle(&mut self, refill: bool, effects: &mut Vec<Effect>) {
        let wanted = match self.readiness {
            Readiness::Resting => 0,
            Readiness::Standby => 1.min(self.most),
            Readiness::Active => self.most,
        };
        let is_idle = |state| matches!(state, State::Idle { .. });
        let is_opening = |state| matches!(state, State::Opening { .. });
        self.close(effects, |earlier, state| {
            is_idle(state) && earlier.iter().filter(|(_, state)| is_idle(*state)).count() >= wanted
        });
        let open = self.count(|state| is_idle(state) || matches!(state, State::Busy { .. }));
        let needed = wanted.saturating_sub(open).max(self.waiting.len());
        self.close(effects, |earlier, state| {
            is_opening(state)
                && earlier
                    .iter()
                    .filter(|(_, state)| is_opening(*state))
                    .count()
                    >= needed
        });
        let opening = self.count(is_opening);
        self.open(self.waiting.len().saturating_sub(opening), false, effects);
        if refill && !self.spares_fail {
            let there = open + self.count(is_opening);
            self.open(wanted.saturating_sub(there), true, effects);
        }
    }

    fn open(&mut self, count: usize, spare: bool, effects: &mut Vec<Effect>) {
        for _ in 0..count.min(self.most.saturating_sub(self.connections.len())) {
            let slot = Slot(self.next);
            self.next += 1;
            self.connections.push((slot, State::Opening { spare }));
            effects.push(Effect::Open(slot));
        }
    }

    fn close(
        &mut self,
        effects: &mut Vec<Effect>,
        which: impl Fn(&[(Slot, State)], State) -> bool,
    ) {
        let mut at = 0;
        while let Some(&(slot, state)) = self.connections.get(at) {
            if which(&self.connections[..at], state) {
                effects.push(Effect::Close(slot));
                if matches!(state, State::Opening { .. }) {
                    self.connections.remove(at);
                    continue;
                }
                self.connections[at].1 = State::Closing;
            }
            at += 1;
        }
    }

    fn push_idle(&mut self, slot: Slot, generation: u64) {
        let proven = self.given;
        let idle = State::Idle { generation, proven };
        self.connections.push((slot, idle));
    }

    fn engage(&mut self) -> Option<Slot> {
        let asked = self.given + 1;
        let engaged = self
            .connections
            .iter_mut()
            .rev()
            .find_map(|(slot, state)| {
                let State::Idle { generation, .. } = *state else {
                    return None;
                };
                *state = State::Busy { generation, asked };
                Some(*slot)
            })?;
        self.given = asked;
        Some(engaged)
    }

    fn take(&mut self, slot: Slot) -> Option<State> {
        let at = self.connections.iter().position(|(of, _)| *of == slot)?;
        Some(self.connections.remove(at).1)
    }

    fn count(&self, which: impl Fn(State) -> bool) -> usize {
        self.connections
            .iter()
            .filter(|(_, state)| which(*state))
            .count()
    }
}
