use std::collections::{BTreeSet, VecDeque};

use puripuly_base::Time;

use crate::parameters::{AvatarState, Control, Parameter, Value, Wish};

pub const PATIENCE_MS: u64 = 1_500;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlEvent {
    State(AvatarState),
    Received(Control),
    Unreadable,
    Decided { ticket: Ticket, applied: bool },
    AvatarChanged,
    Announced,
    SwitchedOff,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Wait {
    until: Time,
    unmatched: BTreeSet<Parameter>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Attempt {
    ticket: Ticket,
    control: Control,
    failed: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Controls {
    state: Option<AvatarState>,
    announced: bool,
    known: [Option<Value>; Parameter::ALL.len()],
    wait: Option<Wait>,
    running: Vec<(Ticket, Control)>,
    queue: VecDeque<Control>,
    attempts: Vec<Attempt>,
    tickets: u64,
}

impl Controls {
    pub fn on_event(&mut self, now: Time, event: ControlEvent) -> Vec<(Ticket, Wish)> {
        match event {
            ControlEvent::State(state) => self.state = Some(state),
            ControlEvent::Received(control) => return self.receive(now, control),
            ControlEvent::Unreadable => self.forget(),
            ControlEvent::Decided { ticket, applied } => return self.decide(ticket, applied),
            ControlEvent::AvatarChanged => {
                self.forget();
                self.announced = false;
                self.attempts.clear();
                self.wait = Some(Wait {
                    until: now.after(PATIENCE_MS),
                    unmatched: Parameter::ALL.into(),
                });
            }
            ControlEvent::Announced => {
                self.forget();
                self.announced = true;
            }
            ControlEvent::SwitchedOff => {
                self.queue.clear();
                self.announced = false;
            }
        }
        Vec::new()
    }

    pub fn unpublished(&self) -> Vec<(Parameter, Value)> {
        self.state
            .iter()
            .filter(|_| self.announced)
            .flat_map(|state| Parameter::ALL.map(|parameter| (parameter, state.value(parameter))))
            .filter(|(parameter, value)| {
                self.known[*parameter as usize] != Some(*value)
                    && self.open().all(|control| control.parameter() != *parameter)
            })
            .collect()
    }

    pub fn published(&mut self, parameter: Parameter, value: Value) {
        self.known[parameter as usize] = Some(value);
    }

    fn forget(&mut self) {
        self.known = [None; Parameter::ALL.len()];
    }

    fn open(&self) -> impl Iterator<Item = Control> {
        let running = self.running.iter().map(|(_, control)| *control);
        running.chain(self.queue.iter().copied())
    }

    fn receive(&mut self, now: Time, control: Control) -> Vec<(Ticket, Wish)> {
        let (parameter, value) = (control.parameter(), control.value());
        let ours = self.state.map(|state| state.value(parameter));
        let known = self.known[parameter as usize];
        let matches = known == Some(value) && ours == Some(value);
        self.wait.take_if(|wait| wait.until <= now);
        if let Some(wait) = &mut self.wait
            && wait.unmatched.contains(&parameter)
        {
            if matches {
                wait.unmatched.remove(&parameter);
            }
            return Vec::new();
        }
        let echo = matches
            && !self
                .attempts
                .iter()
                .any(|attempt| attempt.failed && attempt.control == control)
            && self
                .open()
                .all(|open| open.parameter() != parameter || open == control);
        if echo {
            return Vec::new();
        }
        self.known[parameter as usize] = Some(value);
        if parameter.at_once() {
            let ticket = self.ticket();
            self.attempts
                .retain(|attempt| attempt.control.parameter() != parameter);
            self.attempts.push(Attempt {
                ticket,
                control,
                failed: false,
            });
            self.running.push((ticket, control));
            return control
                .wish()
                .map(|wish| (ticket, wish))
                .into_iter()
                .collect();
        }
        if parameter.last_only() {
            self.queue.retain(|queued| queued.parameter() != parameter);
        }
        self.queue.push_back(control);
        self.start_next()
    }

    fn decide(&mut self, ticket: Ticket, applied: bool) -> Vec<(Ticket, Wish)> {
        self.running.retain(|(running, _)| *running != ticket);
        for attempt in &mut self.attempts {
            attempt.failed |= attempt.ticket == ticket && !applied;
        }
        self.start_next()
    }

    fn start_next(&mut self) -> Vec<(Ticket, Wish)> {
        if self
            .running
            .iter()
            .any(|(_, control)| !control.parameter().at_once())
        {
            return Vec::new();
        }
        while let Some(control) = self.queue.pop_front() {
            if let Some(wish) = control.wish() {
                let ticket = self.ticket();
                self.running.push((ticket, control));
                return vec![(ticket, wish)];
            }
        }
        Vec::new()
    }

    fn ticket(&mut self) -> Ticket {
        self.tickets += 1;
        Ticket(self.tickets)
    }
}
