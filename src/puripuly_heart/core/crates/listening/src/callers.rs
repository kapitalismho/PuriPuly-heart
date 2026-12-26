use crate::machine::{Event, Machine};
use crate::state::{Phase, Waiting};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Wait {
    Switched(bool),
    TakenUp,
    Nothing,
}

#[derive(Clone, Debug)]
pub struct Callers<T> {
    waiting: Vec<(Wait, T)>,
}

impl<T> Default for Callers<T> {
    fn default() -> Self {
        Self {
            waiting: Vec::new(),
        }
    }
}

impl<T> Callers<T> {
    pub fn overtaken(&mut self, machine: &Machine, event: &Event) -> Vec<T> {
        match event {
            Event::Switch(on) => self.take(|wait| wait == Wait::Switched(!on)),
            Event::Close => self.take(|wait| wait == Wait::Switched(true)),
            Event::Planned(plan) if !machine.goes_on_with(plan) => {
                self.take(|wait| wait == Wait::TakenUp)
            }
            _ => Vec::new(),
        }
    }

    pub fn join(&mut self, machine: &Machine, event: &Event, caller: T) {
        let wait = match event {
            Event::Switch(on) => Wait::Switched(*on),
            Event::Retry => Wait::Switched(true),
            Event::Planned(plan) if !machine.goes_on_with(plan) => Wait::TakenUp,
            _ => Wait::Nothing,
        };
        self.waiting.push((wait, caller));
    }

    pub fn answered(&mut self, machine: &Machine) -> Vec<T> {
        let state = machine.state();
        let fetching = state.phase == Phase::Starting(Waiting::Model);
        let ready = !machine.changing() && (fetching || state.settled());
        let taken_up = !state.wanted || ready;
        self.take(|wait| match wait {
            Wait::Switched(_) => state.settled(),
            Wait::TakenUp => taken_up,
            Wait::Nothing => true,
        })
    }

    fn take(&mut self, done: impl Fn(Wait) -> bool) -> Vec<T> {
        self.waiting
            .extract_if(.., |(wait, _)| done(*wait))
            .map(|(_, caller)| caller)
            .collect()
    }
}
