use std::sync::Arc;

use puripuly_base::{
    Channel, ContextEntry, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase,
};

use crate::machine::{Languages, Ticket};

pub const WAIT_MS: u64 = 12_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Unasked,
    Missed,
    Asked {
        ticket: Ticket,
        until: Time,
        early: bool,
    },
    Done(TargetState),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Goal {
    pub language: Arc<str>,
    pub step: Step,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Line {
    pub id: TurnId,
    pub typed: bool,
    pub source: Text,
    pub context: Arc<[ContextEntry]>,
    pub started: Time,
    pub closed: Option<Time>,
    pub ended: Option<TurnPhase>,
    pub goals: Vec<Goal>,
    pub shown: Option<Arc<Turn>>,
    pub typing: Option<Time>,
}

pub fn goals(text: &str, languages: &Languages) -> Vec<Goal> {
    if !text.chars().any(char::is_alphanumeric) {
        return Vec::new();
    }
    languages
        .targets
        .iter()
        .map(|language| Goal {
            language: language.clone(),
            step: Step::Unasked,
        })
        .collect()
}

impl Goal {
    fn state(&self, held: bool) -> &TargetState {
        match &self.step {
            Step::Done(state) if !held => state,
            _ => &TargetState::Pending,
        }
    }
}

impl Line {
    pub fn asking(&self) -> bool {
        self.goals
            .iter()
            .any(|goal| matches!(goal.step, Step::Asked { .. }))
    }

    pub fn waiting(&self) -> bool {
        self.closed.is_some()
            && !self.asking()
            && self.goals.iter().any(|goal| goal.step == Step::Unasked)
    }

    pub fn deadline(&self) -> Option<Time> {
        self.closed
            .filter(|_| self.waiting())
            .map(|at| at.after(WAIT_MS))
    }

    pub fn phase(&self) -> TurnPhase {
        if let Some(ended) = self.ended {
            return ended;
        }
        if self.closed.is_none() {
            return TurnPhase::Open;
        }
        let mut phase = TurnPhase::Complete;
        for goal in &self.goals {
            match &goal.step {
                Step::Done(TargetState::Failed) => phase = TurnPhase::Failed,
                Step::Done(TargetState::Cancelled) if phase == TurnPhase::Complete => {
                    phase = TurnPhase::Cancelled
                }
                Step::Done(_) => {}
                _ => return TurnPhase::Closed,
            }
        }
        phase
    }

    pub fn over(&self) -> bool {
        !matches!(self.phase(), TurnPhase::Open | TurnPhase::Closed)
    }

    pub fn source_only(&mut self, phase: TurnPhase) {
        for goal in &mut self.goals {
            goal.step = Step::Done(TargetState::SourceOnly);
        }
        self.ended = Some(phase);
    }

    pub fn cancel(&mut self) {
        for (index, goal) in self.goals.iter_mut().enumerate() {
            let on_screen = matches!(&goal.step, Step::Done(state)
                if self.shown.as_ref().is_some_and(|turn| turn.targets.get(index).is_some_and(|target| target.state == *state)));
            if !on_screen {
                goal.step = Step::Done(TargetState::Cancelled);
            }
        }
        self.ended = Some(TurnPhase::Cancelled);
    }

    pub fn show(&mut self, held: bool) -> Option<Arc<Turn>> {
        let phase = if held {
            TurnPhase::Closed
        } else {
            self.phase()
        };
        let unchanged = self.shown.as_ref().is_some_and(|turn| {
            turn.phase == phase
                && turn.source == self.source
                && turn
                    .targets
                    .iter()
                    .map(|target| &target.state)
                    .eq(self.goals.iter().map(|goal| goal.state(held)))
        });
        if unchanged {
            return None;
        }
        let turn = Arc::new(Turn {
            id: self.id,
            channel: Channel::Own,
            typed: self.typed,
            source: self.source.clone(),
            targets: self
                .goals
                .iter()
                .map(|goal| Target {
                    language: goal.language.clone(),
                    state: goal.state(held).clone(),
                })
                .collect(),
            phase,
            started: self.started,
        });
        self.shown = Some(turn.clone());
        Some(turn)
    }
}
