use std::hash::{Hash, Hasher};
use std::sync::Arc;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{
    Channel, ContextEntry, Failure, Origin, Target, TargetState, Text, Time, Turn, TurnId,
    TurnPhase,
};

use crate::machine::{Settings, Shared, Ticket};
use crate::text::has_words;

pub const WAIT_MS: u64 = 12_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Lost(pub Arc<Failure>);

impl Eq for Lost {}

impl Hash for Lost {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.code.hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Unasked,
    Missed,
    Refused(Lost),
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
    pub exact: bool,
    pub unchanged: bool,
    pub missed: bool,
    pub step: Step,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Line {
    pub id: TurnId,
    pub typed: bool,
    pub hidden: bool,
    pub asked_with: Arc<Settings>,
    pub outdated: bool,
    pub eager: bool,
    pub source: Text,
    pub spoken_in: Arc<str>,
    pub heard: Arc<[LanguageRun]>,
    pub context: Arc<[ContextEntry]>,
    pub started: Time,
    pub closed: Option<Time>,
    pub admitted: bool,
    pub ended: Option<TurnPhase>,
    pub goals: Vec<Goal>,
    pub shown: Option<Arc<Turn>>,
    pub typing: Option<Time>,
}

pub fn goals(text: &str, targets: &[Arc<str>]) -> Vec<Goal> {
    if !has_words(text) {
        return Vec::new();
    }
    targets
        .iter()
        .map(|language| Goal {
            language: language.clone(),
            exact: true,
            unchanged: true,
            missed: false,
            step: Step::Unasked,
        })
        .collect()
}

impl Goal {
    fn undecided(&self) -> bool {
        matches!(self.step, Step::Unasked | Step::Refused(_))
    }

    fn state(&self, open: bool, held: bool) -> &TargetState {
        match &self.step {
            Step::Done(state) if !held => state,
            Step::Missed | Step::Refused(_) if open => &TargetState::Failed,
            _ => &TargetState::Pending,
        }
    }
}

impl Line {
    pub fn outdated(&self, shared: &Shared) -> bool {
        self.outdated || !self.asked_with.asks_like(&shared.settings)
    }

    pub fn asking(&self) -> bool {
        self.goals
            .iter()
            .any(|goal| matches!(goal.step, Step::Asked { .. }))
    }

    pub fn waiting(&self) -> bool {
        self.closed.is_some()
            && !self.admitted
            && !self.asking()
            && self.goals.iter().any(Goal::undecided)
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
                goal.step = Step::Done(if goal.missed {
                    TargetState::Failed
                } else {
                    TargetState::Cancelled
                });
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
        let open = self.closed.is_none();
        let unchanged = self.shown.as_ref().is_some_and(|turn| {
            turn.phase == phase
                && turn.source == self.source
                && turn.heard == self.heard
                && turn
                    .targets
                    .iter()
                    .map(|target| &target.state)
                    .eq(self.goals.iter().map(|goal| goal.state(open, held)))
        });
        if unchanged {
            return None;
        }
        let turn = Arc::new(Turn {
            id: self.id,
            place: self.id,
            after: None,
            channel: Channel::Own,
            origin: if self.typed {
                Origin::Typed
            } else {
                Origin::Spoken
            },
            source: self.source.clone(),
            heard: self.heard.clone(),
            targets: self
                .goals
                .iter()
                .map(|goal| Target {
                    language: goal.language.clone(),
                    state: goal.state(open, held).clone(),
                })
                .collect(),
            phase,
            started: self.started,
        });
        self.shown = Some(turn.clone());
        Some(turn)
    }
}
