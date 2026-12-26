use std::sync::Arc;

use puripuly_base::Time;

use crate::choice::Prefix;
use crate::llama::Reply;
use crate::machine::{Effect, JobId, SlotId};
use crate::trouble::Trouble;

pub const LOOK_EVERY_MS: u64 = 25;
pub const LOOK_FOR_WORK_MS: u64 = 250;
pub const LEAVE_LIMIT_MS: u64 = 2_500;
pub const SETTLE_EVERY_MS: u64 = 100;
pub const SETTLE_LIMIT_MS: u64 = 120_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Task {
    Restore(Arc<Prefix>),
    Prime(Arc<Prefix>),
    Save(Arc<Prefix>),
    Template(JobId),
    Complete(JobId),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    Done,
    Absent,
    Answered(Result<Arc<Reply>, Trouble>),
    Refused(Trouble),
    Lost(Trouble),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Idle { task: Option<i64> },
    Busy { task: Option<i64> },
    Unreadable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Watch {
    until: Time,
    look_at: Option<Time>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AfterIdle {
    Free,
    Prime(Arc<Prefix>),
    Keep(Arc<Prefix>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Doing {
    Nothing,
    Restoring(Arc<Prefix>),
    Priming(Arc<Prefix>),
    Saving(Arc<Prefix>),
    Templating(JobId),
    Answering(JobId),
    Withdrawn(Option<Watch>),
    Leaving { task: i64, watch: Watch },
    Settling { watch: Watch, then: AfterIdle },
    Lost,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Fate {
    Fine,
    Unsure,
    NotWarmed(Trouble),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub id: SlotId,
    pub resident: Option<Arc<Prefix>>,
    pub used: u64,
    doing: Doing,
}

impl Slot {
    pub fn new(id: SlotId) -> Self {
        Self {
            id,
            resident: None,
            used: 0,
            doing: Doing::Nothing,
        }
    }

    pub fn is_free(&self) -> bool {
        self.doing == Doing::Nothing
    }

    pub fn is_busy(&self) -> bool {
        !matches!(self.doing, Doing::Nothing | Doing::Lost)
    }

    pub fn warming(&self) -> Option<&Arc<Prefix>> {
        match &self.doing {
            Doing::Restoring(prefix)
            | Doing::Priming(prefix)
            | Doing::Saving(prefix)
            | Doing::Settling {
                then: AfterIdle::Prime(prefix) | AfterIdle::Keep(prefix),
                ..
            } => Some(prefix),
            _ => None,
        }
    }

    pub fn job(&self) -> Option<JobId> {
        match self.doing {
            Doing::Templating(job) | Doing::Answering(job) => Some(job),
            _ => None,
        }
    }

    pub fn warm(&mut self, prefix: Arc<Prefix>, effects: &mut Vec<Effect>) {
        self.resident = None;
        effects.push(Effect::Do(self.id, Task::Restore(prefix.clone())));
        self.doing = Doing::Restoring(prefix);
    }

    pub fn ask(&mut self, job: JobId, effects: &mut Vec<Effect>) {
        effects.push(Effect::Do(self.id, Task::Template(job)));
        self.doing = Doing::Templating(job);
    }

    pub fn withdraw(&mut self, now: Time, effects: &mut Vec<Effect>) {
        match self.doing {
            Doing::Templating(_) => {
                effects.push(Effect::HangUp(self.id));
                self.doing = Doing::Nothing;
            }
            Doing::Answering(_) => {
                self.doing = Doing::Withdrawn(Some(self.look(now, LOOK_FOR_WORK_MS, effects)));
            }
            _ => {}
        }
    }

    pub fn hear(&mut self, now: Time, heard: Heard, effects: &mut Vec<Effect>) -> Fate {
        match (std::mem::replace(&mut self.doing, Doing::Nothing), heard) {
            (Doing::Restoring(prefix), Heard::Done) => self.resident = Some(prefix),
            (Doing::Restoring(prefix), Heard::Lost(_)) => {
                self.settle(now, AfterIdle::Prime(prefix), effects);
            }
            (Doing::Restoring(prefix), _) => self.prime(prefix, effects),
            (Doing::Priming(prefix), Heard::Done) => {
                effects.push(Effect::Do(self.id, Task::Save(prefix.clone())));
                self.doing = Doing::Saving(prefix);
            }
            (Doing::Priming(_), Heard::Refused(trouble) | Heard::Lost(trouble)) => {
                self.doing = Doing::Lost;
                return Fate::NotWarmed(trouble);
            }
            (Doing::Saving(prefix), Heard::Lost(_)) => {
                self.settle(now, AfterIdle::Keep(prefix), effects);
            }
            (Doing::Saving(prefix), _) => self.resident = Some(prefix),
            (Doing::Templating(job), Heard::Done) => {
                effects.push(Effect::Do(self.id, Task::Complete(job)));
                self.doing = Doing::Answering(job);
            }
            (Doing::Templating(job), Heard::Refused(trouble) | Heard::Lost(trouble)) => {
                effects.push(Effect::Answer(job, Err(trouble)));
            }
            (Doing::Answering(job), Heard::Answered(answer)) => {
                self.answered(answer.is_ok());
                effects.push(Effect::Answer(job, answer));
            }
            (Doing::Answering(job), Heard::Refused(trouble)) => {
                effects.push(Effect::Answer(job, Err(trouble)));
                self.answered(false);
                self.settle(now, AfterIdle::Free, effects);
            }
            (Doing::Answering(job), Heard::Lost(trouble)) => {
                effects.push(Effect::Answer(job, Err(trouble)));
                return self.lose();
            }
            (Doing::Withdrawn(_), heard) => {
                effects.push(Effect::HangUp(self.id));
                match heard {
                    Heard::Lost(_) => return self.lose(),
                    Heard::Refused(_) => {
                        self.answered(false);
                        self.settle(now, AfterIdle::Free, effects);
                    }
                    heard => self.answered(matches!(heard, Heard::Answered(Ok(_)))),
                }
            }
            (doing, _) => self.doing = doing,
        }
        Fate::Fine
    }

    fn answered(&mut self, well: bool) {
        if !well {
            self.resident = None;
        }
    }

    pub fn see(&mut self, now: Time, view: View, effects: &mut Vec<Effect>) -> Fate {
        let again = |watch: Watch, wait: u64| Watch {
            look_at: Some(now.after(wait)),
            ..watch
        };
        match (&mut self.doing, view) {
            (Doing::Withdrawn(Some(_)), View::Busy { task: Some(task) }) => {
                effects.push(Effect::HangUp(self.id));
                self.doing = Doing::Leaving {
                    task,
                    watch: self.look(now, LEAVE_LIMIT_MS, effects),
                };
            }
            (Doing::Withdrawn(Some(watch)), View::Idle { .. }) => {
                *watch = again(*watch, LOOK_EVERY_MS);
            }
            (Doing::Withdrawn(watch), _) => *watch = None,
            (Doing::Leaving { task, watch }, View::Busy { task: seen }) if seen == Some(*task) => {
                *watch = again(*watch, LOOK_EVERY_MS);
            }
            (Doing::Leaving { task, .. }, View::Idle { task: seen }) if seen == Some(*task) => {
                self.doing = Doing::Nothing;
            }
            (Doing::Leaving { .. }, _) => return self.lose(),
            (Doing::Settling { watch, .. }, View::Busy { .. }) => {
                *watch = again(*watch, SETTLE_EVERY_MS);
            }
            (Doing::Settling { .. }, View::Idle { .. }) => self.settled(effects),
            (Doing::Settling { .. }, View::Unreadable) => return self.lose(),
            _ => {}
        }
        Fate::Fine
    }

    pub fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) -> Fate {
        let Some(watch) = self.watch() else {
            return Fate::Fine;
        };
        if now >= watch.until {
            if let Doing::Withdrawn(watch) = &mut self.doing {
                *watch = None;
                return Fate::Fine;
            }
            return self.lose();
        }
        if watch.look_at.is_some_and(|at| now >= at) {
            watch.look_at = None;
            effects.push(Effect::Look(self.id));
        }
        Fate::Fine
    }

    pub fn next_wake(&self) -> Option<Time> {
        let (Doing::Withdrawn(Some(watch))
        | Doing::Leaving { watch, .. }
        | Doing::Settling { watch, .. }) = &self.doing
        else {
            return None;
        };
        Some(watch.look_at.map_or(watch.until, |at| at.min(watch.until)))
    }

    fn watch(&mut self) -> Option<&mut Watch> {
        match &mut self.doing {
            Doing::Withdrawn(watch) => watch.as_mut(),
            Doing::Leaving { watch, .. } | Doing::Settling { watch, .. } => Some(watch),
            _ => None,
        }
    }

    fn lose(&mut self) -> Fate {
        let warming = self.warming().is_some();
        self.doing = Doing::Lost;
        if warming {
            Fate::NotWarmed(Trouble::SlotUnconfirmed)
        } else {
            Fate::Unsure
        }
    }

    fn look(&self, now: Time, within: u64, effects: &mut Vec<Effect>) -> Watch {
        effects.push(Effect::Look(self.id));
        Watch {
            until: now.after(within),
            look_at: None,
        }
    }

    fn prime(&mut self, prefix: Arc<Prefix>, effects: &mut Vec<Effect>) {
        effects.push(Effect::Do(self.id, Task::Prime(prefix.clone())));
        self.doing = Doing::Priming(prefix);
    }

    fn settle(&mut self, now: Time, then: AfterIdle, effects: &mut Vec<Effect>) {
        self.doing = Doing::Settling {
            watch: self.look(now, SETTLE_LIMIT_MS, effects),
            then,
        };
    }

    fn settled(&mut self, effects: &mut Vec<Effect>) {
        let doing = std::mem::replace(&mut self.doing, Doing::Nothing);
        match doing {
            Doing::Settling {
                then: AfterIdle::Prime(prefix),
                ..
            } => self.prime(prefix, effects),
            Doing::Settling {
                then: AfterIdle::Keep(prefix),
                ..
            } => self.resident = Some(prefix),
            _ => {}
        }
    }
}
