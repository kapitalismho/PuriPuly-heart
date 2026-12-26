use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use puripuly_catalog::{Outcome, Receipt, Status};
use puripuly_messages::Operation;
use tokio::sync::oneshot;

use crate::answer::{Answer, Shown};
use crate::schedule::{OpId, SessionId};

const ACTIVE: usize = 256;
const RETAINED: usize = 256;
const SHOWN: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Name {
    Client(String),
    Request(String),
    Core,
}

#[derive(Debug)]
pub(crate) struct Record {
    pub id: String,
    pub name: Name,
    pub command: String,
    pub subject: Option<String>,
    pub quiet: bool,
    pub cancellable: bool,
    pub answer: Option<Answer>,
    pub saved: Option<u64>,
    begun: Option<Outcome>,
    revision: u64,
    progress: Option<u8>,
    signature: u64,
    ended: Option<u64>,
    followers: Vec<SessionId>,
    waiters: Vec<oneshot::Sender<Receipt>>,
}

pub(crate) struct Ended<'a> {
    pub record: &'a Record,
    pub followers: Vec<SessionId>,
    pub waiters: Vec<oneshot::Sender<Receipt>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Submitted {
    New(OpId),
    Known(OpId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    Reused,
    Full,
}

pub(crate) struct Request<'a> {
    pub name: Name,
    pub command: &'a str,
    pub subject: Option<String>,
    pub quiet: bool,
    pub cancellable: bool,
    pub input: &'a str,
    pub revision: u64,
}

#[derive(Default)]
pub(crate) struct Operations {
    last: u64,
    records: BTreeMap<OpId, Record>,
    ended: VecDeque<OpId>,
    endings: u64,
    names: HashMap<Name, OpId>,
    hasher: RandomState,
    moved: bool,
}

impl Record {
    pub fn receipt(&self, instance: &str) -> Receipt {
        let request = match &self.name {
            Name::Client(id) | Name::Request(id) => id,
            Name::Core => &self.id,
        };
        let outcome = match (&self.answer, &self.begun) {
            (Some(answer), _) => answer.outcome.clone(),
            (None, Some(begun)) => begun.clone(),
            (None, None) => Outcome::new(Status::Accepted),
        };
        Receipt {
            instance_id: instance.to_owned(),
            operation_id: self.id.clone(),
            request_id: request.clone(),
            revision: self.revision,
            outcome,
        }
    }

    pub fn operation(&self) -> Option<Operation> {
        let Name::Client(id) = &self.name else {
            return None;
        };
        let running = Shown::new(puripuly_messages::OperationStatus::Running);
        let shown = self
            .answer
            .as_ref()
            .map_or(&running, |answer| &answer.shown);
        Some(Operation {
            id: id.clone(),
            command: self.command.clone(),
            status: shown.status,
            progress_percent: self.progress.filter(|_| self.answer.is_none()),
            code: shown.code.clone(),
            message: shown.message.clone(),
            field: shown.field.clone(),
            needs: shown.needs.clone(),
            diagnostic_id: shown.diagnostic_id.clone(),
        })
    }
}

impl Operations {
    pub fn submit(&mut self, request: Request<'_>) -> Result<Submitted, Refusal> {
        let Request {
            name,
            command,
            subject,
            quiet,
            cancellable,
            input,
            revision,
        } = request;
        let signature = self.hasher.hash_one((command, input));
        if let Some(op) = self.names.get(&name).copied() {
            return match self.records.get(&op) {
                Some(record) if record.signature == signature => Ok(Submitted::Known(op)),
                _ => Err(Refusal::Reused),
            };
        }
        let active = self
            .records
            .values()
            .filter(|record| record.answer.is_none())
            .count();
        if active >= ACTIVE && name != Name::Core {
            return Err(Refusal::Full);
        }
        self.last += 1;
        let op = OpId(self.last);
        if name != Name::Core {
            self.names.insert(name.clone(), op);
        }
        let record = Record {
            id: uuid::Uuid::new_v4().to_string(),
            name,
            command: command.to_owned(),
            subject,
            quiet,
            cancellable,
            answer: None,
            saved: None,
            begun: None,
            revision,
            progress: None,
            signature,
            ended: None,
            followers: Vec::new(),
            waiters: Vec::new(),
        };
        self.records.insert(op, record);
        self.moved = true;
        Ok(Submitted::New(op))
    }

    pub fn get(&self, op: OpId) -> Option<&Record> {
        self.records.get(&op)
    }

    pub fn by_client_id(&self, id: &str) -> Option<OpId> {
        self.names.get(&Name::Client(id.to_owned())).copied()
    }

    pub fn by_id(&self, id: &str) -> Option<OpId> {
        self.records
            .iter()
            .find(|(_, record)| record.id == id)
            .map(|(op, _)| *op)
    }

    pub fn follow(&mut self, op: OpId, session: SessionId) -> bool {
        let Some(record) = self.records.get_mut(&op) else {
            return false;
        };
        if record.answer.is_some() {
            return false;
        }
        if !record.followers.contains(&session) {
            record.followers.push(session);
        }
        true
    }

    pub fn wait(&mut self, op: OpId) -> Option<oneshot::Receiver<Receipt>> {
        let record = self
            .records
            .get_mut(&op)
            .filter(|record| record.answer.is_none())?;
        let (done, finished) = oneshot::channel();
        record.waiters.retain(|waiter| !waiter.is_closed());
        record.waiters.push(done);
        Some(finished)
    }

    pub fn begun(&mut self, op: OpId, outcome: Outcome) {
        if let Some(record) = self.records.get_mut(&op) {
            record.begun = Some(outcome);
        }
    }

    pub fn progress(&mut self, subject: &str, percent: Option<u8>) {
        for record in self.records.values_mut() {
            if record.subject.as_deref() == Some(subject) && record.answer.is_none() {
                self.moved |= record.progress != percent;
                record.progress = percent;
            }
        }
    }

    pub fn finish(
        &mut self,
        op: OpId,
        answer: Answer,
        saved: Option<u64>,
        revision: u64,
    ) -> Option<Ended<'_>> {
        self.records.get(&op)?;
        while self.ended.len() >= RETAINED
            && let Some(oldest) = self.ended.pop_front()
        {
            if let Some(record) = self.records.remove(&oldest) {
                self.names.remove(&record.name);
            }
        }
        self.moved = true;
        self.endings += 1;
        self.ended.push_back(op);
        let record = self.records.get_mut(&op)?;
        record.answer = Some(answer);
        record.saved = saved;
        record.revision = revision;
        record.ended = Some(self.endings);
        Some(Ended {
            followers: std::mem::take(&mut record.followers),
            waiters: std::mem::take(&mut record.waiters),
            record,
        })
    }

    pub fn forget_result(&mut self, op: OpId) {
        if let Some(answer) = self
            .records
            .get_mut(&op)
            .and_then(|record| record.answer.as_mut())
        {
            answer.shown.result = None;
        }
    }

    pub fn moved(&mut self) -> bool {
        std::mem::take(&mut self.moved)
    }

    pub fn shown(&self) -> Vec<Arc<Operation>> {
        let hidden = self
            .ended
            .iter()
            .rev()
            .filter_map(|op| self.records.get(op))
            .filter(|record| matches!(record.name, Name::Client(_)))
            .nth(SHOWN)
            .and_then(|record| record.ended);
        self.records
            .values()
            .filter(|record| record.ended.is_none() || record.ended > hidden)
            .filter_map(Record::operation)
            .map(Arc::new)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(operations: &mut Operations, id: &str, input: &str) -> Result<Submitted, Refusal> {
        operations.submit(Request {
            name: Name::Client(id.to_owned()),
            command: "typing.set",
            subject: None,
            quiet: true,
            cancellable: false,
            input,
            revision: 1,
        })
    }

    fn finish(operations: &mut Operations, op: OpId) -> bool {
        let ended = operations.finish(op, Answer::applied(), None, 1);
        ended.is_some_and(|ended| ended.record.answer.is_some())
    }

    #[test]
    fn the_same_id_joins_and_other_input_is_refused() {
        let mut operations = Operations::default();
        let first = ask(&mut operations, "a", "1").unwrap();
        assert_eq!(first, Submitted::New(OpId(1)));
        assert_eq!(
            ask(&mut operations, "a", "1"),
            Ok(Submitted::Known(OpId(1)))
        );
        assert_eq!(ask(&mut operations, "a", "2"), Err(Refusal::Reused));
        assert!(finish(&mut operations, OpId(1)));
        assert_eq!(
            ask(&mut operations, "a", "1"),
            Ok(Submitted::Known(OpId(1)))
        );
    }

    #[test]
    fn only_finished_operations_make_room_and_running_ones_fill_it() {
        let mut operations = Operations::default();
        for number in 0..ACTIVE {
            ask(&mut operations, &format!("held {number}"), "").unwrap();
        }
        assert_eq!(ask(&mut operations, "more", ""), Err(Refusal::Full));
        assert!(finish(&mut operations, OpId(5)));
        for number in 0..=RETAINED {
            let Ok(Submitted::New(op)) = ask(&mut operations, &format!("short {number}"), "")
            else {
                panic!("refused");
            };
            assert!(finish(&mut operations, op));
        }
        assert_eq!(operations.by_client_id("held 4"), None);
        assert_eq!(operations.by_client_id("held 0"), Some(OpId(1)));
        assert_eq!(operations.shown().len(), ACTIVE - 1 + SHOWN);
    }

    #[test]
    fn whoever_waits_is_told_however_many_finished_before() {
        let session = SessionId(1);
        for between in 0..=2 * RETAINED {
            let mut operations = Operations::default();
            for name in ["first", "second"] {
                ask(&mut operations, name, "").unwrap();
            }
            let (first, second) = (OpId(1), OpId(2));
            assert!(operations.follow(first, session));
            drop(operations.wait(first).unwrap());
            let _waiting = operations.wait(first).unwrap();
            let mut short = Vec::new();
            for number in 0..between {
                let id = format!("short {number}");
                let Ok(Submitted::New(op)) = ask(&mut operations, &id, "") else {
                    panic!("refused");
                };
                assert!(finish(&mut operations, op));
                short.push(op);
            }
            let ended = operations
                .finish(first, Answer::applied(), None, 1)
                .unwrap();
            assert_eq!((ended.followers, ended.waiters.len()), (vec![session], 1));
            assert!(finish(&mut operations, second));

            let kept: Vec<OpId> = operations.records.keys().copied().collect();
            let mut newest = short.split_off(between.saturating_sub(RETAINED - 2));
            newest.splice(..0, [first, second]);
            assert_eq!(kept, newest, "after {between}");
            let shown = operations.shown();
            assert_eq!(shown.len(), (between + 2).min(SHOWN));
            assert_eq!((&*shown[0].id, &*shown[1].id), ("first", "second"));
        }
    }
}
