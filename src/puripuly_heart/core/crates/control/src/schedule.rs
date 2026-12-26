use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeepId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Author {
    Core,
    Session(SessionId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    Talk,
    Listen,
    Translation,
    AudioTest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    Free,
    Aside,
    Ordered,
    Line,
    Switch { resource: Resource, on: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Base {
    Any,
    Revision(u64),
    Seen(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Work {
    Run,
    Change { key: Option<KeyId>, settings: bool },
}

impl Work {
    fn key(self) -> Option<KeyId> {
        match self {
            Self::Run => None,
            Self::Change { key, .. } => key,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Submission {
    pub op: OpId,
    pub lane: Lane,
    pub base: Base,
    pub author: Author,
    pub work: Work,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyStore {
    Changed,
    Unchanged,
    AnotherKept,
    Overtaken,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Save {
    Done { visible: bool },
    Unchanged,
    Declined,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum End {
    Completed,
    Degraded,
    Failed,
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    Submitted(Submission),
    KeyStored { op: OpId, key: KeyStore },
    Saved { op: OpId, save: Save },
    KeyRestored { op: OpId, ok: bool },
    Ended { op: OpId, end: End },
    CancelAsked(OpId),
    KeepAsked(KeepId),
    Kept { keep: KeepId, save: Save },
    Changed { author: Author, visible: bool },
    Frozen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    Ran,
    Applied,
    Degraded,
    Unverified,
    Declined,
    Conflict,
    KeyRefused,
    Overtaken,
    KeyNotStored,
    NotSaved { key_lost: bool },
    Cancelled,
    Interrupted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    Run(OpId),
    StoreKey(OpId),
    CheckKey(OpId),
    Save(OpId),
    Keep(KeepId),
    RestoreKey(OpId),
    Activate(OpId),
    Verify(OpId),
    Stop(OpId),
    Settle {
        op: OpId,
        verdict: Verdict,
        saved: Option<u64>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Latest {
    author: Author,
    at: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ledger {
    revision: u64,
    last: Option<Latest>,
    last_by_another: Option<Latest>,
}

impl Default for Ledger {
    fn default() -> Self {
        Self {
            revision: 1,
            last: None,
            last_by_another: None,
        }
    }
}

impl Ledger {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn changed(&mut self, author: Author) {
        self.revision += 1;
        let latest = Latest {
            author,
            at: self.revision,
        };
        if let Some(before) = self.last.replace(latest)
            && before.author != author
        {
            self.last_by_another = Some(before);
        }
    }

    pub fn changed_elsewhere(&self, base: u64, author: Author) -> bool {
        base > self.revision
            || [self.last, self.last_by_another]
                .into_iter()
                .flatten()
                .any(|latest| latest.author != author && latest.at > base)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stage {
    Waiting,
    Running,
    StoringKey,
    CheckingKey,
    KeyChecked,
    Saving,
    RestoringKey,
    Activating,
    Verifying,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Writer {
    Command(OpId),
    Part(KeepId),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Op {
    lane: Lane,
    base: Base,
    author: Author,
    work: Work,
    stage: Stage,
    stop: Option<Verdict>,
    key_changed: bool,
    saved: Option<u64>,
    degraded: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Schedule {
    frozen: bool,
    revision: u64,
    ledger: Ledger,
    ops: BTreeMap<OpId, Op>,
    waiting: VecDeque<OpId>,
    holder: Option<OpId>,
    waiting_aside: VecDeque<OpId>,
    aside: Option<OpId>,
    waiting_stops: VecDeque<OpId>,
    writer: Option<Writer>,
    waiting_writers: VecDeque<Writer>,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            frozen: false,
            revision: 1,
            ledger: Ledger::default(),
            ops: BTreeMap::new(),
            waiting: VecDeque::new(),
            holder: None,
            waiting_aside: VecDeque::new(),
            aside: None,
            waiting_stops: VecDeque::new(),
            writer: None,
            waiting_writers: VecDeque::new(),
        }
    }
}

impl Schedule {
    pub fn frozen(&self) -> bool {
        self.frozen
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    pub fn idle(&self) -> bool {
        self.ops.is_empty() && self.writer.is_none()
    }

    pub fn waits_to_save(&self, op: OpId) -> bool {
        self.waiting_writers.contains(&Writer::Command(op))
    }

    pub fn starting(&self, resource: Resource) -> bool {
        self.ops
            .values()
            .any(|op| op.lane == Lane::Switch { resource, on: true } && op.stop.is_none())
    }

    pub fn switching(&self, wanted: Resource) -> bool {
        self.ops
            .values()
            .any(|op| matches!(op.lane, Lane::Switch { resource, .. } if resource == wanted))
    }

    pub fn on_event(&mut self, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Submitted(submission) => self.submitted(submission, &mut effects),
            Event::KeyStored {
                op,
                key: KeyStore::Failed,
            } => self.settle(op, Verdict::KeyNotStored, &mut effects),
            Event::KeyStored {
                op,
                key: KeyStore::Overtaken,
            } => self.settle(op, Verdict::Overtaken, &mut effects),
            Event::KeyStored {
                op,
                key: KeyStore::AnotherKept,
            } => self.another_kept(op, &mut effects),
            Event::KeyStored { op, key } => {
                self.key_stored(op, key == KeyStore::Changed, &mut effects);
            }
            Event::Saved { op, save } => {
                self.saved(op, save, &mut effects);
                self.file_free(&mut effects);
            }
            Event::KeepAsked(keep) => self.write(Writer::Part(keep), &mut effects),
            Event::Kept { save, .. } => {
                if let Save::Done { visible } = save {
                    self.changed(Author::Core, visible);
                }
                self.file_free(&mut effects);
            }
            Event::KeyRestored { op, ok } => {
                self.settle(op, Verdict::NotSaved { key_lost: !ok }, &mut effects);
            }
            Event::Ended { op, end } => self.ended(op, end, &mut effects),
            Event::CancelAsked(op) => self.withdraw(op, Verdict::Cancelled, &mut effects),
            Event::Changed { author, visible } => {
                self.changed(author, visible);
            }
            Event::Frozen => {
                self.frozen = true;
                for op in self.ops.keys().copied().collect::<Vec<_>>() {
                    self.withdraw(op, Verdict::Interrupted, &mut effects);
                }
            }
        }
        self.advance(&mut effects);
        effects
    }

    fn write(&mut self, writer: Writer, effects: &mut Vec<Effect>) {
        if self.writer.is_some() {
            self.waiting_writers.push_back(writer);
            return;
        }
        self.writer = Some(writer);
        effects.push(match writer {
            Writer::Command(op) => Effect::Save(op),
            Writer::Part(keep) => Effect::Keep(keep),
        });
    }

    fn file_free(&mut self, effects: &mut Vec<Effect>) {
        self.writer = None;
        if let Some(next) = self.waiting_writers.pop_front() {
            self.write(next, effects);
        }
    }

    fn submitted(&mut self, submission: Submission, effects: &mut Vec<Effect>) {
        let Submission {
            op: id,
            lane,
            base,
            author,
            work,
        } = submission;
        let op = Op {
            lane,
            base,
            author,
            work,
            stage: Stage::Waiting,
            stop: None,
            key_changed: false,
            saved: None,
            degraded: false,
        };
        self.ops.insert(id, op);
        if self.frozen {
            self.settle(id, Verdict::Interrupted, effects);
            return;
        }
        match lane {
            Lane::Free => {
                self.begin(id, effects);
            }
            Lane::Aside => self.waiting_aside.push_back(id),
            Lane::Ordered | Lane::Line | Lane::Switch { on: true, .. } => {
                self.waiting.push_back(id);
            }
            Lane::Switch {
                resource,
                on: false,
            } => self.stop_wanted(id, resource, effects),
        }
    }

    fn stop_wanted(&mut self, id: OpId, resource: Resource, effects: &mut Vec<Effect>) {
        let start = Lane::Switch { resource, on: true };
        let overtaken = self.holder.filter(|holder| self.ops[holder].lane == start);
        if self.starting(resource) {
            if !self.admit(id, effects) {
                return;
            }
            self.ops.get_mut(&id).unwrap().base = Base::Any;
        }
        for op in self.of_lane(start) {
            self.withdraw(op, Verdict::Cancelled, effects);
        }
        if resource != Resource::Translation {
            self.waiting_stops.push_back(id);
        } else if overtaken.is_some() {
            let stops = self
                .waiting
                .iter()
                .take_while(|op| matches!(self.ops[*op].lane, Lane::Switch { on: false, .. }))
                .count();
            self.waiting.insert(stops, id);
        } else {
            self.waiting.push_back(id);
        }
    }

    fn of_lane(&self, lane: Lane) -> Vec<OpId> {
        self.ops
            .iter()
            .filter(|(_, op)| op.lane == lane)
            .map(|(id, _)| *id)
            .collect()
    }

    fn stop_must_wait(&self, stop: OpId) -> bool {
        let Lane::Switch { resource, .. } = self.ops[&stop].lane else {
            return false;
        };
        let (start, stop) = [true, false].map(|on| Lane::Switch { resource, on }).into();
        self.ops.values().any(|op| {
            op.lane == start && op.stop.is_some() || op.lane == stop && op.stage != Stage::Waiting
        })
    }

    fn stop_still_open(&self, start: OpId) -> bool {
        let Lane::Switch { resource, on: true } = self.ops[&start].lane else {
            return false;
        };
        let stop = Lane::Switch {
            resource,
            on: false,
        };
        resource != Resource::Translation && self.ops.values().any(|op| op.lane == stop)
    }

    fn withdraw(&mut self, id: OpId, verdict: Verdict, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get_mut(&id) else {
            return;
        };
        if matches!(op.stage, Stage::Waiting | Stage::KeyChecked) {
            self.waiting.retain(|waiting| *waiting != id);
            self.waiting_aside.retain(|waiting| *waiting != id);
            self.waiting_stops.retain(|waiting| *waiting != id);
            self.settle(id, verdict, effects);
        } else if op.stop.is_none() {
            op.stop = Some(verdict);
            if matches!(
                op.stage,
                Stage::Running | Stage::CheckingKey | Stage::Activating | Stage::Verifying
            ) {
                effects.push(Effect::Stop(id));
            }
        }
    }

    fn advance(&mut self, effects: &mut Vec<Effect>) {
        while let Some(place) = self
            .waiting_stops
            .iter()
            .position(|stop| !self.stop_must_wait(*stop))
            && let Some(next) = self.waiting_stops.remove(place)
        {
            self.begin(next, effects);
        }
        while self.aside.is_none() {
            let passable = self
                .holder
                .is_none_or(|holder| self.ops[&holder].lane == Lane::Line);
            if passable && let Some(next) = self.waiting_aside.pop_front() {
                self.aside = self.begin(next, effects).then_some(next);
            } else if self.holder.is_none()
                && let Some(next) = self.waiting.front().copied()
                && !self.stop_still_open(next)
            {
                self.waiting.pop_front();
                self.holder = self.begin(next, effects).then_some(next);
            } else {
                break;
            }
        }
    }

    fn admit(&mut self, id: OpId, effects: &mut Vec<Effect>) -> bool {
        let op = &self.ops[&id];
        let conflict = match op.base {
            Base::Any => false,
            Base::Revision(revision) => revision != self.revision,
            Base::Seen(settings) => self.ledger.changed_elsewhere(settings, op.author),
        };
        if conflict {
            self.settle(id, Verdict::Conflict, effects);
            return false;
        }
        true
    }

    fn begin(&mut self, id: OpId, effects: &mut Vec<Effect>) -> bool {
        if !self.admit(id, effects) {
            return false;
        }
        let first = match self.ops[&id].work {
            Work::Run => Stage::Running,
            Work::Change { key: Some(key), .. } => {
                self.overtake_checks(id, key, effects);
                Stage::StoringKey
            }
            Work::Change { key: None, .. } => Stage::Saving,
        };
        self.enter(id, first, effects);
        true
    }

    fn overtake_checks(&mut self, by: OpId, key: KeyId, effects: &mut Vec<Effect>) {
        let checked = |op: &Op| {
            op.work.key() == Some(key) && matches!(op.stage, Stage::CheckingKey | Stage::KeyChecked)
        };
        let overtaken: Vec<OpId> = self
            .ops
            .iter()
            .filter(|(id, op)| **id != by && checked(op))
            .map(|(id, _)| *id)
            .collect();
        for id in overtaken {
            self.withdraw(id, Verdict::Overtaken, effects);
        }
    }

    fn another_kept(&mut self, id: OpId, effects: &mut Vec<Effect>) {
        match self.ops[&id].stop {
            Some(verdict) => self.settle(id, verdict, effects),
            None => {
                self.leave_lane(id);
                self.enter(id, Stage::CheckingKey, effects);
            }
        }
    }

    fn key_checked(&mut self, id: OpId, end: End, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get_mut(&id) else {
            return;
        };
        match op.stop {
            Some(verdict) => self.settle(id, verdict, effects),
            None if end == End::Completed => {
                op.stage = Stage::KeyChecked;
                self.waiting.push_back(id);
            }
            None => self.settle(id, Verdict::KeyRefused, effects),
        }
    }

    fn enter(&mut self, id: OpId, stage: Stage, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get_mut(&id) else {
            return;
        };
        if stage == Stage::Activating
            && let Some(verdict) = op.stop
        {
            self.settle(id, verdict, effects);
            return;
        }
        op.stage = stage;
        let effect = match stage {
            Stage::Waiting | Stage::KeyChecked | Stage::Running => Effect::Run(id),
            Stage::StoringKey => Effect::StoreKey(id),
            Stage::CheckingKey => Effect::CheckKey(id),
            Stage::Saving => return self.write(Writer::Command(id), effects),
            Stage::RestoringKey => Effect::RestoreKey(id),
            Stage::Activating => Effect::Activate(id),
            Stage::Verifying => Effect::Verify(id),
        };
        effects.push(effect);
    }

    fn key_stored(&mut self, id: OpId, changed: bool, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get_mut(&id) else {
            return;
        };
        op.key_changed = changed;
        if matches!(op.work, Work::Change { settings: true, .. }) {
            self.enter(id, Stage::Saving, effects);
        } else {
            self.saved(id, Save::Unchanged, effects);
        }
    }

    fn saved(&mut self, id: OpId, save: Save, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get(&id) else { return };
        let (author, has_key) = (op.author, op.work.key().is_some());
        let written = match save {
            Save::Done { visible } => Some(visible),
            _ => op.key_changed.then_some(false),
        };
        match save {
            Save::Done { .. } | Save::Unchanged => {
                let revision = written.map(|visible| self.changed(author, visible));
                self.ops.entry(id).and_modify(|op| op.saved = revision);
                self.enter(id, Stage::Activating, effects);
            }
            Save::Failed | Save::Declined if has_key => {
                self.enter(id, Stage::RestoringKey, effects);
            }
            Save::Failed => self.settle(id, Verdict::NotSaved { key_lost: false }, effects),
            Save::Declined => self.settle(id, Verdict::Declined, effects),
        }
    }

    fn ended(&mut self, id: OpId, end: End, effects: &mut Vec<Effect>) {
        let Some(op) = self.ops.get_mut(&id) else {
            return;
        };
        if end == End::Stopped {
            let verdict = op.stop.unwrap_or(Verdict::Interrupted);
            self.settle(id, verdict, effects);
            return;
        }
        let verdict = match op.stage {
            Stage::CheckingKey => return self.key_checked(id, end, effects),
            Stage::Activating => {
                op.degraded = end != End::Completed;
                match op.stop {
                    Some(verdict) => verdict,
                    None => {
                        self.leave_lane(id);
                        self.enter(id, Stage::Verifying, effects);
                        return;
                    }
                }
            }
            Stage::Verifying if end == End::Failed => Verdict::Unverified,
            Stage::Verifying if op.degraded || end == End::Degraded => Verdict::Degraded,
            Stage::Verifying => Verdict::Applied,
            _ => Verdict::Ran,
        };
        self.settle(id, verdict, effects);
    }

    fn changed(&mut self, author: Author, visible: bool) -> u64 {
        self.revision += 1;
        if visible {
            self.ledger.changed(author);
        }
        self.revision
    }

    fn leave_lane(&mut self, id: OpId) {
        for lane in [&mut self.holder, &mut self.aside] {
            if *lane == Some(id) {
                *lane = None;
            }
        }
    }

    fn settle(&mut self, id: OpId, verdict: Verdict, effects: &mut Vec<Effect>) {
        if let Some(op) = self.ops.remove(&id) {
            self.leave_lane(id);
            effects.push(Effect::Settle {
                op: id,
                verdict,
                saved: op.saved,
            });
        }
    }
}
