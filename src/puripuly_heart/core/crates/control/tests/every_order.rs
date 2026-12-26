use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use puripuly_control::schedule::{
    Author, Base, Effect, End, Event, KeepId, KeyId, KeyStore, Lane, OpId, Resource, Save,
    Schedule, SessionId, Submission, Verdict, Work,
};

#[test]
fn a_stale_stop_leaves_a_queued_start_alone() {
    for resource in [
        Resource::Talk,
        Resource::Listen,
        Resource::Translation,
        Resource::AudioTest,
    ] {
        let mut schedule = Schedule::default();
        let submit = |id, lane, base| {
            Event::Submitted(Submission {
                op: OpId(id),
                lane,
                base,
                author: A,
                work: Work::Run,
            })
        };
        let switch = |on| Lane::Switch { resource, on };
        let stale = Base::Revision(schedule.revision());
        schedule.on_event(Event::Changed {
            author: B,
            visible: true,
        });
        schedule.on_event(submit(1, Lane::Line, Base::Any));
        schedule.on_event(submit(2, switch(true), Base::Any));
        assert_eq!(
            schedule.on_event(submit(3, switch(false), stale)),
            [Effect::Settle {
                op: OpId(3),
                verdict: Verdict::Conflict,
                saved: None,
            }]
        );
        let effects = schedule.on_event(Event::Ended {
            op: OpId(1),
            end: End::Completed,
        });
        assert!(effects.contains(&Effect::Run(OpId(2))));
    }
}

const A: Author = Author::Session(SessionId(1));
const B: Author = Author::Session(SessionId(2));
const KEY: KeyId = KeyId(1);
const MOST_STATES: usize = 400_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Command {
    Edit(Author),
    Exact,
    Key {
        by: Author,
        key: KeyId,
        settings: bool,
    },
    Switch(Resource, bool),
    Probe,
    Line,
    Locale,
}

impl Command {
    fn passing_stop(self) -> bool {
        matches!(
            self,
            Self::Switch(
                Resource::Talk | Resource::Listen | Resource::AudioTest,
                false
            )
        )
    }

    fn has_check(self) -> bool {
        self.saves_first() || matches!(self, Self::Key { .. })
    }

    fn key(self) -> Option<KeyId> {
        match self {
            Self::Key { key, .. } => Some(key),
            _ => None,
        }
    }

    fn saves_first(self) -> bool {
        matches!(self, Self::Switch(Resource::Talk | Resource::Listen, true))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Asked {
    Run,
    StoreKey,
    CheckKey,
    File,
    Save,
    RestoreKey,
    Activate,
    Verify,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Writer {
    Command(usize),
    Part(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kept {
    Unsent,
    Waiting,
    Writing,
    Answered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Status {
    Unsent,
    Waiting,
    Running { asked: Asked, stopping: bool },
    Settled(Verdict),
}

#[derive(Clone, Copy, Debug)]
enum Act {
    Submit(usize),
    Answer(usize, bool),
    Same(usize),
    Another(usize),
    Overtaken(usize),
    Stopped(usize),
    Decline(usize),
    Look(Author),
    Cancel(usize),
    Keep(usize),
    Kept(usize, Save),
    Elsewhere,
    Freeze,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct World<const COUNT: usize> {
    schedule: Schedule,
    status: [Status; COUNT],
    base: [u64; COUNT],
    saved: [Option<u64>; COUNT],
    unchanged: [bool; COUNT],
    key: [bool; COUNT],
    key_changed: [bool; COUNT],
    key_before: [Option<usize>; COUNT],
    key_moved_on: [bool; COUNT],
    proven: [bool; COUNT],
    held: BTreeMap<KeyId, usize>,
    begun_keys: Vec<usize>,
    activation_failed: [bool; COUNT],
    order: Vec<usize>,
    lane: Option<usize>,
    aside: Option<usize>,
    seen: [u64; 2],
    changes: Vec<(Author, u64)>,
    on: Resources,
    wanted: Resources,
    elsewhere: bool,
    frozen: bool,
    overtakes: bool,
    keeps: [Kept; 2],
    writer: Option<Writer>,
    prepared: BTreeSet<Writer>,
    file: BTreeSet<Writer>,
    told_saved: BTreeSet<Writer>,
}

type Resources = [Option<bool>; 4];

fn client(author: Author) -> usize {
    usize::from(author == B)
}

fn slot(resource: Resource) -> usize {
    match resource {
        Resource::Talk => 0,
        Resource::Listen => 1,
        Resource::Translation => 2,
        Resource::AudioTest => 3,
    }
}

impl<const COUNT: usize> World<COUNT> {
    fn new() -> Self {
        Self {
            schedule: Schedule::default(),
            status: [Status::Unsent; COUNT],
            base: [0; COUNT],
            saved: [None; COUNT],
            unchanged: [false; COUNT],
            key: [false; COUNT],
            key_changed: [false; COUNT],
            key_before: [None; COUNT],
            key_moved_on: [false; COUNT],
            proven: [false; COUNT],
            held: BTreeMap::new(),
            begun_keys: Vec::new(),
            activation_failed: [false; COUNT],
            order: Vec::new(),
            lane: None,
            aside: None,
            seen: [1, 1],
            changes: Vec::new(),
            on: [None; 4],
            wanted: [None; 4],
            elsewhere: false,
            frozen: false,
            overtakes: false,
            keeps: [Kept::Unsent; 2],
            writer: None,
            prepared: BTreeSet::new(),
            file: BTreeSet::new(),
            told_saved: BTreeSet::new(),
        }
    }

    fn act(&self, commands: &[Command], act: Act) -> Option<Result<Self, String>> {
        let mut world;
        let event = match act {
            Act::Submit(index) => {
                let twin_first = index > 0
                    && commands[index - 1] == commands[index]
                    && self.status[index - 1] == Status::Unsent;
                if self.status[index] != Status::Unsent || twin_first {
                    return None;
                }
                world = self.clone();
                world.status[index] = Status::Waiting;
                world.order.push(index);
                Event::Submitted(world.submission(commands, index))
            }
            Act::Answer(index, ok) => {
                let Status::Running { asked, stopping } = self.status[index] else {
                    return None;
                };
                let op = OpId(index as u64);
                let end = match (ok, asked) {
                    (_, Asked::File) | (false, Asked::Run) => return None,
                    (true, _) => End::Completed,
                    (false, Asked::CheckKey) => End::Failed,
                    (false, Asked::Verify) if commands[index].has_check() => End::Failed,
                    (false, _) => End::Degraded,
                };
                world = self.clone();
                match asked {
                    Asked::File => unreachable!("nobody answers a wait for the file"),
                    Asked::Run => {
                        world.switched(commands[index]);
                        Event::Ended { op, end }
                    }
                    Asked::CheckKey => {
                        if ok && !stopping {
                            world.proven[index] = true;
                            world.status[index] = Status::Waiting;
                            world.order.retain(|sent| *sent != index);
                            world.order.push(index);
                        }
                        Event::Ended { op, end }
                    }
                    Asked::StoreKey => {
                        world.key_changed[index] = ok;
                        if ok {
                            world.holds(commands, index);
                        }
                        let key = if ok {
                            KeyStore::Changed
                        } else {
                            KeyStore::Failed
                        };
                        Event::KeyStored { op, key }
                    }
                    Asked::RestoreKey => {
                        world.key[index] = !ok;
                        if ok && let Some(key) = commands[index].key() {
                            match self.key_before[index] {
                                Some(before) => world.held.insert(key, before),
                                None => world.held.remove(&key),
                            };
                        }
                        Event::KeyRestored { op, ok }
                    }
                    Asked::Save if ok => Event::Saved {
                        op,
                        save: Save::Done { visible: true },
                    },
                    Asked::Save => {
                        world.never_starts(commands[index]);
                        Event::Saved {
                            op,
                            save: Save::Failed,
                        }
                    }
                    Asked::Activate => {
                        world.activation_failed[index] = !ok;
                        Event::Ended { op, end }
                    }
                    Asked::Verify => {
                        world.activation_failed[index] |= end == End::Degraded;
                        world.switched(commands[index]);
                        Event::Ended { op, end }
                    }
                }
            }
            Act::Same(index) => {
                let Status::Running {
                    asked: asked @ (Asked::StoreKey | Asked::Save),
                    ..
                } = self.status[index]
                else {
                    return None;
                };
                let op = OpId(index as u64);
                world = self.clone();
                match asked {
                    Asked::StoreKey => {
                        world.holds(commands, index);
                        let key = KeyStore::Unchanged;
                        Event::KeyStored { op, key }
                    }
                    _ => {
                        let save = Save::Unchanged;
                        Event::Saved { op, save }
                    }
                }
            }
            Act::Another(index) | Act::Overtaken(index) => {
                let checked = matches!(act, Act::Overtaken(_));
                let stores = Status::Running {
                    asked: Asked::StoreKey,
                    stopping: false,
                };
                let holds_one = commands[index]
                    .key()
                    .is_some_and(|key| self.held.contains_key(&key));
                if self.status[index] != stores || !holds_one || self.proven[index] != checked {
                    return None;
                }
                world = self.clone();
                let key = if checked {
                    world.key_moved_on[index] = true;
                    KeyStore::Overtaken
                } else {
                    world.status[index] = Status::Running {
                        asked: Asked::CheckKey,
                        stopping: false,
                    };
                    KeyStore::AnotherKept
                };
                let op = OpId(index as u64);
                Event::KeyStored { op, key }
            }
            Act::Stopped(index) => {
                let Status::Running { stopping: true, .. } = self.status[index] else {
                    return None;
                };
                world = self.clone();
                world.switched(commands[index]);
                Event::Ended {
                    op: OpId(index as u64),
                    end: End::Stopped,
                }
            }
            Act::Decline(index) => {
                let Status::Running {
                    asked: Asked::Save, ..
                } = self.status[index]
                else {
                    return None;
                };
                if matches!(commands[index], Command::Key { .. }) {
                    return None;
                }
                world = self.clone();
                world.never_starts(commands[index]);
                Event::Saved {
                    op: OpId(index as u64),
                    save: Save::Declined,
                }
            }
            Act::Look(author) => {
                let revision = self.schedule.ledger().revision();
                if self.seen[client(author)] == revision {
                    return None;
                }
                world = self.clone();
                world.seen[client(author)] = revision;
                return Some(Ok(world));
            }
            Act::Cancel(index) => {
                if self.status[index] == Status::Unsent {
                    return None;
                }
                world = self.clone();
                if let Command::Switch(resource, true) = commands[index]
                    && !matches!(self.status[index], Status::Settled(_))
                {
                    world.wanted[slot(resource)] = None;
                }
                Event::CancelAsked(OpId(index as u64))
            }
            Act::Keep(index) => {
                if self.keeps[index] != Kept::Unsent {
                    return None;
                }
                world = self.clone();
                world.keeps[index] = Kept::Waiting;
                Event::KeepAsked(KeepId(index as u64))
            }
            Act::Kept(index, save) => {
                if self.keeps[index] != Kept::Writing {
                    return None;
                }
                world = self.clone();
                world.keeps[index] = Kept::Answered;
                Event::Kept {
                    keep: KeepId(index as u64),
                    save,
                }
            }
            Act::Elsewhere => {
                if self.elsewhere {
                    return None;
                }
                world = self.clone();
                world.elsewhere = true;
                Event::Changed {
                    author: Author::Core,
                    visible: true,
                }
            }
            Act::Freeze => {
                if self.frozen {
                    return None;
                }
                world = self.clone();
                world.frozen = true;
                Event::Frozen
            }
        };
        let before = self.schedule.ledger().revision();
        if let Event::Saved { save, .. } | Event::Kept { save, .. } = event {
            world.written(save);
        }
        let effects = world.schedule.on_event(event);
        let done = match event {
            Event::Saved {
                op,
                save: Save::Done { .. } | Save::Unchanged,
            } => Some(op.0 as usize),
            Event::KeyStored {
                op,
                key: KeyStore::Changed | KeyStore::Unchanged,
            } => {
                let bare = matches!(
                    commands[op.0 as usize],
                    Command::Key {
                        settings: false,
                        ..
                    }
                );
                bare.then_some(op.0 as usize)
            }
            _ => None,
        };
        let saves = matches!(
            event,
            Event::Saved {
                save: Save::Done { .. },
                ..
            }
        );
        let writes = done.is_some_and(|index| saves || world.key_changed[index]);
        let told = matches!(
            event,
            Event::Changed { .. }
                | Event::Kept {
                    save: Save::Done { .. },
                    ..
                }
        );
        let rises = u64::from(writes || told);
        if world.schedule.revision() != self.schedule.revision() + rises {
            return Some(Err(format!("the revision did not rise by {rises}")));
        }
        if let Some(index) = done {
            world.unchanged[index] = !writes;
            world.saved[index] = writes.then_some(world.schedule.revision());
        }
        if world.schedule.ledger().revision() > before {
            let author = match event {
                Event::Saved { op, .. } => world.author(commands, op.0 as usize),
                _ => Author::Core,
            };
            world.changes.push((author, before + 1));
        }
        Some(world.follow(commands, effects).map(|()| world))
    }

    fn holds(&mut self, commands: &[Command], index: usize) {
        self.key[index] = true;
        if let Some(key) = commands[index].key() {
            self.key_before[index] = self.held.insert(key, index);
        }
    }

    fn a_later_key_began(&self, commands: &[Command], index: usize) -> bool {
        let later = self.begun_keys.iter().skip_while(|key| **key != index);
        let mut later = later.skip(1);
        later.any(|other| commands[*other].key() == commands[index].key())
    }

    fn written(&mut self, save: Save) {
        let prepared = std::mem::take(&mut self.prepared);
        if let (Some(writer), Save::Done { .. }) = (self.writer.take(), save) {
            self.file = prepared;
            self.told_saved.insert(writer);
        }
    }

    fn writes(&mut self, writer: Writer) -> Result<(), String> {
        if let Some(other) = self.writer {
            return Err(format!("{writer:?} writes beside {other:?}"));
        }
        self.writer = Some(writer);
        self.prepared = self.file.clone();
        self.prepared.insert(writer);
        Ok(())
    }

    fn author(&self, commands: &[Command], index: usize) -> Author {
        match commands[index] {
            Command::Edit(by) | Command::Key { by, .. } => by,
            Command::Locale => B,
            _ => Author::Core,
        }
    }

    fn submission(&mut self, commands: &[Command], index: usize) -> Submission {
        let change = Work::Change {
            key: None,
            settings: true,
        };
        let author = self.author(commands, index);
        let (lane, base, work) = match commands[index] {
            Command::Edit(by) => {
                self.base[index] = self.seen[client(by)];
                (Lane::Ordered, Base::Seen(self.base[index]), change)
            }
            Command::Exact => {
                self.base[index] = self.schedule.revision();
                (Lane::Ordered, Base::Revision(self.base[index]), change)
            }
            Command::Key { key, settings, .. } => (
                Lane::Ordered,
                Base::Any,
                Work::Change {
                    key: Some(key),
                    settings,
                },
            ),
            Command::Locale => (Lane::Aside, Base::Any, change),
            Command::Probe => (Lane::Free, Base::Any, Work::Run),
            Command::Line => (Lane::Line, Base::Any, Work::Run),
            Command::Switch(resource, on) => {
                self.overtakes |= !on
                    && self
                        .lane
                        .is_some_and(|holder| commands[holder] == Command::Switch(resource, true));
                if !self.frozen {
                    self.wanted[slot(resource)] = Some(on);
                }
                let work = if commands[index].saves_first() {
                    Work::Change {
                        key: None,
                        settings: true,
                    }
                } else {
                    Work::Run
                };
                (Lane::Switch { resource, on }, Base::Any, work)
            }
        };
        Submission {
            op: OpId(index as u64),
            lane,
            base,
            author,
            work,
        }
    }

    fn switched(&mut self, command: Command) {
        if let Command::Switch(resource, on) = command {
            self.on[slot(resource)] = Some(on);
        }
    }

    fn never_starts(&mut self, command: Command) {
        if let Command::Switch(resource, true) = command
            && self.wanted[slot(resource)] == Some(true)
        {
            self.wanted[slot(resource)] = None;
        }
    }

    fn start_runs(&self, commands: &[Command], index: usize) -> bool {
        let Command::Switch(resource, false) = commands[index] else {
            return false;
        };
        (0..commands.len()).any(|start| {
            commands[start] == Command::Switch(resource, true)
                && matches!(self.status[start], Status::Running { .. })
        })
    }

    fn stop_runs(&self, commands: &[Command], index: usize) -> bool {
        let Command::Switch(resource, _) = commands[index] else {
            return false;
        };
        let stop = Command::Switch(resource, false);
        stop.passing_stop()
            && (0..commands.len()).any(|other| {
                commands[other] == stop && matches!(self.status[other], Status::Running { .. })
            })
    }

    fn stop_is_open(&self, commands: &[Command], start: usize) -> bool {
        let Command::Switch(resource, true) = commands[start] else {
            return false;
        };
        let stop = Command::Switch(resource, false);
        stop.passing_stop()
            && self.order.iter().any(|other| {
                commands[*other] == stop && !matches!(self.status[*other], Status::Settled(_))
            })
    }

    fn waits_for_a_switch(&self, commands: &[Command], index: usize) -> bool {
        if commands[index].passing_stop() {
            return self.start_runs(commands, index) || self.stop_runs(commands, index);
        }
        if commands[index] == Command::Locale {
            return false;
        }
        self.order
            .iter()
            .take_while(|sent| **sent != index)
            .chain([&index])
            .filter(|ahead| self.status[**ahead] == Status::Waiting)
            .any(|ahead| self.stop_is_open(commands, *ahead))
    }

    fn follow(&mut self, commands: &[Command], effects: Vec<Effect>) -> Result<(), String> {
        for effect in effects {
            let (OpId(op), asked) = match effect {
                Effect::Run(op) => (op, Asked::Run),
                Effect::StoreKey(op) => (op, Asked::StoreKey),
                Effect::CheckKey(op) => (op, Asked::CheckKey),
                Effect::Save(op) => {
                    self.writes(Writer::Command(op.0 as usize))?;
                    (op, Asked::Save)
                }
                Effect::Keep(KeepId(keep)) => {
                    let index = keep as usize;
                    if self.keeps[index] != Kept::Waiting {
                        return Err(format!("keep {keep} runs from {:?}", self.keeps[index]));
                    }
                    self.keeps[index] = Kept::Writing;
                    self.writes(Writer::Part(index))?;
                    continue;
                }
                Effect::RestoreKey(op) => (op, Asked::RestoreKey),
                Effect::Activate(op) => (op, Asked::Activate),
                Effect::Verify(op) => (op, Asked::Verify),
                Effect::Stop(OpId(op)) => {
                    match &mut self.status[op as usize] {
                        Status::Running { stopping, .. } if !*stopping => *stopping = true,
                        other => return Err(format!("{op} stopped from {other:?}")),
                    }
                    continue;
                }
                Effect::Settle {
                    op: OpId(op),
                    verdict,
                    saved,
                } => {
                    self.settle(commands, op as usize, verdict, saved)?;
                    continue;
                }
            };
            self.ask(commands, op as usize, asked)?;
        }
        for index in 0..commands.len() {
            let waits = matches!(
                self.status[index],
                Status::Running {
                    asked: Asked::File,
                    ..
                }
            );
            if !waits && self.schedule.waits_to_save(OpId(index as u64)) {
                self.ask(commands, index, Asked::File)?;
            }
            if commands[index] == Command::Probe && self.status[index] == Status::Waiting {
                return Err(format!("{index} did not begin when it was given"));
            }
        }
        Ok(())
    }

    fn ask(&mut self, commands: &[Command], index: usize, asked: Asked) -> Result<(), String> {
        match self.status[index] {
            Status::Waiting => {
                if self.frozen {
                    return Err(format!("{index} began after the freeze"));
                }
                self.begun(commands, index)?;
            }
            Status::Running {
                stopping: false, ..
            } => {}
            status => return Err(format!("{index} was asked for {asked:?} from {status:?}")),
        }
        if matches!(asked, Asked::CheckKey | Asked::Verify) {
            self.leave_lane(index);
        }
        if asked == Asked::StoreKey && !self.begun_keys.contains(&index) {
            self.begun_keys.push(index);
        }
        if asked == Asked::Save && matches!(commands[index], Command::Key { .. }) != self.key[index]
        {
            return Err(format!(
                "{index} saves settings about a key that is not stored"
            ));
        }
        self.status[index] = Status::Running {
            asked,
            stopping: false,
        };
        Ok(())
    }

    fn begun(&mut self, commands: &[Command], index: usize) -> Result<(), String> {
        match commands[index] {
            Command::Probe => return Ok(()),
            Command::Edit(by) if self.changed_by_another(by, self.base[index]) => {
                return Err(format!("{index} overwrites another client"));
            }
            Command::Exact if self.base[index] != self.schedule.revision() => {
                return Err(format!("{index} runs on another revision"));
            }
            _ => {}
        }
        if self.start_runs(commands, index) {
            return Err(format!("stop {index} ran beside its start"));
        }
        if self.stop_is_open(commands, index) {
            return Err(format!("start {index} ran beside a stop"));
        }
        if commands[index].passing_stop() {
            return if self.stop_runs(commands, index) {
                Err(format!("stop {index} ran beside another"))
            } else {
                Ok(())
            };
        }
        let aside = commands[index] == Command::Locale;
        let line = |holder: &usize| commands[*holder] == Command::Line;
        if let Some(holder) = self
            .aside
            .or(self.lane.filter(|holder| !(aside && line(holder))))
        {
            return Err(format!("{index} began beside {holder}"));
        }
        *(if aside {
            &mut self.aside
        } else {
            &mut self.lane
        }) = Some(index);
        for &earlier in self.order.iter().take_while(|sent| **sent != index) {
            let waits = self.status[earlier] == Status::Waiting
                && commands[earlier] != Command::Probe
                && !commands[earlier].passing_stop();
            let allowed =
                self.overtakes && commands[index] == Command::Switch(Resource::Translation, false);
            if waits && (commands[earlier] == Command::Locale) == aside && !allowed {
                return Err(format!("{index} overtook {earlier}"));
            }
        }
        Ok(())
    }

    fn leave_lane(&mut self, index: usize) {
        self.lane = self.lane.filter(|holder| *holder != index);
        self.aside = self.aside.filter(|holder| *holder != index);
    }

    fn settle(
        &mut self,
        commands: &[Command],
        index: usize,
        verdict: Verdict,
        saved: Option<u64>,
    ) -> Result<(), String> {
        let status = self.status[index];
        if matches!(status, Status::Unsent | Status::Settled(_)) {
            return Err(format!("{index} settled from {status:?}"));
        }
        if saved != self.saved[index] {
            return Err(format!(
                "{index} saved {:?} but reported {saved:?}",
                self.saved[index]
            ));
        }
        let kept = saved.is_some() || self.unchanged[index];
        let ran = matches!(status, Status::Running { .. });
        let key = matches!(commands[index], Command::Key { .. });
        let fits = match verdict {
            Verdict::Ran => ran && saved.is_none(),
            Verdict::Applied => kept && !self.activation_failed[index],
            Verdict::Degraded => kept && self.activation_failed[index],
            Verdict::Unverified => kept && (key || commands[index].saves_first()),
            Verdict::Declined => ran && saved.is_none() && !key,
            Verdict::Conflict => {
                !ran && match commands[index] {
                    Command::Edit(by) => self.changed_by_another(by, self.base[index]),
                    Command::Exact => self.base[index] != self.schedule.revision(),
                    _ => false,
                }
            }
            Verdict::KeyNotStored => ran && !self.key[index],
            Verdict::KeyRefused => ran && !kept && !self.key[index],
            Verdict::Overtaken => {
                !kept
                    && !self.key[index]
                    && (self.key_moved_on[index] || self.a_later_key_began(commands, index))
            }
            Verdict::NotSaved { key_lost } => {
                ran && saved.is_none() && self.key[index] == key_lost && (key || !key_lost)
            }
            Verdict::Cancelled | Verdict::Interrupted => {
                kept || !matches!(
                    status,
                    Status::Running {
                        asked: Asked::StoreKey | Asked::File | Asked::Save | Asked::RestoreKey,
                        ..
                    }
                )
            }
        };
        if !fits {
            return Err(format!("{index} was told {verdict:?} from {status:?}"));
        }
        if self.key[index] && !kept && verdict != (Verdict::NotSaved { key_lost: true }) {
            return Err(format!(
                "{index} left a key nobody was told about: {verdict:?}"
            ));
        }
        self.leave_lane(index);
        self.status[index] = Status::Settled(verdict);
        Ok(())
    }

    fn changed_by_another(&self, by: Author, base: u64) -> bool {
        self.changes
            .iter()
            .any(|(author, at)| *author != by && *at > base)
    }

    fn rules(&self, commands: &[Command]) -> Result<(), String> {
        if self.file != self.told_saved {
            return Err(format!(
                "the file has {:?} of {:?}",
                self.file, self.told_saved
            ));
        }
        for (key, holder) in &self.held {
            let kept = |later: &&usize| {
                let later = **later;
                let same = commands[later].key() == Some(*key);
                same && (self.saved[later].is_some() || self.unchanged[later])
            };
            let later = self.begun_keys.iter().skip_while(|begun| *begun != holder);
            if let Some(newer) = later.skip(1).find(kept) {
                return Err(format!("key {holder} replaced the newer key {newer}"));
            }
        }
        let file = |status: &Status| {
            matches!(
                status,
                Status::Running {
                    asked: Asked::File,
                    ..
                }
            )
        };
        if self.writer.is_none()
            && (self.keeps.contains(&Kept::Waiting) || self.status.iter().any(file))
        {
            return Err("somebody waits for a file nobody writes".to_owned());
        }
        for (index, command) in commands.iter().enumerate() {
            let Command::Switch(resource, true) = *command else {
                continue;
            };
            let Status::Running {
                stopping: false,
                asked: Asked::Run | Asked::Activate | Asked::Verify,
            } = self.status[index]
            else {
                continue;
            };
            let sent = self
                .order
                .iter()
                .position(|sent| *sent == index)
                .unwrap_or_default();
            if self.order[sent..]
                .iter()
                .any(|later| commands[*later] == Command::Switch(resource, false))
            {
                return Err(format!("start {index} ignored a later stop"));
            }
        }
        let busy = |index: &usize| matches!(self.status[*index], Status::Running { .. });
        if let Some(index) = (0..commands.len()).find(|index| {
            self.frozen
                && matches!(
                    self.status[*index],
                    Status::Running {
                        asked: Asked::Run | Asked::CheckKey | Asked::Activate | Asked::Verify,
                        stopping: false
                    }
                )
        }) {
            return Err(format!("{index} was not told to stop"));
        }
        let waiting = |index: &usize| {
            self.status[*index] == Status::Waiting && !self.waits_for_a_switch(commands, *index)
        };
        if let Some(stop) =
            (0..commands.len()).find(|index| commands[*index].passing_stop() && waiting(index))
        {
            return Err(format!("stop {stop} waits for something else"));
        }
        if self
            .lane
            .is_some_and(|holder| commands[holder] == Command::Line)
            && self.aside.is_none()
        {
            return match (0..commands.len())
                .find(|index| commands[*index] == Command::Locale && waiting(index))
            {
                Some(stuck) => Err(format!("{stuck} waits for a typed line")),
                None => Ok(()),
            };
        }
        if (0..commands.len()).any(|index| busy(&index))
            && (self.lane.is_some() || self.aside.is_some())
        {
            return Ok(());
        }
        if let Some(stuck) = (0..commands.len()).find(waiting) {
            return Err(format!("{stuck} waits for nothing"));
        }
        if (0..commands.len()).any(|index| busy(&index)) || self.writer.is_some() {
            return Ok(());
        }
        if !self.schedule.idle() {
            return Err("work is remembered after it settled".to_owned());
        }
        for (on, wanted) in self.on.iter().zip(&self.wanted) {
            if let (false, Some(wanted), Some(on)) = (self.frozen, wanted, on)
                && wanted != on
            {
                return Err(format!("the last wish was {wanted} but it is {on}"));
            }
        }
        Ok(())
    }
}

fn explore<const COUNT: usize>(commands: &[Command; COUNT], acts: &[Act], reachable: &[Verdict]) {
    let every: Vec<Act> = (0..commands.len())
        .flat_map(|index| {
            [
                Act::Submit(index),
                Act::Answer(index, true),
                Act::Answer(index, false),
                Act::Decline(index),
                Act::Stopped(index),
            ]
        })
        .chain(acts.iter().copied())
        .collect();
    let start = Rc::new(World::<COUNT>::new());
    let mut from = HashMap::with_capacity(MOST_STATES);
    from.insert(Rc::clone(&start), None);
    let mut queue = VecDeque::from([start]);
    while let Some(world) = queue.pop_front() {
        for &act in &every {
            let broken = match world.act(commands, act) {
                None => continue,
                Some(Err(rule)) => rule,
                Some(Ok(next)) => match from.entry(Rc::new(next)) {
                    Entry::Occupied(_) => continue,
                    Entry::Vacant(new) => match new.key().rules(commands) {
                        Err(rule) => rule,
                        Ok(()) => {
                            queue.push_back(Rc::clone(new.key()));
                            new.insert(Some((Rc::clone(&world), act)));
                            continue;
                        }
                    },
                },
            };
            let (mut path, mut at) = (vec![act], &world);
            while let Some(Some((before, act))) = from.get(at) {
                path.push(*act);
                at = before;
            }
            path.reverse();
            panic!("{broken}: {path:?} ({} states seen)", from.len());
        }
        assert!(from.len() < MOST_STATES, "state space no longer finite");
    }
    println!("{} states", from.len());
    for verdict in reachable {
        assert!(
            from.keys()
                .any(|world| world.status.contains(&Status::Settled(*verdict))),
            "{verdict:?} never happened"
        );
    }
}

#[test]
fn two_clients_edit_at_once() {
    explore(
        &[Command::Edit(A), Command::Edit(A), Command::Edit(B)],
        &[
            Act::Same(0),
            Act::Same(2),
            Act::Look(A),
            Act::Look(B),
            Act::Elsewhere,
            Act::Cancel(0),
        ],
        &[
            Verdict::Applied,
            Verdict::Degraded,
            Verdict::Declined,
            Verdict::Conflict,
            Verdict::NotSaved { key_lost: false },
            Verdict::Cancelled,
        ],
    );
}

#[test]
fn a_key_and_its_setting_change_together() {
    explore(
        &[
            Command::Key {
                by: A,
                key: KEY,
                settings: true,
            },
            Command::Key {
                by: B,
                key: KEY,
                settings: false,
            },
            Command::Edit(A),
        ],
        &[Act::Same(0), Act::Look(A), Act::Elsewhere, Act::Cancel(0)],
        &[
            Verdict::Applied,
            Verdict::Degraded,
            Verdict::Unverified,
            Verdict::KeyNotStored,
            Verdict::NotSaved { key_lost: false },
            Verdict::NotSaved { key_lost: true },
            Verdict::Conflict,
        ],
    );
}

fn key(by: Author, key: KeyId, settings: bool) -> Command {
    Command::Key { by, key, settings }
}

#[test]
fn a_checked_key_never_replaces_a_newer_one() {
    explore(
        &[key(A, KEY, true), key(B, KEY, true), key(A, KEY, false)],
        &[
            Act::Another(0),
            Act::Another(1),
            Act::Overtaken(1),
            Act::Cancel(1),
        ],
        &[
            Verdict::Applied,
            Verdict::KeyRefused,
            Verdict::Overtaken,
            Verdict::Cancelled,
            Verdict::NotSaved { key_lost: false },
        ],
    );
}

#[test]
fn a_key_check_holds_back_nothing_and_ends_with_the_app() {
    explore(
        &[
            key(A, KEY, true),
            key(A, KEY, true),
            Command::Edit(A),
            Command::Line,
        ],
        &[Act::Another(1), Act::Freeze],
        &[Verdict::KeyRefused, Verdict::Interrupted, Verdict::Applied],
    );
}

#[test]
fn a_key_of_another_service_leaves_a_check_alone() {
    let other = KeyId(2);
    explore(
        &[key(A, KEY, true), key(A, KEY, true), key(B, other, true)],
        &[Act::Another(1), Act::Another(2)],
        &[Verdict::Applied, Verdict::KeyRefused],
    );
}

#[test]
fn a_key_saved_in_between_does_not_hide_another_edit() {
    explore(
        &[
            Command::Key {
                by: A,
                key: KEY,
                settings: true,
            },
            Command::Edit(A),
        ],
        &[Act::Same(0), Act::Same(1), Act::Look(A), Act::Elsewhere],
        &[Verdict::Conflict, Verdict::Applied],
    );
}

#[test]
fn a_stop_overtakes_a_start() {
    let translation = Resource::Translation;
    explore(
        &[
            Command::Switch(translation, true),
            Command::Switch(translation, true),
            Command::Switch(translation, false),
            Command::Edit(A),
        ],
        &[Act::Cancel(0), Act::Cancel(3), Act::Freeze],
        &[Verdict::Ran, Verdict::Cancelled, Verdict::Interrupted],
    );
}

#[test]
fn a_typed_line_holds_back_all_but_stops_and_the_language() {
    explore(
        &[
            Command::Line,
            Command::Line,
            Command::Switch(Resource::Listen, true),
            Command::Switch(Resource::Listen, false),
            Command::Locale,
        ],
        &[Act::Freeze],
        &[
            Verdict::Ran,
            Verdict::Applied,
            Verdict::Cancelled,
            Verdict::Interrupted,
        ],
    );
}

#[test]
fn toggles_probes_and_exact_revisions_share_the_lane() {
    explore(
        &[
            Command::Switch(Resource::Listen, true),
            Command::Switch(Resource::Listen, false),
            Command::Switch(Resource::Translation, false),
            Command::Exact,
            Command::Probe,
        ],
        &[Act::Cancel(4)],
        &[Verdict::Ran, Verdict::Conflict, Verdict::Cancelled],
    );
}

#[test]
fn a_stop_waits_for_the_start_it_withdraws_and_a_later_start_waits_for_the_stop() {
    let listen = Resource::Listen;
    explore(
        &[
            Command::Switch(listen, true),
            Command::Switch(listen, false),
            Command::Switch(listen, true),
            Command::Switch(Resource::Talk, false),
        ],
        &[Act::Same(0), Act::Same(2), Act::Cancel(0), Act::Freeze],
        &[
            Verdict::Ran,
            Verdict::Unverified,
            Verdict::Cancelled,
            Verdict::Interrupted,
        ],
    );
}

#[test]
fn a_test_and_a_capture_start_and_stop_beside_each_other() {
    let (talk, test) = (Resource::Talk, Resource::AudioTest);
    explore(
        &[
            Command::Switch(test, true),
            Command::Switch(talk, true),
            Command::Switch(test, false),
            Command::Switch(talk, false),
        ],
        &[Act::Same(1), Act::Cancel(0), Act::Freeze],
        &[Verdict::Ran, Verdict::Unverified, Verdict::Cancelled],
    );
}

#[test]
fn a_stop_passes_a_change_and_the_start_of_another() {
    let (talk, listen) = (Resource::Talk, Resource::Listen);
    explore(
        &[
            Command::Switch(talk, true),
            Command::Edit(A),
            Command::Switch(listen, true),
            Command::Switch(talk, false),
        ],
        &[Act::Freeze],
        &[
            Verdict::Ran,
            Verdict::Applied,
            Verdict::Degraded,
            Verdict::Cancelled,
        ],
    );
}

const KEEPS: [Act; 9] = [
    Act::Keep(0),
    Act::Keep(1),
    Act::Kept(0, Save::Done { visible: false }),
    Act::Kept(0, Save::Failed),
    Act::Kept(1, Save::Done { visible: false }),
    Act::Kept(1, Save::Unchanged),
    Act::Same(0),
    Act::Cancel(0),
    Act::Freeze,
];

#[test]
fn parts_save_beside_commands_and_no_change_is_lost() {
    explore(
        &[
            Command::Key {
                by: A,
                key: KEY,
                settings: true,
            },
            Command::Exact,
        ],
        &KEEPS,
        &[
            Verdict::Applied,
            Verdict::Conflict,
            Verdict::NotSaved { key_lost: false },
            Verdict::NotSaved { key_lost: true },
            Verdict::Cancelled,
            Verdict::Interrupted,
        ],
    );
    explore(
        &[
            Command::Line,
            Command::Locale,
            Command::Switch(Resource::Talk, true),
        ],
        &KEEPS,
        &[Verdict::Ran, Verdict::Applied, Verdict::Interrupted],
    );
}

#[test]
fn nothing_goes_on_after_the_freeze() {
    explore(
        &[
            Command::Key {
                by: A,
                key: KEY,
                settings: true,
            },
            Command::Edit(B),
            Command::Probe,
        ],
        &[Act::Same(0), Act::Same(1), Act::Freeze],
        &[Verdict::Applied, Verdict::Interrupted],
    );
}
