use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt;
use std::rc::Rc;

use puripuly_settings::ManagedConnection;

use super::*;

const LIMIT: usize = 3_000_000;
const INSTALLATION: &str = "installation";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Held {
    Creating,
    RetryReady,
    Failed,
    Offered { key: u8, expired: bool },
    Active { key: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Budget {
    operations: u8,
    crashes: u8,
    losses: u8,
    faults: u8,
    questions: u8,
}

struct Story {
    before: Option<Rc<Story>>,
    step: String,
}

#[derive(Clone)]
struct World {
    kept: Kept,
    running: Option<(Machine, Effect)>,
    broker: BTreeMap<String, Held>,
    late: Vec<String>,
    exchanged: bool,
    keys: u8,
    left: Budget,
    story: Option<Rc<Story>>,
}

impl fmt::Debug for World {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut steps = Vec::new();
        let mut story = self.story.as_ref();
        while let Some(told) = story {
            steps.push(told.step.as_str());
            story = told.before.as_ref();
        }
        for step in steps.iter().rev() {
            writeln!(formatter, "  {step}")?;
        }
        let effect = self.running.as_ref().map(|(_, effect)| effect);
        write!(
            formatter,
            "  broker {:?}, late {:?}, {effect:?}",
            self.broker, self.late
        )
    }
}

fn id(number: u8) -> String {
    format!("ph-mop-v1_{number:032}")
}

fn new_id(count: u8, source: Source) -> String {
    id(2 * count + u8::from(source == Source::Qq))
}

fn is_of_one_account(operation: &str, other: &str) -> bool {
    let is_even = |id: &str| id.ends_with(['0', '2', '4', '6', '8']);
    is_even(operation) == is_even(other)
}

fn token(operation: &str) -> Secret {
    format!("{:0>43}", &operation[10..]).into()
}

fn ticket(operation: &str) -> Ticket {
    Ticket {
        operation_id: operation.to_owned(),
        installation_id: INSTALLATION.to_owned(),
        token: token(operation),
    }
}

fn delivery(key: u8) -> Delivery {
    Delivery {
        key: format!("key {key}").into(),
        reference: format!("reference {key}"),
        expires_at: None,
        user: None,
        id: format!("delivery {key}"),
        ack_token: format!("token {key}").into(),
        ack_expires_at: None,
    }
}

fn nothing() -> Kept {
    let slot = Slot {
        key: Reading::Missing,
        binding: Reading::Missing,
        ack_token: Reading::Missing,
    };
    Kept {
        saved: ManagedConnection::default(),
        resume_token: Reading::Missing,
        discord: slot.clone(),
        qq: slot,
    }
}

impl World {
    fn new(kept: Kept, left: Budget) -> Self {
        Self {
            kept,
            running: None,
            broker: BTreeMap::new(),
            late: Vec::new(),
            exchanged: false,
            keys: 0,
            left,
            story: None,
        }
    }

    fn fingerprint(&self) -> String {
        let mut text = format!(
            "{:?}{:?}{:?}{:?}{}{}{:?}",
            self.kept, self.running, self.broker, self.late, self.exchanged, self.keys, self.left
        );
        let machine = self.running.as_ref().map(|(machine, _)| &machine.kept);
        for kept in [Some(&self.kept), machine].into_iter().flatten() {
            let slots = [&kept.discord, &kept.qq];
            let secrets = slots.iter().flat_map(|slot| [&slot.key, &slot.ack_token]);
            for secret in secrets.chain([&kept.resume_token]) {
                text.push_str(secret.found().map_or("-", Secret::expose));
                text.push('|');
            }
        }
        text
    }

    fn begin(&self, goal: Goal) -> Self {
        let mut world = self.clone();
        world.tell(&goal);
        world.running = Some(Machine::begin(goal, world.kept.clone()));
        world.holds();
        world
    }

    fn goes_on(mut self, event: Event) -> Self {
        let (mut machine, effect) = self.running.take().expect("a run");
        let effect = match (effect, event) {
            (Effect::End(_), _) => return self,
            (_, event) => {
                self.tell(&event);
                machine.on_event(event)
            }
        };
        self.running = Some((machine, effect));
        self.holds();
        self
    }

    fn crashes(&self) -> Option<Self> {
        let mut world = self.clone();
        world.left.crashes = world.left.crashes.checked_sub(1)?;
        world.running = None;
        world.tell(&"crash");
        Some(world)
    }

    fn holds(&self) {
        let key = |source| self.kept.slot(source).key.found();
        let both = key(Source::Discord).is_some() && key(Source::Qq).is_some();
        assert!(!both, "two accounts: {self:?}");
        for source in Source::ALL {
            if self.kept.usable(source) != Reading::Found(()) {
                continue;
            }
            let Some(binding) = self.kept.slot(source).binding.found() else {
                continue;
            };
            let operation = &binding
                .as_ref()
                .expect("own bindings are whole")
                .operation_id;
            assert!(
                matches!(self.broker.get(operation), Some(Held::Active { .. })),
                "a key nobody acknowledged is used: {self:?}"
            );
        }
        let Some((machine, effect)) = &self.running else {
            return;
        };
        match effect {
            Effect::End(Ok(())) => {
                let usable = self.kept.usable(machine.goal.source());
                assert_eq!(usable, Reading::Found(()), "{self:?}");
            }
            Effect::Outside(Outside::Acknowledge(receipt)) => {
                let slot = self.kept.slot(machine.goal.source());
                let key = slot.key.found().map(Secret::expose);
                let stored = receipt.reference.replace("reference", "key");
                assert_eq!(key, Some(stored.as_str()), "{self:?}");
                assert_eq!(slot.ack_token.found(), Some(&receipt.token), "{self:?}");
                let binding = slot.binding.found().and_then(Option::as_ref);
                let binding = binding.map(|binding| &binding.managed_credential_ref);
                assert_eq!(binding, Some(&receipt.reference), "{self:?}");
            }
            Effect::Outside(Outside::Issue(ticket)) => {
                let saved = &self.kept.saved;
                assert_eq!(
                    saved.pending_managed_operation_id.as_ref(),
                    Some(&ticket.operation_id),
                    "an operation nobody could resume: {self:?}"
                );
                assert_eq!(self.kept.resume_token.found(), Some(&ticket.token));
            }
            Effect::Write(Write::Settings(Edit::Begin(..))) => {
                let saved = &self.kept.saved;
                assert_eq!(saved.pending_managed_operation_id, None, "{self:?}");
            }
            _ => {}
        }
    }

    fn tell(&mut self, step: &dyn fmt::Debug) {
        let before = self.story.take();
        self.story = Some(Rc::new(Story {
            before,
            step: format!("{step:?}"),
        }));
    }

    fn key(&mut self) -> u8 {
        self.keys += 1;
        self.keys
    }

    fn offer(&mut self, operation: &str) -> Delivery {
        let key = self.key();
        let offered = Held::Offered {
            key,
            expired: false,
        };
        self.broker.insert(operation.to_owned(), offered);
        delivery(key)
    }

    fn standing(&self, operation: &str) -> Standing {
        match self.broker.get(operation) {
            None => Standing::Unknown,
            Some(Held::Creating) => Standing::Waiting,
            Some(Held::RetryReady) => Standing::Ready { again: true },
            Some(Held::Failed) => Standing::Failed { expired: true },
            Some(Held::Active { key }) => Standing::Active {
                reference: delivery(*key).reference,
            },
            Some(Held::Offered { key, .. }) => Standing::Deliverable {
                delivery_id: delivery(*key).id,
                reference: delivery(*key).reference,
            },
        }
    }

    fn issues(&self, operation: &str) -> Vec<(Self, Issued)> {
        if self.broker.contains_key(operation) {
            return vec![(self.clone(), Issued::Failed)];
        }
        if self.has_another_key(operation) {
            return vec![(self.clone(), Issued::Refused { busy: false })];
        }
        let mut answers = Vec::new();
        let mut world = self.clone();
        let delivery = world.offer(operation);
        answers.push((world, Issued::Key(delivery)));
        let mut world = self.clone();
        world.broker.insert(operation.to_owned(), Held::Creating);
        answers.push((world, Issued::Lost));
        answers
    }

    fn has_another_key(&self, operation: &str) -> bool {
        self.broker.iter().any(|(other, held)| {
            other != operation
                && is_of_one_account(other, operation)
                && !matches!(held, Held::Failed | Held::RetryReady)
        })
    }

    fn resumes(&self, operation: &str) -> Vec<(Self, Option<Standing>)> {
        let mut world = self.clone();
        match self.broker.get(operation) {
            Some(Held::RetryReady | Held::Offered { expired: true, .. })
                if !self.has_another_key(operation) =>
            {
                let delivery = world.offer(operation);
                let mut creating = self.clone();
                creating.broker.insert(operation.to_owned(), Held::Creating);
                vec![
                    (world, Some(Standing::Delivered(delivery))),
                    (creating, Some(Standing::Waiting)),
                    (self.clone(), Some(Standing::Ready { again: true })),
                ]
            }
            _ => vec![(world, Some(self.standing(operation)))],
        }
    }

    fn acknowledges(&self, receipt: &Receipt) -> (Self, Acknowledged) {
        let mut world = self.clone();
        for held in world.broker.values_mut() {
            match held {
                Held::Offered { key, expired } if delivery(*key).id == receipt.delivery_id => {
                    if *expired {
                        return (world, Acknowledged::Void);
                    }
                    *held = Held::Active { key: *key };
                    return (world, Acknowledged::Yes);
                }
                Held::Active { key } if delivery(*key).id == receipt.delivery_id => {
                    return (world, Acknowledged::Yes);
                }
                _ => {}
            }
        }
        (world, Acknowledged::Void)
    }

    fn exchanges(&self) -> (Self, Result<Exchanged, ReleaseSpent>) {
        let mut world = self.clone();
        if world.exchanged {
            return (world, Err(ReleaseSpent(true)));
        }
        world.exchanged = true;
        let exchanged = Exchanged {
            key: Secret::from("released key".to_owned()),
            reference: Some("released".to_owned()),
            expires_at: None,
            user: Some("user".to_owned()),
        };
        (world, Ok(exchanged))
    }

    fn lost(&self) -> Option<Self> {
        let mut world = self.clone();
        world.left.losses = world.left.losses.checked_sub(1)?;
        Some(world)
    }

    fn nexts(&self, goals: &[Goal]) -> Vec<Self> {
        let mut nexts = Vec::new();
        nexts.extend(self.outside_moves());
        let Some((machine, effect)) = &self.running else {
            nexts.extend(goals.iter().map(|goal| self.begin(*goal)));
            return nexts;
        };
        nexts.extend(self.crashes());
        match effect {
            Effect::End(_) => {
                let mut world = self.clone();
                world.running = None;
                nexts.push(world);
            }
            Effect::Write(write) => {
                nexts.push(self.clone().stores(write));
                if let Some(faults) = self.left.faults.checked_sub(1) {
                    let mut world = self.clone();
                    world.left.faults = faults;
                    nexts.push(world.clone().goes_on(Event::Written(false)));
                    if !matches!(write, Write::Settings(_)) {
                        world.kept.apply(write.clone());
                        nexts.push(world.goes_on(Event::Written(false)));
                    }
                }
                if let Some(mut world) = self.crashes() {
                    world.kept.apply(write.clone());
                    nexts.push(world);
                }
            }
            Effect::Outside(outside) => {
                let mut cancelled = machine.clone();
                assert_eq!(
                    cancelled.on_event(Event::Cancel),
                    Effect::End(Err(Trouble::Cancelled))
                );
                nexts.extend(self.reaches(machine, outside));
            }
        }
        nexts
    }

    fn learns(&self, operation: &str, event: Event) -> Self {
        let held = self.broker.get(operation);
        let has_key = matches!(
            held,
            Some(Held::Creating | Held::Offered { .. } | Held::Active { .. })
        );
        let may_have_key = has_key || event == Event::Issued(Issued::Lost);
        let next = self.clone().goes_on(event);
        let effect = next.running.as_ref().map(|(_, effect)| effect);
        let drops = matches!(
            effect,
            Some(Effect::Write(Write::Settings(Edit::Drop { .. })))
        );
        assert!(!(may_have_key && drops), "a key is given up: {next:?}");
        next
    }

    fn stores(mut self, write: &Write) -> Self {
        self.kept.apply(write.clone());
        self.goes_on(Event::Written(true))
    }

    fn outside_moves(&self) -> Vec<Self> {
        let mut nexts = Vec::new();
        for (operation, held) in &self.broker {
            let becomes = |after: Held| {
                let mut world = self.clone();
                world.broker.insert(operation.clone(), after);
                world
            };
            match held {
                Held::Creating => {
                    if !self.has_another_key(operation) {
                        let mut world = self.clone();
                        world.offer(operation);
                        nexts.push(world);
                    }
                    nexts.push(becomes(Held::RetryReady));
                    nexts.push(becomes(Held::Failed));
                }
                Held::Offered {
                    key,
                    expired: false,
                } if self.left.losses > 0 => {
                    let mut world = becomes(Held::Offered {
                        key: *key,
                        expired: true,
                    });
                    world.left.losses -= 1;
                    nexts.push(world);
                }
                _ => {}
            }
        }
        for index in 0..self.late.len() {
            let mut world = self.clone();
            let operation = world.late.remove(index);
            world.tell(&"a late request ends");
            nexts.push(world.clone());
            nexts.extend(world.issues(&operation).into_iter().map(|(world, _)| world));
        }
        nexts
    }

    fn reaches(&self, machine: &Machine, outside: &Outside) -> Vec<Self> {
        let mut nexts = Vec::new();
        let on = |world: Self, event: Event| world.goes_on(event);
        match outside {
            Outside::Authorize => {
                nexts.push(on(self.clone(), Event::Authorized(None)));
                let saved = &self.kept.saved;
                assert_eq!(saved.pending_managed_operation_id, None, "{self:?}");
                if let Some(operations) = self.left.operations.checked_sub(1) {
                    let mut world = self.clone();
                    world.left.operations = operations;
                    let ticket = ticket(&new_id(operations + 1, machine.goal.source()));
                    nexts.push(on(world, Event::Authorized(Some(ticket))));
                }
            }
            Outside::Issue(ticket) => {
                let operation = &ticket.operation_id;
                let busy = self.late.contains(operation);
                for (world, issued) in self.issues(operation) {
                    nexts.push(world.learns(operation, Event::Issued(issued)));
                    nexts.extend(world.crashes());
                    let lost = world.lost();
                    nexts.extend(
                        lost.map(|world| world.learns(operation, Event::Issued(Issued::Lost))),
                    );
                }
                if !busy {
                    nexts.push(on(self.clone(), Event::Issued(Issued::Failed)));
                }
                nexts.push(on(self.clone(), Event::Issued(Issued::Unsent)));
                let refused = Issued::Refused { busy };
                nexts.push(on(self.clone(), Event::Issued(refused)));
                if let Some(mut world) = self.lost() {
                    world.late.push(operation.clone());
                    nexts.extend(world.crashes());
                    nexts.push(world.learns(operation, Event::Issued(Issued::Lost)));
                }
            }
            Outside::Status(ticket) => {
                let mut asked = self.clone();
                let Some(left) = asked.left.questions.checked_sub(1) else {
                    return nexts;
                };
                asked.left.questions = left;
                let operation = &ticket.operation_id;
                let standing = self.standing(operation);
                nexts.push(asked.learns(operation, Event::Status(standing)));
                let lost = asked.lost();
                nexts.extend(
                    lost.map(|world| world.learns(operation, Event::Status(Standing::Unanswered))),
                );
            }
            Outside::Resume(ticket) => {
                let operation = &ticket.operation_id;
                for (world, standing) in self.resumes(operation) {
                    nexts.push(world.learns(operation, Event::Resumed(standing)));
                    nexts.extend(world.crashes());
                    let unanswered = Event::Resumed(Some(Standing::Unanswered));
                    nexts.extend(
                        world
                            .lost()
                            .map(|world| world.learns(operation, unanswered)),
                    );
                }
            }
            Outside::Acknowledge(receipt) => {
                let (world, answer) = self.acknowledges(receipt);
                nexts.push(on(world.clone(), Event::Acknowledged(answer)));
                nexts.extend(world.crashes());
                for world in [Some(self.clone()), Some(world)].into_iter().flatten() {
                    let later = Event::Acknowledged(Acknowledged::Later);
                    nexts.extend(world.lost().map(|world| on(world, later)));
                }
            }
            Outside::Exchange => {
                let (world, answer) = self.exchanges();
                nexts.push(on(world.clone(), Event::Exchanged(answer)));
                nexts.extend(world.crashes());
                let unanswered = Event::Exchanged(Err(ReleaseSpent(false)));
                nexts.push(on(self.clone(), unanswered.clone()));
                nexts.extend(world.lost().map(|world| on(world, unanswered)));
            }
            Outside::Pause { ms } => {
                assert!((1000..=5000).contains(ms));
                nexts.push(on(self.clone(), Event::Paused));
            }
        }
        nexts
    }

    fn source(&self) -> Option<Source> {
        self.running
            .as_ref()
            .map(|(machine, _)| machine.goal.source())
    }

    fn signs_in(&self, source: Source, confirms: bool) -> (Self, Result<(), Trouble>) {
        let mut world = self.begin(Goal::SignIn(source));
        for _ in 0..60 {
            let (_, effect) = world.running.as_ref().expect("a run");
            let effect = effect.clone();
            world = match effect {
                Effect::End(result) => {
                    world.running = None;
                    return (world, result);
                }
                Effect::Outside(Outside::Authorize) if !confirms => {
                    world.goes_on(Event::Authorized(None))
                }
                effect => world.goes_smoothly(&effect),
            };
        }
        panic!("no end after {self:?}, but {world:?}");
    }

    fn ends_well(&self, source: Source) -> Self {
        let mut world = self.clone();
        for _ in 0..4 {
            if world.is_ready(source) {
                return world;
            }
            let (next, result) = world.signs_in(source, true);
            assert_ne!(result, Err(Trouble::Recovering), "{next:?}");
            world = next;
        }
        panic!("no key at the end of {self:?}, but {world:?}");
    }

    fn lets_everyone_in(&self) {
        for source in Source::ALL {
            let (mut world, mut result) = self.signs_in(source, true);
            if result == Err(Trouble::OtherPending) {
                world = world.signs_in(source.other(), false).0;
                (world, result) = world.signs_in(source, true);
            }
            assert_ne!(
                result,
                Err(Trouble::OtherPending),
                "{source:?} is shut out by an operation nobody can end: {world:?}"
            );
            if result == Err(Trouble::Claimed) {
                world.ends_well(source.other());
            } else {
                world.ends_well(source);
            }
        }
    }

    fn goes_smoothly(mut self, effect: &Effect) -> Self {
        let creating = self
            .broker
            .iter()
            .find(|(_, held)| **held == Held::Creating);
        if let Some(operation) = creating.map(|(operation, _)| operation.clone()) {
            self.offer(&operation);
        }
        self.late.clear();
        let pending = self.kept.saved.pending_managed_operation_id.clone();
        self.broker.retain(|operation, held| {
            pending.as_ref() == Some(operation) || !matches!(held, Held::Offered { .. })
        });
        let outside = match effect {
            Effect::End(_) => return self,
            Effect::Write(write) => {
                self.kept.apply(write.clone());
                return self.goes_on(Event::Written(true));
            }
            Effect::Outside(outside) => outside,
        };
        match outside {
            Outside::Authorize => {
                self.keys += 1;
                let source = self.source().expect("a run");
                let fresh = ticket(&new_id(100 + self.keys, source));
                self.goes_on(Event::Authorized(Some(fresh)))
            }
            Outside::Issue(ticket) => {
                let (world, issued) = self.issues(&ticket.operation_id).swap_remove(0);
                world.goes_on(Event::Issued(issued))
            }
            Outside::Status(ticket) => {
                let standing = self.standing(&ticket.operation_id);
                self.goes_on(Event::Status(standing))
            }
            Outside::Resume(ticket) => {
                for held in self.broker.values_mut() {
                    if let Held::Offered { expired, .. } = held {
                        *expired = true;
                    }
                }
                let (world, standing) = self.resumes(&ticket.operation_id).swap_remove(0);
                world.goes_on(Event::Resumed(standing))
            }
            Outside::Acknowledge(receipt) => {
                let (world, answer) = self.acknowledges(receipt);
                world.goes_on(Event::Acknowledged(answer))
            }
            Outside::Exchange => {
                let (world, answer) = self.exchanges();
                world.goes_on(Event::Exchanged(answer))
            }
            Outside::Pause { .. } => self.goes_on(Event::Paused),
        }
    }

    fn respects_what_it_cannot_read(&self, goal: Goal) {
        for hides_key in [true, false] {
            let mut world = self.clone();
            let slot = world.kept.slot_mut(goal.source());
            if hides_key {
                slot.key = Reading::Unreadable;
            } else {
                slot.binding = Reading::Unreadable;
            }
            world = world.begin(goal);
            while let Some((_, effect)) = &world.running {
                let effect = effect.clone();
                match effect {
                    Effect::End(result) => {
                        assert_ne!(result, Ok(()), "{world:?}");
                        break;
                    }
                    Effect::Write(Write::Key(source, _)) if source == goal.source() => {
                        panic!("a key nobody could read is replaced: {world:?}")
                    }
                    Effect::Write(Write::Binding(source, _)) if source == goal.source() => {
                        panic!("a binding nobody could read is replaced: {world:?}")
                    }
                    _ => world = world.goes_smoothly(&effect),
                }
            }
        }
    }

    fn is_ready(&self, source: Source) -> bool {
        self.kept.usable(source) == Reading::Found(())
            && self.kept.saved.pending_managed_operation_id.is_none()
            && self.kept.saved.pending_delivery_ack_source.is_none()
    }
}

fn explore(kept: Kept, left: Budget, goals: &[Goal]) -> usize {
    let first = World::new(kept, left);
    let mut seen = HashSet::from([first.fingerprint()]);
    let mut waiting = VecDeque::from([first]);
    while let Some(world) = waiting.pop_front() {
        assert!(seen.len() < LIMIT, "too many worlds");
        if world.running.is_none() {
            world.lets_everyone_in();
            for goal in goals {
                world.respects_what_it_cannot_read(*goal);
            }
        }
        for next in world.nexts(goals) {
            if seen.insert(next.fingerprint()) {
                waiting.push_back(next);
            }
        }
    }
    seen.len()
}

const LEFT: Budget = Budget {
    operations: 2,
    crashes: 2,
    losses: 2,
    faults: 0,
    questions: 3,
};

#[test]
fn a_discord_sign_in_ends_with_one_key() {
    let goals = [
        Goal::SignIn(Source::Discord),
        Goal::Prepare(Source::Discord),
    ];
    let worlds = explore(nothing(), LEFT, &goals);
    println!("{worlds} worlds");
}

#[test]
fn a_qq_sign_in_ends_with_one_key() {
    let goals = [Goal::SignIn(Source::Qq), Goal::Prepare(Source::Qq)];
    let worlds = explore(nothing(), LEFT, &goals);
    println!("{worlds} worlds");
}

#[test]
fn a_failed_write_loses_no_key() {
    for source in Source::ALL {
        let left = Budget {
            crashes: 1,
            losses: 1,
            faults: 1,
            ..LEFT
        };
        let goals = [Goal::SignIn(source), Goal::Prepare(source)];
        let worlds = explore(nothing(), left, &goals);
        println!("{worlds} worlds");
    }
}

#[test]
fn two_accounts_never_meet_and_none_shuts_the_other_out() {
    let goals = Source::ALL.map(|source| [Goal::SignIn(source), Goal::Prepare(source)]);
    let left = Budget {
        crashes: 1,
        losses: 1,
        questions: 2,
        ..LEFT
    };
    let worlds = explore(nothing(), left, goals.as_flattened());
    println!("{worlds} worlds");
}

fn with_a_release_token() -> Kept {
    let mut kept = nothing();
    kept.saved.installation_id = INSTALLATION.to_owned();
    kept.saved.release_token = Some("release".to_owned());
    kept.saved.verified_hardware_hash = Some("hash".to_owned());
    kept.saved.verified_hardware_hash_salt_version = Some(1);
    kept
}

#[test]
fn a_release_token_of_an_old_version_is_exchanged_once() {
    let left = Budget {
        crashes: 1,
        losses: 1,
        faults: 1,
        ..LEFT
    };
    let goals = [
        Goal::Prepare(Source::Discord),
        Goal::SignIn(Source::Discord),
    ];
    let worlds = explore(with_a_release_token(), left, &goals);
    println!("{worlds} worlds");
}

#[test]
fn an_exchanged_key_is_kept_or_reported_lost() {
    const PREPARE: Goal = Goal::Prepare(Source::Discord);
    let mut kept = with_a_release_token();
    let old = ticket(&new_id(1, Source::Discord));
    kept.resume_token = Reading::Found(old.token.clone());
    Edit::Begin(Source::Discord, old).apply(&mut kept.saved);
    let mut world = World::new(kept, LEFT).begin(PREPARE);
    while !world.exchanged {
        let (_, effect) = world.running.clone().expect("a run");
        assert!(!matches!(effect, Effect::End(_)), "{world:?}");
        world = world.goes_smoothly(&effect);
    }
    loop {
        let (mut machine, effect) = world.running.clone().expect("a run");
        let Effect::Write(write) = effect else {
            assert_eq!(effect, Effect::End(Ok(())));
            assert_eq!(world.kept.saved.release_token, None);
            return;
        };
        let has_key = world.kept.slot(Source::Discord).key != Reading::Missing;
        let failed = machine.on_event(Event::Written(false));
        if !matches!(write, Write::User { .. }) {
            assert_eq!(failed, end(Trouble::ExchangeUnstored), "{write:?}");
        }
        let mut later = World::new(world.kept.clone(), LEFT);
        later.exchanged = true;
        later = later.begin(PREPARE);
        while let Some((_, effect @ (Effect::Write(_) | Effect::Outside(_)))) =
            later.running.clone()
        {
            later = later.goes_smoothly(&effect);
        }
        let expected = if has_key {
            Ok(())
        } else {
            Err(Trouble::Exchange)
        };
        let (_, effect) = later.running.as_ref().expect("a run");
        assert_eq!(*effect, Effect::End(expected), "{later:?}");
        world = world.stores(&write);
    }
}

#[test]
fn an_exchange_never_leaves_the_place_of_the_key_empty() {
    let mut kept = with_a_release_token();
    let slot = kept.slot_mut(Source::Discord);
    slot.key = Reading::Found("older key".to_owned().into());
    slot.binding = Reading::Found(None);
    let mut world = World::new(kept, LEFT).begin(Goal::Prepare(Source::Discord));
    while let Some((_, effect)) = world.running.clone() {
        assert_ne!(
            world.kept.slot(Source::Discord).key,
            Reading::Missing,
            "{world:?}"
        );
        if effect == Effect::End(Ok(())) {
            return;
        }
        world = world.goes_smoothly(&effect);
    }
}

fn waits(goal: Goal, answer: impl Fn(u8) -> Standing) -> (Vec<u64>, Trouble) {
    let operation = id(1);
    let mut kept = nothing();
    let source = goal.source();
    Edit::Begin(source, ticket(&operation)).apply(&mut kept.saved);
    kept.resume_token = Reading::Found(token(&operation));
    let (mut machine, mut effect) = Machine::begin(goal, kept);
    let mut waited = Vec::new();
    let mut asked = 0;
    loop {
        let event = match effect {
            Effect::Outside(Outside::Status(_)) => {
                asked += 1;
                Event::Status(answer(asked))
            }
            Effect::Outside(Outside::Pause { ms }) => {
                waited.push(ms);
                Event::Paused
            }
            Effect::End(Err(trouble)) => return (waited, trouble),
            effect => panic!("{effect:?}"),
        };
        effect = machine.on_event(event);
    }
}

#[test]
fn the_questions_end() {
    for source in Source::ALL {
        let goal = Goal::SignIn(source);
        let (waited, trouble) = waits(goal, |_| Standing::Waiting);
        assert_eq!(waited.len(), 59);
        assert_eq!(waited[..6], [1000, 2000, 4000, 5000, 5000, 5000]);
        assert_eq!(trouble, Trouble::Recovering);

        let (waited, trouble) = waits(goal, |_| Standing::Unanswered);
        assert_eq!((waited.len(), trouble), (4, Trouble::Recovering));

        let (waited, _) = waits(goal, |asked| match asked % 5 {
            0 => Standing::Waiting,
            _ => Standing::Unanswered,
        });
        assert_eq!(waited.len(), 59);

        let (waited, trouble) = waits(Goal::Prepare(source), |_| Standing::Waiting);
        assert_eq!((waited.len(), trouble), (0, Trouble::Recovering));
    }
}
