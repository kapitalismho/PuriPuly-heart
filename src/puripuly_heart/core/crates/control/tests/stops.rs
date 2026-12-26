use std::collections::hash_map::DefaultHasher;
use std::collections::{HashSet, VecDeque};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use puripuly_base::{Channel, Time};
use puripuly_control::schedule::{
    Author, Base, Effect, End, Event, Lane, OpId, Resource, Save, Schedule, Submission, Work,
};
use puripuly_listening::callers::Callers;
use puripuly_listening::machine::{self, Effect as Order, Machine, Standing};
use puripuly_listening::{Hearer, Phase, Plan, Source, ear};
use puripuly_settings::{Settings, SttProvider};

const CHANNELS: [Channel; 2] = [Channel::Own, Channel::Peer];
const LIMIT: usize = 400_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Switch(Channel, bool),
    TalkWith(Hears),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hears {
    Cloud,
    Local,
}

#[derive(Clone, Copy, Debug)]
enum Act {
    Send(usize),
    Step(usize),
    Stopped(usize),
    Obtained(Channel),
    Opened(Channel),
    Ready(Channel),
    EarGone(Channel),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Save,
    Activate,
    Act,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Status {
    Unsent,
    Waiting,
    Asked { step: Step, stopping: bool },
    Awaits { on: Vec<Channel>, stopping: bool },
    Done,
}

#[derive(Clone, Debug)]
struct Side {
    machine: Machine,
    callers: Callers<usize>,
    wish: bool,
    asked: bool,
    opening: bool,
    ear_stops: bool,
    line: Option<(u64, bool)>,
}

#[derive(Clone, Debug)]
struct World {
    schedule: Schedule,
    status: Vec<Status>,
    waits_for: Vec<Vec<Channel>>,
    sides: [Side; 2],
    talk_as: Hears,
    changed_by: Option<usize>,
}

fn side(channel: Channel) -> usize {
    usize::from(channel == Channel::Peer)
}

fn plan(channel: Channel, hears: Hears) -> Arc<Plan> {
    let mut settings = Settings::default();
    let provider = match hears {
        Hears::Cloud => SttProvider::Soniox,
        Hears::Local => SttProvider::LocalQwenGpu,
    };
    settings.intent.stt.provider = provider.clone();
    settings.intent.peer_stt.provider = provider;
    let hearer = Hearer::new(&settings, channel);
    Arc::new(Plan {
        keys: Ok(Vec::new()),
        ear: ear(&settings, channel, &hearer),
        source: Source::new(&settings, channel),
        hearer,
    })
}

impl World {
    fn new(commands: &[Command]) -> Self {
        let sides = CHANNELS.map(|channel| {
            let mut machine = Machine::new(channel);
            let first = plan(channel, Hears::Cloud);
            machine.on_event(Time::ZERO, machine::Event::Planned(first));
            Side {
                machine,
                callers: Callers::default(),
                wish: false,
                asked: false,
                opening: false,
                ear_stops: false,
                line: None,
            }
        });
        Self {
            schedule: Schedule::default(),
            status: vec![Status::Unsent; commands.len()],
            waits_for: vec![Vec::new(); commands.len()],
            sides,
            talk_as: Hears::Cloud,
            changed_by: None,
        }
    }

    fn after(&self, commands: &[Command], act: Act) -> Option<Self> {
        let mut world = self.clone();
        match act {
            Act::Send(index) => {
                let twin = |other: usize| commands[other] == commands[index];
                let twin_first = (0..index).any(|other| twin(other) && self.unsent(other));
                if !self.unsent(index) || twin_first {
                    return None;
                }
                world.status[index] = Status::Waiting;
                if let Command::Switch(channel, on) = commands[index] {
                    world.sides[side(channel)].wish = on;
                }
                world.feed(commands, Event::Submitted(submission(commands, index)));
            }
            Act::Step(index) => {
                let Status::Asked { step, stopping } = self.status[index] else {
                    return None;
                };
                world.step(commands, index, step, stopping);
            }
            Act::Stopped(index) => {
                let Status::Awaits { stopping: true, .. } = self.status[index] else {
                    return None;
                };
                world.end(commands, index, End::Stopped);
            }
            Act::Obtained(channel) => {
                std::mem::take(&mut world.sides[side(channel)].asked).then_some(())?;
                world.tell(commands, channel, machine::Event::Obtained(Ok(())));
            }
            Act::Opened(channel) => {
                std::mem::take(&mut world.sides[side(channel)].opening).then_some(())?;
                world.tell(commands, channel, machine::Event::Opened(Ok(())));
            }
            Act::Ready(channel) => {
                let (number, ready) = world.sides[side(channel)].line.as_mut()?;
                if std::mem::replace(ready, true) {
                    return None;
                }
                let event = machine::Event::Service {
                    number: *number,
                    standing: Standing::Ready,
                    failure: None,
                };
                world.tell(commands, channel, event);
            }
            Act::EarGone(channel) => {
                std::mem::take(&mut world.sides[side(channel)].ear_stops).then_some(())?;
                world.tell(commands, channel, machine::Event::EarEnded(None));
            }
        }
        Some(world)
    }

    fn unsent(&self, index: usize) -> bool {
        self.status[index] == Status::Unsent
    }

    fn step(&mut self, commands: &[Command], index: usize, step: Step, stopping: bool) {
        let op = OpId(index as u64);
        match (step, commands[index]) {
            (Step::Save, _) => {
                let save = Save::Done { visible: true };
                self.feed(commands, Event::Saved { op, save });
            }
            _ if stopping => self.end(commands, index, End::Stopped),
            (Step::Activate, command) => {
                if let Command::TalkWith(hears) = command {
                    self.waits_for[index] = CHANNELS.to_vec();
                    if std::mem::replace(&mut self.talk_as, hears) != hears {
                        self.changed_by = Some(index);
                    }
                    let plan = machine::Event::Planned(plan(Channel::Own, hears));
                    self.call(commands, index, Channel::Own, plan);
                    let same = machine::Event::Planned(self::plan(Channel::Peer, Hears::Cloud));
                    self.call(commands, index, Channel::Peer, same);
                }
                self.end(commands, index, End::Completed);
            }
            (Step::Act, Command::Switch(channel, on)) => {
                self.waits_for[index] = vec![channel];
                self.status[index] = Status::Awaits {
                    on: vec![channel],
                    stopping: false,
                };
                self.call(commands, index, channel, machine::Event::Switch(on));
            }
            (Step::Act, Command::TalkWith(_)) => {
                self.status[index] = Status::Awaits {
                    on: self.waits_for[index].clone(),
                    stopping: false,
                };
                self.finish(commands, index);
            }
        }
    }

    fn end(&mut self, commands: &[Command], index: usize, end: End) {
        let op = OpId(index as u64);
        self.feed(commands, Event::Ended { op, end });
    }

    fn call(
        &mut self,
        commands: &[Command],
        index: usize,
        channel: Channel,
        event: machine::Event,
    ) {
        let side = &mut self.sides[side(channel)];
        let overtaken = side.callers.overtaken(&side.machine, &event);
        side.callers.join(&side.machine, &event, index);
        self.tell(commands, channel, event);
        self.answered(commands, channel, overtaken);
    }

    fn tell(&mut self, commands: &[Command], channel: Channel, event: machine::Event) {
        let side = &mut self.sides[side(channel)];
        for order in side.machine.on_event(Time::ZERO, event) {
            match order {
                Order::Obtain(_) => side.asked = true,
                Order::LeaveModels => side.asked = false,
                Order::Serve { number, plan } => side.line = Some((number, !plan.hearer.loads())),
                Order::Release(_) => side.line = None,
                Order::Open(_) => side.opening = true,
                Order::LeaveSound => side.opening = false,
                Order::StopEar => side.ear_stops = true,
                _ => {}
            }
        }
        let answered = side.callers.answered(&side.machine);
        self.answered(commands, channel, answered);
    }

    fn answered(&mut self, commands: &[Command], channel: Channel, callers: Vec<usize>) {
        for index in callers {
            self.waits_for[index].retain(|waited| *waited != channel);
            if let Status::Awaits { on, .. } = &mut self.status[index] {
                on.retain(|waited| *waited != channel);
                self.finish(commands, index);
            }
        }
    }

    fn finish(&mut self, commands: &[Command], index: usize) {
        if let Status::Awaits { on, stopping } = &self.status[index]
            && on.is_empty()
        {
            let end = match commands[index] {
                _ if *stopping => End::Stopped,
                Command::Switch(_, true) => End::Failed,
                _ => End::Completed,
            };
            self.end(commands, index, end);
        }
    }

    fn feed(&mut self, commands: &[Command], event: Event) {
        for effect in self.schedule.on_event(event) {
            let (OpId(op), step) = match effect {
                Effect::Save(op) => (op, Step::Save),
                Effect::Activate(op) => (op, Step::Activate),
                Effect::Run(op) | Effect::Verify(op) => (op, Step::Act),
                Effect::Stop(OpId(op)) => {
                    match &mut self.status[op as usize] {
                        Status::Asked { stopping, .. } | Status::Awaits { stopping, .. } => {
                            *stopping = true;
                        }
                        other => panic!("{:?} stopped from {other:?}", commands[op as usize]),
                    }
                    continue;
                }
                Effect::Settle { op: OpId(op), .. } => {
                    self.status[op as usize] = Status::Done;
                    continue;
                }
                Effect::StoreKey(_)
                | Effect::CheckKey(_)
                | Effect::RestoreKey(_)
                | Effect::Keep(_) => {
                    unreachable!("no key and no part changes anything")
                }
            };
            self.status[op as usize] = Status::Asked {
                step,
                stopping: false,
            };
        }
    }

    fn check(&self, commands: &[Command]) -> Result<(), String> {
        let works = |status: &Status| {
            matches!(
                status,
                Status::Asked { .. } | Status::Awaits { stopping: true, .. }
            )
        };
        if self.status.iter().any(works) || self.sides.iter().any(|side| side.ear_stops) {
            return Ok(());
        }
        for (index, (command, status)) in commands.iter().zip(&self.status).enumerate() {
            match status {
                Status::Awaits { on, .. }
                    if matches!(command, Command::TalkWith(_))
                        && (self.changed_by != Some(index) || on.contains(&Channel::Peer)) =>
                {
                    return Err(format!("{command:?} waits for a start that is not its own"));
                }
                Status::Waiting => return Err(format!("{command:?} waits behind another")),
                Status::Awaits { on, .. } => {
                    for channel in on {
                        let side = &self.sides[side(*channel)];
                        let state = side.machine.state();
                        let starts = matches!(state.phase, Phase::Starting(_));
                        if !side.wish || !state.wanted || !(starts || side.machine.changing()) {
                            return Err(format!("{command:?} waits for {channel:?}: {state:?}"));
                        }
                    }
                }
                _ => {}
            }
        }
        for side in &self.sides {
            let wanted = side.machine.state().wanted;
            if wanted != side.wish || (!wanted && (side.opening || side.line.is_some())) {
                return Err(format!(
                    "the last wish was {} but it is {wanted}",
                    side.wish
                ));
            }
        }
        Ok(())
    }
}

fn submission(commands: &[Command], index: usize) -> Submission {
    let change = Work::Change {
        key: None,
        settings: true,
    };
    let (lane, work) = match commands[index] {
        Command::TalkWith(_) => (Lane::Ordered, change),
        Command::Switch(channel, on) => {
            let resource = match channel {
                Channel::Own => Resource::Talk,
                Channel::Peer => Resource::Listen,
            };
            let work = if on { change } else { Work::Run };
            (Lane::Switch { resource, on }, work)
        }
    };
    Submission {
        op: OpId(index as u64),
        lane,
        base: Base::Any,
        author: Author::Core,
        work,
    }
}

struct Print(DefaultHasher);

impl Write for Print {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        text.hash(&mut self.0);
        Ok(())
    }
}

fn key(world: &World) -> u64 {
    let mut print = Print(DefaultHasher::new());
    write!(print, "{world:?}").unwrap();
    print.0.finish()
}

fn every_order(commands: &[Command]) {
    let mut acts: Vec<Act> = (0..commands.len())
        .flat_map(|index| [Act::Send(index), Act::Step(index), Act::Stopped(index)])
        .collect();
    acts.extend(CHANNELS.into_iter().flat_map(|channel| {
        [
            Act::Obtained(channel),
            Act::Opened(channel),
            Act::Ready(channel),
            Act::EarGone(channel),
        ]
    }));
    let first = World::new(commands);
    let mut known = HashSet::from([key(&first)]);
    let mut queue = VecDeque::from([(first, Vec::new())]);
    while let Some((world, path)) = queue.pop_front() {
        for act in &acts {
            let Some(next) = world.after(commands, *act) else {
                continue;
            };
            let path: Vec<Act> = path.iter().copied().chain([*act]).collect();
            if let Err(rule) = next.check(commands) {
                panic!("{rule}: {path:?}");
            }
            if known.insert(key(&next)) {
                assert!(known.len() < LIMIT, "not every order was tried");
                queue.push_back((next, path));
            }
        }
    }
    println!("{} states", known.len());
}

const TALK: Command = Command::Switch(Channel::Own, true);
const HUSH: Command = Command::Switch(Channel::Own, false);
const LISTEN: Command = Command::Switch(Channel::Peer, true);
const IGNORE: Command = Command::Switch(Channel::Peer, false);

#[test]
fn a_stop_wins_over_a_change_of_settings_that_is_under_way() {
    every_order(&[TALK, Command::TalkWith(Hears::Local), HUSH]);
}

#[test]
fn a_stop_wins_while_the_other_channel_starts() {
    every_order(&[TALK, LISTEN, HUSH, IGNORE]);
}

#[test]
fn a_change_waits_no_longer_for_a_channel_that_was_stopped_restarted_or_replaced() {
    every_order(&[
        TALK,
        Command::TalkWith(Hears::Local),
        HUSH,
        TALK,
        Command::TalkWith(Hears::Cloud),
    ]);
}
