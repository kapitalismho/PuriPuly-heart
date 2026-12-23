use std::collections::{BTreeMap, HashMap, VecDeque};

use super::*;
use puripuly_base::Time;

const STEP: u64 = 1_000;

#[derive(Clone, PartialEq, Eq, Hash)]
struct World {
    attendance: Attendance,
    attended: bool,
    connected: BTreeMap<ClientId, (Via, bool)>,
    joined: u64,
    input_open: bool,
    alone_for: Option<u64>,
    parted: Option<Parting>,
    listening: bool,
    stopped: Option<StopReason>,
}

#[derive(Clone, Copy, Debug)]
enum Act {
    Join(Via, bool),
    Leave(u64, Parting),
    CloseInput,
    Ask,
    Wait,
}

fn earlier(attendance: &Attendance, milliseconds: u64) -> Attendance {
    let sooner = |at: Time| Time(at.0.saturating_sub(milliseconds));
    let watch = match attendance.watch {
        Watch::FirstClient(at) => Watch::FirstClient(sooner(at)),
        Watch::Grace(at) => Watch::Grace(sooner(at)),
        Watch::Unattended(at) => Watch::Unattended(sooner(at)),
        settled => settled,
    };
    Attendance {
        watch,
        ..attendance.clone()
    }
}

impl World {
    fn new(attended: bool) -> Self {
        Self {
            attendance: Attendance::new(attended, Time::ZERO),
            attended,
            connected: BTreeMap::new(),
            joined: 0,
            input_open: attended,
            alone_for: Some(0),
            parted: None,
            listening: true,
            stopped: None,
        }
    }

    fn windows(&self) -> bool {
        self.connected.values().any(|(_, attends)| *attends)
    }

    fn act(&self, act: Act) -> Option<Self> {
        let mut world = self.clone();
        let mut leaves_now = false;
        let event = match act {
            Act::Join(via, attends) => {
                let taken = self
                    .connected
                    .values()
                    .any(|(known, _)| *known == Via::Input);
                if self.joined == 3 || (via == Via::Input && (taken || !self.input_open)) {
                    return None;
                }
                let client = ClientId(world.joined);
                world.joined += 1;
                world.connected.insert(client, (via, attends));
                if attends {
                    world.alone_for = None;
                    world.listening = true;
                }
                Event::Joined {
                    client,
                    via,
                    attends,
                }
            }
            Act::Leave(number, parting) => {
                let client = ClientId(number);
                let (via, attends) = world.connected.remove(&client)?;
                if attends && !world.windows() {
                    world.alone_for = Some(0);
                    world.parted = Some(parting);
                    leaves_now = parting == Parting::Farewell || via == Via::Input;
                }
                Event::Left { client, parting }
            }
            Act::CloseInput => {
                if !self.input_open {
                    return None;
                }
                world.input_open = false;
                for (via, attends) in world.connected.values_mut() {
                    *attends &= *via != Via::Input;
                }
                leaves_now = !world.windows();
                Event::InputClosed
            }
            Act::Ask => Event::AskedToEnd,
            Act::Wait => {
                if self.alone_for.is_some_and(|alone| alone > 90) {
                    return None;
                }
                world.alone_for = world.alone_for.map(|alone| alone + 1);
                world.attendance = earlier(&world.attendance, STEP);
                Event::Tick
            }
        };
        let running = self.stopped.is_none();
        match world.attendance.on_event(Time(0), event) {
            Some(Effect::StopListening) => {
                assert!(
                    running && !world.windows(),
                    "listening stopped under a window: {act:?}"
                );
                world.listening = false;
            }
            Some(Effect::StopCore(reason)) => {
                assert!(running, "stopped twice: {act:?}");
                let asked = matches!(act, Act::Ask);
                assert_eq!(asked, reason == StopReason::AskedToEnd);
                assert!(
                    asked || (self.attended && (!world.windows() || leaves_now)),
                    "stopped without cause: {act:?}"
                );
                world.stopped = Some(reason);
            }
            None => {}
        }
        world.rules(act, leaves_now);
        Some(world)
    }

    fn rules(&self, act: Act, leaves_now: bool) {
        if self.stopped.is_some() {
            return;
        }
        let Some(alone) = self.alone_for.map(|alone| alone * STEP) else {
            return;
        };
        if leaves_now {
            let settled = if self.attended {
                self.stopped.is_some()
            } else {
                !self.listening
            };
            assert!(settled, "a window left at once without effect: {act:?}");
        }
        match (self.attended, self.parted) {
            (true, None) => assert!(alone < FIRST_CLIENT_MS, "waits forever for a first client"),
            (true, Some(_)) => {
                assert!(
                    alone < GRACE_MS + UNATTENDED_MS,
                    "runs forever without a window"
                );
                assert!(
                    alone < GRACE_MS || !self.listening,
                    "listens without a window"
                );
            }
            (false, Some(_)) => {
                assert!(
                    alone < GRACE_MS || !self.listening,
                    "listens without a window"
                );
            }
            (false, None) => {}
        }
    }
}

fn explore(attended: bool) -> (usize, usize) {
    let vias = if attended {
        vec![Via::Input, Via::Pipe]
    } else {
        vec![Via::Pipe]
    };
    let mut acts = vec![Act::CloseInput, Act::Ask, Act::Wait];
    for via in vias {
        acts.extend([Act::Join(via, true), Act::Join(via, false)]);
    }
    for number in 0..3 {
        acts.extend([
            Act::Leave(number, Parting::Farewell),
            Act::Leave(number, Parting::Lost),
        ]);
    }
    let start = World::new(attended);
    let mut seen: HashMap<World, ()> = HashMap::from([(start.clone(), ())]);
    let mut queue = VecDeque::from([start]);
    while let Some(world) = queue.pop_front() {
        assert!(seen.len() < 500_000, "the states no longer end");
        for act in &acts {
            if let Some(next) = world.act(*act)
                && seen.insert(next.clone(), ()).is_none()
            {
                queue.push_back(next);
            }
        }
    }
    let silent = seen.keys().filter(|world| !world.listening).count();
    (seen.len(), silent)
}

#[test]
fn every_order_of_coming_and_leaving() {
    for attended in [true, false] {
        let (states, silent) = explore(attended);
        println!("attended {attended}: {states} states, {silent} with listening turned off");
        assert!(states > 1_000 && silent > 0);
    }
}
