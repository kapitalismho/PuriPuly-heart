use std::collections::hash_map::DefaultHasher;
use std::collections::{HashSet, VecDeque};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use common::{Hears, failure, plan};
use puripuly_base::{Channel, Time};
use puripuly_listening::machine::{Effect, Event, Machine, Standing};
use puripuly_listening::{Phase, Plan, Source};
use puripuly_models::Package;
use puripuly_recognition::Stop;
use puripuly_speech::Settings;

mod common;

const LIMIT: usize = 600_000;

#[derive(Clone, Copy, Debug)]
enum Input {
    Switch(bool),
    Retry,
    Plan(usize),
    Close,
    Obtained(bool),
    Opened(bool),
    Ready,
    Troubled,
    GivenUp(&'static str),
    GivenUpBefore,
    EarGone,
    EarFailed,
    NextWake,
}

#[derive(Clone, Debug)]
struct Heard {
    source: Source,
    settings: Settings,
    stopping: bool,
}

#[derive(Clone, Debug)]
struct Line {
    number: u64,
    plan: Arc<Plan>,
    ready: bool,
    proven: bool,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    machine: Machine,
    choices: u8,
    mishaps: u8,
    wish: bool,
    closed: bool,
    plan: usize,
    asked: Option<Vec<Package>>,
    owned: Vec<Vec<Package>>,
    opening: Option<Source>,
    held: Option<Source>,
    line: Option<Line>,
    ear: Option<Heard>,
}

struct Trial {
    channel: Channel,
    plans: Vec<Arc<Plan>>,
}

impl Trial {
    fn first(&self, choices: u8, mishaps: u8) -> World {
        let mut world = World {
            now: Time(0),
            machine: Machine::new(self.channel),
            choices,
            mishaps,
            wish: false,
            closed: false,
            plan: 0,
            asked: None,
            owned: Vec::new(),
            opening: None,
            held: None,
            line: None,
            ear: None,
        };
        self.tell(&mut world, Event::Planned(self.plans[0].clone()));
        world
    }

    fn inputs(&self) -> Vec<Input> {
        let mut inputs = vec![
            Input::Switch(true),
            Input::Switch(false),
            Input::Retry,
            Input::Close,
            Input::Obtained(true),
            Input::Obtained(false),
            Input::Opened(true),
            Input::Opened(false),
            Input::Ready,
            Input::Troubled,
            Input::GivenUp("stt.failed"),
            Input::GivenUp("model_missing"),
            Input::GivenUpBefore,
            Input::EarGone,
            Input::EarFailed,
            Input::NextWake,
        ];
        inputs.extend((0..self.plans.len()).map(Input::Plan));
        inputs
    }

    fn after(&self, world: &World, input: Input) -> Option<World> {
        let mut world = world.clone();
        let spend = |budget: &mut u8| {
            *budget = budget.checked_sub(1)?;
            Some(())
        };
        let event = match input {
            Input::Switch(on) => {
                if world.closed || (world.wish == on && world.machine.state().wanted == on) {
                    return None;
                }
                spend(&mut world.choices)?;
                world.wish = on;
                Event::Switch(on)
            }
            Input::Retry => {
                if !world.machine.state().can_retry() {
                    return None;
                }
                spend(&mut world.choices)?;
                Event::Retry
            }
            Input::Plan(index) => {
                if world.plan == index || world.closed {
                    return None;
                }
                spend(&mut world.choices)?;
                world.plan = index;
                Event::Planned(self.plans[index].clone())
            }
            Input::Close => {
                if world.closed || self.channel == Channel::Peer {
                    return None;
                }
                world.closed = true;
                world.wish = false;
                Event::Close
            }
            Input::Obtained(good) => {
                let packages = world.asked.take()?;
                if good {
                    world.owned.push(packages);
                    Event::Obtained(Ok(()))
                } else {
                    spend(&mut world.mishaps)?;
                    Event::Obtained(Err(failure("models.failed")))
                }
            }
            Input::Opened(good) => {
                let source = world.opening.take()?;
                if good {
                    world.held = Some(source);
                    Event::Opened(Ok(()))
                } else {
                    spend(&mut world.mishaps)?;
                    Event::Opened(Err(failure("capture.peer.target_unavailable")))
                }
            }
            Input::Ready | Input::Troubled | Input::GivenUp(_) => {
                let line = world.line.as_mut()?;
                let (standing, trouble) = match input {
                    Input::Ready => {
                        if line.ready && world.machine.state().trouble.is_none() {
                            return None;
                        }
                        (line.ready, line.proven) = (true, true);
                        (Standing::Ready, None)
                    }
                    Input::Troubled => {
                        spend(&mut world.mishaps)?;
                        (Standing::Waiting, Some(failure("stt.network")))
                    }
                    Input::GivenUp(code) => {
                        spend(&mut world.mishaps)?;
                        (Standing::GivenUp, Some(failure(code)))
                    }
                    _ => unreachable!(),
                };
                Event::Service {
                    number: line.number,
                    standing,
                    failure: trouble,
                }
            }
            Input::GivenUpBefore => Event::Service {
                number: world.line.as_ref()?.number - 1,
                standing: Standing::GivenUp,
                failure: Some(failure("stt.failed")),
            },
            Input::EarGone => {
                world.ear.take_if(|ear| ear.stopping)?;
                Event::EarEnded(None)
            }
            Input::EarFailed => {
                spend(&mut world.mishaps)?;
                world.ear.take_if(|ear| !ear.stopping)?;
                Event::EarEnded(Some(failure("capture.peer.target_exited")))
            }
            Input::NextWake => {
                world.now = world.machine.next_wake()?;
                Event::Tick
            }
        };
        let before = world.machine.clone();
        self.tell(&mut world, event);
        self.check(&world);
        let stale = matches!(input, Input::GivenUpBefore);
        assert!(
            !stale || world.machine == before,
            "an earlier service was heard"
        );
        Some(world)
    }

    fn tell(&self, world: &mut World, event: Event) {
        let was_wanted = world.wish;
        for effect in world.machine.on_event(world.now, event) {
            if !was_wanted {
                assert!(
                    matches!(
                        effect,
                        Effect::LeaveModels
                            | Effect::LeaveSound
                            | Effect::LeaveEar
                            | Effect::StopEar
                            | Effect::Release(_)
                            | Effect::Report(_)
                    ),
                    "{effect:?} after the user stopped"
                );
            }
            self.carry_out(world, effect);
        }
    }

    fn carry_out(&self, world: &mut World, effect: Effect) {
        match effect {
            Effect::Obtain(packages) => {
                assert!(world.asked.replace(packages).is_none(), "asked twice");
            }
            Effect::LeaveModels => assert!(world.asked.take().is_some()),
            Effect::Serve { number, plan } => {
                assert!(plan.keys.is_ok());
                let packages = plan.hearer.packages();
                assert!(packages.is_empty() || world.owned.contains(&packages));
                match &world.line {
                    None => assert!(world.ear.is_none(), "an ear from before still speaks"),
                    Some(line) => {
                        assert!(line.plan.hearer.recognizes() && plan.hearer.recognizes());
                    }
                }
                let ready = !plan.hearer.loads();
                let proven = ready || world.line.as_ref().is_some_and(|line| line.proven);
                world.line = Some(Line {
                    number,
                    plan,
                    ready,
                    proven,
                });
            }
            Effect::Release(stop) => {
                assert!(world.line.take().is_some(), "released twice");
                match stop {
                    Stop::WhenFinished => {
                        assert!(world.ear.is_none(), "the last words are cut off");
                    }
                    Stop::Now => {}
                }
            }
            Effect::Open(source) => {
                assert!(world.opening.is_none() && world.held.is_none());
                assert_eq!(source, self.plans[world.plan].source);
                world.opening = Some(source);
            }
            Effect::LeaveSound => {
                assert!(world.opening.take().is_some() | world.held.take().is_some());
            }
            Effect::Listen { settings, plan } => {
                assert!(world.ear.is_none(), "two ears");
                let line = world.line.as_ref().expect("nobody listens");
                assert!(Arc::ptr_eq(&line.plan, &plan));
                assert!(line.proven || self.channel == Channel::Peer);
                world.ear = Some(Heard {
                    source: world.held.take().expect("nothing to hear"),
                    settings,
                    stopping: false,
                });
            }
            Effect::Change(settings) => {
                let ear = world.ear.as_mut().expect("no ear to change");
                assert!(!ear.stopping && ear.settings != settings);
                ear.settings = settings;
            }
            Effect::StopEar => {
                let ear = world.ear.as_mut().expect("no ear to stop");
                assert!(!std::mem::replace(&mut ear.stopping, true));
            }
            Effect::LeaveEar => assert!(world.ear.take().is_some_and(|ear| ear.stopping)),
            Effect::Report(_) | Effect::Alert(_) => {}
        }
    }

    fn check(&self, world: &World) {
        let state = world.machine.state();
        let hearing = world.ear.as_ref().filter(|ear| !ear.stopping);
        assert!(world.wish || !state.wanted, "a start won over a later stop");
        if !world.wish {
            assert!(world.asked.is_none() && world.opening.is_none() && world.held.is_none());
            assert!(hearing.is_none(), "it hears after the switch is off");
            assert!(world.line.is_none(), "work goes on after the switch is off");
            assert!(matches!(state.phase, Phase::Off | Phase::Stopping));
        }
        match state.phase {
            Phase::Off | Phase::Failed => {
                assert!(world.ear.is_none() && world.line.is_none());
                assert_eq!(state.phase == Phase::Failed, state.trouble.is_some());
            }
            Phase::Stopping => assert!(world.machine.next_wake().is_some()),
            Phase::Starting(_) => assert!(
                world.asked.is_some() || world.machine.next_wake().is_some(),
                "starting without an end"
            ),
            Phase::On => {
                let ear = hearing.expect("on without an ear");
                let wanted = &self.plans[world.plan];
                let line = world.line.as_ref().expect("on without a service");
                assert!(ear.source == wanted.source || world.opening.is_some());
                let taken_over = line.plan.heard_alike(wanted);
                assert!(taken_over || world.asked.is_some() || state.trouble.is_some());
                let settings = if taken_over { wanted } else { &line.plan };
                if ear.source == wanted.source {
                    assert_eq!(ear.settings, settings.ear, "a change was lost");
                }
            }
        }
    }

    fn settle(&self, world: &World, order: &[Input]) -> World {
        let mut world = world.clone();
        for _ in 0..24 {
            if world.machine.state().settled() && world.asked.is_none() && world.opening.is_none() {
                return world;
            }
            world = order
                .iter()
                .find_map(|input| self.after(&world, *input))
                .unwrap_or_else(|| panic!("nothing left to wait for: {world:?}"));
        }
        panic!("never settled: {world:?}");
    }

    fn ends(&self, world: &World) {
        let mut patient = world.clone();
        patient.mishaps = u8::MAX;
        self.settle(&patient, &[Input::NextWake, Input::Obtained(false)]);
        let lucky = [
            Input::Obtained(true),
            Input::Opened(true),
            Input::EarGone,
            Input::Ready,
        ];
        let settled = self.settle(world, &lucky);
        let state = settled.machine.state();
        if state.wanted && state.trouble.is_none() {
            assert_eq!(state.phase, Phase::On);
            let line = settled.line.as_ref().unwrap();
            assert!(line.plan.heard_alike(&self.plans[world.plan]));
        }
    }

    fn explore(&self, choices: u8, mishaps: u8) -> usize {
        let first = self.first(choices, mishaps);
        let inputs = self.inputs();
        let mut known = HashSet::from([key(&first)]);
        let mut queue = VecDeque::from([first]);
        while let Some(world) = queue.pop_front() {
            self.ends(&world);
            for world in inputs.iter().filter_map(|input| self.after(&world, *input)) {
                if known.insert(key(&world)) {
                    assert!(known.len() < LIMIT, "not every order was tried");
                    queue.push_back(world);
                }
            }
        }
        known.len()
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

fn explore(channel: Channel, plans: &[(Hears, f64, &str)], choices: u8, mishaps: u8) {
    let plans = plans
        .iter()
        .map(|(hears, onset, place)| plan(channel, *hears, *onset, place))
        .collect();
    let trial = Trial { channel, plans };
    println!("{channel:?}: {} states", trial.explore(choices, mishaps));
}

#[test]
fn talk_follows_the_last_word_in_every_order() {
    explore(
        Channel::Own,
        &[
            (Hears::Local, 0.3, ""),
            (Hears::Cloud, 0.3, ""),
            (Hears::Voice, 0.5, ""),
        ],
        4,
        1,
    );
}

#[test]
fn listen_follows_the_last_word_in_every_order() {
    explore(
        Channel::Peer,
        &[
            (Hears::Cloud, 0.3, "A"),
            (Hears::Local, 0.3, "B"),
            (Hears::Cloud, 0.5, "A"),
        ],
        4,
        1,
    );
}

#[test]
fn a_service_that_cannot_start_leaves_the_earlier_one() {
    explore(
        Channel::Peer,
        &[
            (Hears::Local, 0.3, "A"),
            (Hears::Keyless, 0.4, "A"),
            (Hears::Voice, 0.4, "B"),
        ],
        3,
        2,
    );
}
