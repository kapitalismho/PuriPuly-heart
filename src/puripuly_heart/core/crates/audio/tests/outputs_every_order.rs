use std::collections::{BTreeSet, HashSet, VecDeque};

use puripuly_audio::loopback::machine::{
    Choice, Effect, Event, Machine, Output, Outputs, RETRY_MS, SETTLE_MS, Wish,
};
use puripuly_base::Time;

#[derive(Clone, Copy, Debug)]
enum Input {
    Goes(&'static str, Option<&'static str>),
    Comes(&'static str, bool),
    Default(&'static str),
    Refuses(&'static str, bool),
    Told,
    Breaks,
    Wait(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct World {
    present: BTreeSet<&'static str>,
    default: Option<&'static str>,
    refusing: BTreeSet<&'static str>,
    untold: bool,
}

#[derive(Clone, Debug)]
struct Room {
    now: Time,
    world: World,
    machine: Machine,
    wish: Wish,
    capture: Option<Choice>,
    reported: Option<Choice>,
    broken: bool,
    path: Vec<Input>,
}

fn output(id: &str) -> Output {
    Output {
        id: id.into(),
        name: id.to_owned(),
    }
}

impl World {
    fn outputs(&self) -> Outputs {
        Outputs {
            present: self.present.iter().map(|id| output(id)).collect(),
            default: self.default.map(Into::into),
        }
    }
}

impl Room {
    fn new(wish: Wish) -> Self {
        let world = World {
            present: BTreeSet::from(["A", "B"]),
            default: Some("B"),
            refusing: BTreeSet::new(),
            untold: false,
        };
        let first = wish.choose(&world.outputs()).expect("both are there");
        Self {
            now: Time::ZERO,
            machine: Machine::new(wish.clone(), first.clone()),
            wish,
            capture: Some(first.clone()),
            reported: Some(first),
            broken: false,
            path: Vec::new(),
            world,
        }
    }

    fn inputs(&self) -> Vec<Input> {
        let mut inputs = vec![Input::Wait(SETTLE_MS / 2), Input::Wait(RETRY_MS)];
        for id in ["A", "B"] {
            let other = if id == "A" { "B" } else { "A" };
            if self.world.present.contains(id) {
                let left = self.world.present.contains(other).then_some(other);
                inputs.push(Input::Goes(id, left));
                inputs.push(Input::Default(id));
            } else {
                inputs.push(Input::Comes(id, true));
                inputs.push(Input::Comes(id, false));
            }
            inputs.push(Input::Refuses(id, !self.world.refusing.contains(id)));
        }
        if self.world.untold {
            inputs.push(Input::Told);
        }
        if self.capture.is_some() {
            inputs.push(Input::Breaks);
        }
        inputs
    }

    fn state(&self) -> (World, Option<Choice>, bool, Option<u64>) {
        let look_in = self.machine.next_look().map(|at| at.since(self.now));
        (
            self.world.clone(),
            self.capture.clone(),
            self.broken,
            look_in,
        )
    }

    fn take(&mut self, input: Input) {
        self.path.push(input);
        match input {
            Input::Goes(id, left) => {
                self.world.present.remove(id);
                if self.world.default == Some(id) {
                    self.world.default = left;
                }
                self.world.untold = true;
            }
            Input::Comes(id, leads) => {
                self.world.present.insert(id);
                if leads || self.world.default.is_none() {
                    self.world.default = Some(id);
                }
                self.world.untold = true;
            }
            Input::Default(id) => {
                self.world.default = Some(id);
                self.world.untold = true;
            }
            Input::Refuses(id, true) => {
                self.world.refusing.insert(id);
            }
            Input::Refuses(id, false) => {
                self.world.refusing.remove(id);
            }
            Input::Told => {
                self.world.untold = false;
                self.tell(Event::Changed);
            }
            Input::Breaks => self.breaks(),
            Input::Wait(milliseconds) => self.wait(milliseconds),
        }
        self.broken |= self
            .capture
            .as_ref()
            .is_some_and(|capture| !self.present(capture));
    }

    fn wait(&mut self, milliseconds: u64) {
        if self.broken {
            self.breaks();
        }
        let until = self.now.after(milliseconds);
        while self.now < until {
            self.now = self.now.after(SETTLE_MS / 2);
            self.tell(Event::Tick);
        }
    }

    fn breaks(&mut self) {
        self.broken = true;
        self.tell(Event::Lost);
    }

    fn present(&self, choice: &Choice) -> bool {
        self.world
            .present
            .iter()
            .any(|id| output(id).id == choice.output.id)
    }

    fn tell(&mut self, event: Event) {
        let mut events = VecDeque::from([event]);
        let mut opened = 0;
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(self.now, event) {
                match effect {
                    Effect::Look => events.push_back(Event::Found(self.world.outputs())),
                    Effect::Close => {
                        let closed = self.capture.take().expect("only an open capture is closed");
                        assert!(
                            self.broken || !self.present(&closed),
                            "a working capture was closed after {:?}",
                            self.path
                        );
                        self.broken = false;
                    }
                    Effect::Open(choice) => {
                        opened += 1;
                        let id = &*choice.output.id.0;
                        let refused = self.world.refusing.contains(id);
                        if !refused {
                            assert!(self.world.present.contains(id));
                            self.capture = Some(choice);
                            self.broken = false;
                        }
                        events.push_back(if refused {
                            Event::Refused
                        } else {
                            Event::Opened
                        });
                    }
                    Effect::Report(choice) => self.reported = choice,
                }
            }
        }
        assert!(opened <= 1, "opened {opened} outputs after {:?}", self.path);
        assert_eq!(
            self.reported, self.capture,
            "the state names what is captured after {:?}",
            self.path
        );
    }

    fn settles(mut self) {
        self.world.refusing.clear();
        if self.world.untold && self.capture.is_some() {
            self.take(Input::Told);
        }
        self.wait(RETRY_MS);
        assert_eq!(
            self.capture,
            self.wish.choose(&self.world.outputs()),
            "after {:?}",
            self.path
        );
    }
}

fn check(wish: &Wish) {
    let first = Room::new(wish.clone());
    let mut seen = HashSet::from([first.state()]);
    let mut waiting = VecDeque::from([first]);
    let mut deepest = 0;
    while let Some(room) = waiting.pop_front() {
        room.clone().settles();
        deepest = room.path.len();
        for input in room.inputs() {
            let mut next = room.clone();
            next.take(input);
            if seen.insert(next.state()) {
                waiting.push_back(next);
            }
        }
    }
    println!("{wish:?}: {} states, {deepest} inputs deep", seen.len());
}

#[test]
fn the_wanted_output_is_captured_after_every_order() {
    check(&Wish::Default);
    check(&Wish::named("A"));
}

#[test]
fn changes_in_quick_succession_reopen_once() {
    let mut machine = Room::new(Wish::Default).machine;
    let mut looks = 0;
    for at in (0..1_000).step_by(10) {
        let event = if at < 500 && at % 100 == 0 {
            Event::Changed
        } else {
            Event::Tick
        };
        looks += machine.on_event(Time(at), event).len();
    }
    assert_eq!(looks, 1);
}
