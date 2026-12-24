use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, Outcome, Recognized, Recognizer, SegmentId, SourceLanguage, SpeechId, Transcript,
};
use puripuly_base::{Channel, Room, Time};

use super::explore::explore;
use crate::carrier::{Do, Event as Carried};
use crate::helper::{Command, Event as Said};
use crate::machine::{Effect, Event, Listening, Machine, Report};
use crate::silence::Silence;
use crate::status::Route;
use crate::wire::{Key, Secret};

const NAMES: [&str; 5] = ["usr_ada", "usr_bob", "usr_cyd", "usr_dan", "usr_eve"];
const WALL_MS: u64 = 1_000_000_000;
const PATIENCE_MS: u64 = 6_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Budget {
    says: u8,
    moves: u8,
    crowds: u8,
    losses: u8,
    crashes: u8,
    stops: u8,
    listens: u8,
    talks: u8,
    sleeps: u8,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Handed {
    grant: Option<u64>,
    body: Vec<u8>,
}

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct Line {
    number: u64,
    handed: VecDeque<Handed>,
    wire: VecDeque<Vec<u8>>,
    silence: Silence,
    unheard: Option<u64>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Person {
    machine: Machine,
    running: bool,
    topic: Option<Secret>,
    grants: BTreeSet<u64>,
    lines: BTreeMap<usize, Line>,
    place: (u8, usize),
    on: bool,
    follows: bool,
    listens: bool,
    talks: bool,
    direct: bool,
    speaking: Option<(u64, bool)>,
    heard: BTreeSet<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Spoken {
    by: usize,
    place: Option<(u8, usize)>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct World {
    now: Time,
    people: Vec<Person>,
    invited: bool,
    numbers: u64,
    spoken: BTreeMap<u64, Spoken>,
    left: Budget,
}

#[derive(Clone, Copy, Debug)]
enum Act {
    Meet(usize, usize),
    Hand(usize, usize),
    Deliver(usize, usize),
    Begin(usize),
    Finish(usize),
    Move(usize),
    Crowd(usize),
    Lose(usize, usize),
    Crash(usize),
    Stop(usize),
    Start(usize),
    Listen(usize),
    Talk(usize),
    Wake,
    Sleep,
}

fn key(person: usize) -> Key {
    Key([person as u8 + 1; 32])
}

impl World {
    fn new(count: usize, invited: bool, left: Budget) -> Self {
        let person = |index: usize| Person {
            machine: Machine::new([index as u8 + 40; 32]),
            running: false,
            topic: None,
            grants: BTreeSet::new(),
            lines: BTreeMap::new(),
            place: (0, count),
            on: false,
            follows: false,
            listens: true,
            talks: true,
            direct: false,
            speaking: None,
            heard: BTreeSet::new(),
        };
        let mut world = Self {
            now: Time(1_000),
            people: (0..count).map(person).collect(),
            invited,
            numbers: 0,
            spoken: BTreeMap::new(),
            left,
        };
        for one in 0..count {
            world.tell_wishes(one).expect("nothing is wrong yet");
        }
        world.begin().expect("nothing is wrong yet");
        world
    }

    fn begin(&mut self) -> Result<(), String> {
        let wall_ms = WALL_MS + self.now.0;
        if self.invited {
            self.send(0, Event::Invite { wall_ms })?;
            let group = self.people[0].machine.invitation();
            let group = group.ok_or("nobody was invited")?;
            for one in 1..self.people.len() {
                self.send(one, Event::Join { wall_ms, group })?;
            }
        } else {
            for one in 0..self.people.len() {
                self.send(one, Event::Start)?;
            }
        }
        for one in 0..self.people.len() {
            self.people[one].on = true;
            self.look(one)?;
        }
        Ok(())
    }

    fn tell_wishes(&mut self, one: usize) -> Result<(), String> {
        let person = &self.people[one];
        let listening = Listening {
            wanted: person.listens,
            running: person.listens,
            ..Listening::default()
        };
        let talk = person.talks.then(|| "deepgram".into());
        self.send(one, Event::Listening(listening))?;
        self.send(one, Event::Talk(talk))
    }

    fn look(&mut self, one: usize) -> Result<(), String> {
        let (instance, members) = self.people[one].place;
        if !self.people[one].follows {
            return Ok(());
        }
        let room = Room {
            instance: format!("wrld_{instance}").into(),
            members: NAMES[..members]
                .iter()
                .map(|name| Arc::from(*name))
                .collect(),
            own: Some(NAMES[one].into()),
            eligible: true,
            names: BTreeMap::new(),
        };
        let event = Event::Room {
            room: Some(Arc::new(room)),
            vrchat_running: true,
        };
        self.send(one, event)
    }

    fn send(&mut self, one: usize, event: Event) -> Result<(), String> {
        let effects = self.people[one].machine.on_event(self.now, event);
        for effect in effects {
            match effect {
                Effect::Carry(order) => self.carry(one, order)?,
                Effect::Report(report) => self.reported(one, report)?,
            }
        }
        Ok(())
    }

    fn said(&mut self, one: usize, said: Said) -> Result<(), String> {
        self.send(one, Event::Carrier(Carried::Said(Some(said))))
    }

    fn carry(&mut self, one: usize, order: Do) -> Result<(), String> {
        let person = &mut self.people[one];
        if matches!(order, Do::Start { .. }) == person.running {
            return Err("an order does not fit the helper".to_owned());
        }
        match order {
            Do::Start { .. } => {
                person.running = true;
                for said in [
                    Said::Identity(key(one)),
                    Said::Bootstrapped,
                    Said::Listening,
                ] {
                    self.said(one, said)?;
                }
            }
            Do::Kill | Do::Tell(Command::Stop) => self.end(one)?,
            Do::Grant(grant) => {
                person.grants.insert(grant);
            }
            Do::Revoke(grant) => {
                person.grants.remove(&grant);
            }
            Do::Tell(Command::Topic(topic)) => person.topic = topic,
            Do::Tell(Command::Retain { .. }) => {}
            Do::Tell(Command::Drop { link }) => {
                let other = person.lines.iter().find(|(_, line)| line.number == link);
                if let Some(other) = other.map(|(other, _)| *other) {
                    self.lose(one, other)?;
                }
            }
            Do::Tell(Command::Send { link, grant, body }) => {
                let line = person.lines.values_mut().find(|line| line.number == link);
                if let Some(line) = line {
                    line.silence.said(&body);
                    line.handed.push_back(Handed { grant, body });
                }
            }
        }
        Ok(())
    }

    fn check_lines(&mut self) -> Result<bool, String> {
        let now = self.now;
        let mut lost = false;
        for (one, other) in self.pairs() {
            let person = &self.people[one];
            let Some(line) = person.lines.get(&other) else {
                continue;
            };
            let withdrawn = line.unheard;
            let withdrawn = withdrawn.is_some_and(|grant| !person.grants.contains(&grant));
            let silent = line.silence.ends().is_some_and(|ends| now >= ends);
            if withdrawn || silent {
                self.lose(one, other)?;
                lost = true;
            }
        }
        Ok(lost)
    }

    fn end(&mut self, one: usize) -> Result<(), String> {
        let person = &mut self.people[one];
        person.running = false;
        person.topic = None;
        person.grants.clear();
        let others: Vec<usize> = std::mem::take(&mut person.lines).into_keys().collect();
        for other in others {
            self.hang_up(other, one)?;
        }
        self.send(one, Event::Carrier(Carried::Ended))
    }

    fn lose(&mut self, one: usize, other: usize) -> Result<(), String> {
        self.hang_up(one, other)?;
        self.hang_up(other, one)
    }

    fn hang_up(&mut self, one: usize, other: usize) -> Result<(), String> {
        match self.people[one].lines.remove(&other) {
            Some(line) => self.said(one, Said::Disconnected { link: line.number }),
            None => Ok(()),
        }
    }

    fn meet(&mut self, one: usize, other: usize) -> Result<(), String> {
        self.numbers += 1;
        let number = self.numbers;
        for (one, other) in [(one, other), (other, one)] {
            let line = Line {
                number,
                ..Line::default()
            };
            self.people[one].lines.insert(other, line);
        }
        for (one, other) in [(one, other), (other, one)] {
            let handshake = Box::new([number as u8; 64]);
            let connected = Said::Connected {
                link: number,
                key: key(other),
                handshake,
            };
            self.said(one, connected)?;
        }
        Ok(())
    }

    fn hand(&mut self, one: usize, other: usize) -> Result<(), String> {
        let place = self.people[one].place;
        let person = &mut self.people[one];
        let Some(line) = person.lines.get_mut(&other) else {
            return Ok(());
        };
        let Some(Handed { grant, body }) = line.handed.pop_front() else {
            return Ok(());
        };
        if grant.is_some_and(|grant| !person.grants.contains(&grant)) {
            return self.lose(one, other);
        }
        let link = line.number;
        let text = original(&body);
        line.wire.push_back(body);
        line.unheard = grant.or(line.unheard);
        if let Some(text) = text {
            let spoken = &self.spoken[&text];
            if spoken.place != Some(place) || !self.people[one].on {
                return Err("words went out after the permission was withdrawn".to_owned());
            }
            if place.1 > 4 {
                return Err("words went to a fifth".to_owned());
            }
        }
        self.said(one, Said::Sent { link })
    }

    fn deliver(&mut self, from: usize, to: usize) -> Result<(), String> {
        let line = self.people[from].lines.get_mut(&to);
        let Some(body) = line.and_then(|line| line.wire.pop_front()) else {
            return Ok(());
        };
        let now = self.now;
        let Some(line) = self.people[to].lines.get_mut(&from) else {
            return Ok(());
        };
        line.unheard = None;
        line.silence.heard(now, &body);
        let link = line.number;
        self.said(to, Said::Frame { link, body })
    }

    fn reported(&mut self, one: usize, report: Report) -> Result<(), String> {
        match report {
            Report::FollowRoom(follows) => self.people[one].follows = follows,
            Report::Direct(direct) => {
                self.people[one].direct = direct;
                if direct && self.people[one].place.1 > 4 {
                    return Err("a fifth is heard directly".to_owned());
                }
            }
            Report::Original(original) => {
                let number = word(&original.text).ok_or("the words are not ours")?;
                let spoken = self.spoken.get(&number).ok_or("nobody said this")?;
                if !self.invited && spoken.place != Some(self.people[one].place) {
                    return Err("words were heard in another room".to_owned());
                }
                if spoken.by == one {
                    return Err("someone hears themselves".to_owned());
                }
                if !self.people[one].direct {
                    return Err("words came while the game is heard".to_owned());
                }
                if !self.people[one].heard.insert(number) {
                    return Err("words were heard twice".to_owned());
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn begin_to_speak(&mut self, one: usize) -> Result<(), String> {
        self.numbers += 1;
        let number = self.numbers;
        self.people[one].speaking = Some((number, true));
        self.send(
            one,
            Event::Recognized(Box::new(Recognized::Began {
                segment: segment(number),
                heard_from: self.now,
                at: self.now,
                onset: true,
                recognizer: recognizer(),
            })),
        )
    }

    fn finish_speaking(&mut self, one: usize) -> Result<(), String> {
        let Some((number, whole)) = self.people[one].speaking.take() else {
            return Ok(());
        };
        let place = whole.then_some(self.people[one].place);
        self.spoken.insert(number, Spoken { by: one, place });
        let ended = Recognized::Ended {
            segment: segment(number),
            at: self.now,
            boundary: Boundary::Silence,
            silence_ms: 0,
            unfinished: false,
            length_ms: 1,
        };
        let closed = Recognized::Closed {
            speech: SpeechId::Segment(segment(number)),
            recognizer: recognizer(),
            outcome: Outcome::Final(Transcript {
                text: format!("w{number}").into(),
                ..Transcript::default()
            }),
            joined: Vec::new(),
            voiced_to: Some(self.now),
            at: self.now,
        };
        self.send(one, Event::Recognized(Box::new(ended)))?;
        self.send(one, Event::Recognized(Box::new(closed)))
    }

    fn go(&mut self, one: usize, place: (u8, usize)) -> Result<(), String> {
        let person = &mut self.people[one];
        let (from, lines) = (person.place, person.lines.len());
        let secret = |line: &Line| line.handed.iter().any(|handed| handed.grant.is_some());
        let owes = person.lines.values().any(secret);
        person.place = place;
        if let Some((_, whole)) = &mut person.speaking {
            *whole = false;
        }
        self.look(one)?;
        self.check_lines()?;
        if from.0 == place.0 && !owes && self.people[one].lines.len() < lines {
            return Err("a guest cost a link".to_owned());
        }
        Ok(())
    }

    fn wake(&mut self) -> Result<(), String> {
        if let Some(wake) = self.next_wake() {
            self.now = self.now.max(wake);
        }
        self.tick()
    }

    fn next_wake(&self) -> Option<Time> {
        let people = self.people.iter();
        let wakes = people.flat_map(|person| {
            let silences = person.lines.values().map(|line| line.silence.ends());
            silences.chain([person.machine.next_wake()])
        });
        wakes.flatten().min()
    }

    fn tick(&mut self) -> Result<(), String> {
        self.check_lines()?;
        for one in 0..self.people.len() {
            let machine = &self.people[one].machine;
            if machine.next_wake().is_some_and(|wake| wake <= self.now) {
                self.send(one, Event::Tick)?;
                let machine = &self.people[one].machine;
                if machine.next_wake().is_some_and(|wake| wake <= self.now) {
                    return Err("time stands still".to_owned());
                }
            }
        }
        Ok(())
    }

    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let count = self.people.len();
        (0..count).flat_map(move |one| {
            let others = (0..count).filter(move |other| *other != one);
            others.map(move |other| (one, other))
        })
    }

    fn can_meet(&self, one: usize, other: usize) -> bool {
        let (first, second) = (&self.people[one], &self.people[other]);
        one < other
            && first.topic.is_some()
            && first.topic == second.topic
            && !first.lines.contains_key(&other)
    }

    fn flow(&mut self) -> Result<(), String> {
        let mut moved = true;
        while moved {
            moved = false;
            for (one, other) in self.pairs() {
                if self.can_meet(one, other) {
                    self.meet(one, other)?;
                    moved = true;
                }
                let waits = |line: &Line| !line.handed.is_empty() || !line.wire.is_empty();
                if self.people[one].lines.get(&other).is_some_and(waits) {
                    self.hand(one, other)?;
                    self.deliver(one, other)?;
                    moved = true;
                }
            }
        }
        Ok(())
    }

    fn settle(&mut self) -> Result<(), String> {
        let until = self.now.after(PATIENCE_MS);
        self.flow()?;
        while self.now < until {
            let wake = self.next_wake().unwrap_or(until);
            self.now = self.now.max(wake.min(until));
            if self.check_lines()? {
                return Err("a living link was closed".to_owned());
            }
            self.tick()?;
            self.flow()?;
        }
        Ok(())
    }

    fn shares(&self, one: usize) -> bool {
        let person = &self.people[one];
        let all = self.people.iter().enumerate();
        person.on
            && person.place.1 == self.people.len()
            && all.clone().all(|(index, other)| {
                other.on && other.place == person.place && (other.talks || index == one)
            })
    }
}

fn segment(number: u64) -> SegmentId {
    SegmentId {
        channel: Channel::Own,
        number,
    }
}

fn recognizer() -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: "deepgram".into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    })
}

fn word(text: &str) -> Option<u64> {
    text.strip_prefix('w')?.parse().ok()
}

fn original(body: &[u8]) -> Option<u64> {
    let frame: serde_json::Value = serde_json::from_slice(body).ok()?;
    (frame["type"] == "original").then(|| word(frame["text"].as_str()?))?
}

impl super::explore::World for World {
    type Act = Act;

    fn acts(&self) -> Vec<Act> {
        let left = &self.left;
        let mut acts = vec![Act::Wake];
        for (one, other) in self.pairs() {
            let line = self.people[one].lines.get(&other);
            if self.can_meet(one, other) {
                acts.push(Act::Meet(one, other));
            }
            if line.is_some_and(|line| !line.handed.is_empty()) {
                acts.push(Act::Hand(one, other));
            }
            if line.is_some_and(|line| !line.wire.is_empty()) {
                acts.push(Act::Deliver(one, other));
            }
            if left.losses > 0 && one < other && line.is_some() {
                acts.push(Act::Lose(one, other));
            }
        }
        if left.sleeps > 0 {
            acts.push(Act::Sleep);
        }
        for (one, person) in self.people.iter().enumerate() {
            let mut allow = |allowed: bool, act: Act| {
                if allowed {
                    acts.push(act);
                }
            };
            allow(left.says > 0 && person.speaking.is_none(), Act::Begin(one));
            allow(person.speaking.is_some(), Act::Finish(one));
            allow(left.moves > 0, Act::Move(one));
            allow(left.crowds > 0, Act::Crowd(one));
            allow(left.crashes > 0 && person.running, Act::Crash(one));
            allow(left.stops > 0 && person.on, Act::Stop(one));
            let stopped = !person.on && !person.machine.stopping();
            allow(stopped, Act::Start(one));
            allow(left.listens > 0, Act::Listen(one));
            allow(left.talks > 0, Act::Talk(one));
        }
        acts
    }

    fn act(&mut self, act: Act) -> Result<(), String> {
        let left = &mut self.left;
        match act {
            Act::Meet(one, other) => self.meet(one, other),
            Act::Hand(one, other) => self.hand(one, other),
            Act::Deliver(one, other) => self.deliver(one, other),
            Act::Begin(one) => {
                left.says -= 1;
                self.begin_to_speak(one)
            }
            Act::Finish(one) => self.finish_speaking(one),
            Act::Move(one) => {
                left.moves -= 1;
                let (instance, members) = self.people[one].place;
                self.go(one, (instance ^ 1, members))
            }
            Act::Crowd(one) => {
                left.crowds -= 1;
                let (instance, members) = self.people[one].place;
                let count = self.people.len();
                let crowd = if self.left.crowds.is_multiple_of(2) {
                    5
                } else {
                    count + 1
                };
                let members = if members == count { crowd } else { count };
                self.go(one, (instance, members))
            }
            Act::Lose(one, other) => {
                left.losses -= 1;
                self.lose(one, other)
            }
            Act::Crash(one) => {
                left.crashes -= 1;
                self.end(one)
            }
            Act::Stop(one) => {
                left.stops -= 1;
                self.people[one].on = false;
                self.send(one, Event::Stop)
            }
            Act::Start(one) => {
                self.people[one].on = true;
                let start = if let Some(group) = self.people[0].machine.invitation() {
                    let wall_ms = WALL_MS + self.now.0;
                    Event::Join { wall_ms, group }
                } else {
                    Event::Start
                };
                self.send(one, start)?;
                self.look(one)
            }
            Act::Listen(one) => {
                left.listens -= 1;
                self.people[one].listens ^= true;
                self.tell_wishes(one)
            }
            Act::Talk(one) => {
                left.talks -= 1;
                self.people[one].talks ^= true;
                self.tell_wishes(one)
            }
            Act::Wake => self.wake(),
            Act::Sleep => {
                left.sleeps -= 1;
                self.now = self.now.after(1_600);
                self.tick()
            }
        }
    }

    fn at_rest(&self) -> Result<(), String> {
        let mut world = self.clone();
        world.settle()?;
        for one in 0..world.people.len() {
            let person = &world.people[one];
            let expected = world.shares(one) && person.listens && !world.invited;
            let direct = person.machine.status().route == Route::Direct;
            if direct != person.direct {
                return Err("what is shown is not what is heard".to_owned());
            }
            if direct && !world.shares(one) {
                return Err("the game is not heard though someone is missing".to_owned());
            }
            if expected && !direct {
                return Err("sharing did not begin again".to_owned());
            }
        }
        for one in 0..world.people.len() {
            if world.people[one].speaking.is_some() {
                world.finish_speaking(one)?;
            }
            world.now = world.now.after(1);
            world.begin_to_speak(one)?;
            let (number, _) = world.people[one].speaking.unwrap_or_default();
            world.finish_speaking(one)?;
            world.flow()?;
            for (other, person) in world.people.iter().enumerate() {
                if other != one && person.direct && !person.heard.contains(&number) {
                    return Err("words were lost".to_owned());
                }
            }
        }
        Ok(())
    }
}

fn sharing(count: usize, invited: bool, left: Budget) -> World {
    let mut world = World::new(count, invited, left);
    world.settle().expect("nothing disturbs them");
    for person in &world.people {
        assert!(person.direct, "undisturbed people share");
    }
    world
}

#[test]
fn two_who_share_and_are_disturbed() {
    let left = Budget {
        says: 1,
        moves: 2,
        losses: 1,
        crowds: 1,
        ..Budget::default()
    };
    explore("two are disturbed", 20_000, sharing(2, false, left));
}

#[test]
fn two_who_share_and_change_their_mind() {
    let left = Budget {
        says: 1,
        stops: 1,
        listens: 2,
        talks: 2,
        crashes: 1,
        sleeps: 1,
        ..Budget::default()
    };
    explore("two change their mind", 20_000, sharing(2, false, left));
}

#[test]
fn two_who_meet_while_things_change() {
    let left = Budget {
        says: 1,
        moves: 2,
        losses: 1,
        stops: 1,
        ..Budget::default()
    };
    explore("two meet", 20_000, World::new(2, false, left));
}

#[test]
fn three_who_share_and_are_disturbed() {
    let left = Budget {
        says: 1,
        moves: 1,
        losses: 1,
        stops: 1,
        ..Budget::default()
    };
    explore("three are disturbed", 8_000, sharing(3, false, left));
}

#[test]
fn an_invited_group_that_is_disturbed() {
    let left = Budget {
        says: 1,
        moves: 1,
        losses: 1,
        crashes: 1,
        ..Budget::default()
    };
    explore("a group is disturbed", 8_000, sharing(2, true, left));
}

#[test]
fn an_invited_group_with_a_guest() {
    let left = Budget {
        says: 1,
        crowds: 3,
        losses: 1,
        ..Budget::default()
    };
    explore("a group has a guest", 12_000, sharing(2, true, left));
}
