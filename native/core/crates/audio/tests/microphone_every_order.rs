use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, VecDeque};

use puripuly_audio::Format;
use puripuly_audio::microphone::opener::{Effect, Event, Opener, SETTLED_MS};
use puripuly_audio::microphone::{Choice, Ending, Endpoint, Listing, Stage, Step, Way};
use puripuly_base::Time;

const LIMIT: usize = 400_000;
const FORMAT: Format = Format {
    rate: 48_000,
    channels: 2,
};
const LOST: Ending = Ending {
    step: Step::Read,
    code: 0x8889_0004,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Happening {
    Want(usize),
    Stop,
    Listed,
    NotListed,
    Appears(&'static str),
    Disappears(&'static str),
    DefaultIs(&'static str),
    Opened,
    Sound,
    Ended,
    ToNextWake,
    Wait(u64),
}

#[derive(Clone, Debug)]
struct Device {
    name: String,
    way: Way,
    opened: bool,
    heard: Option<Time>,
    closing: bool,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    opener: Opener,
    wanted: Option<usize>,
    present: BTreeSet<&'static str>,
    default: Option<&'static str>,
    known: BTreeSet<&'static str>,
    known_default: Option<&'static str>,
    seen: (BTreeSet<&'static str>, Option<&'static str>),
    unread: bool,
    looks: usize,
    device: Option<Device>,
    failed: BTreeSet<(String, Way)>,
    waiting: bool,
    worked: bool,
}

fn choices() -> [Choice; 2] {
    [
        Choice::saved("Windows WASAPI", "saved"),
        Choice::saved("MME", ""),
    ]
}

fn listing((present, default): &(BTreeSet<&'static str>, Option<&'static str>)) -> Listing {
    let endpoint = |name: &&'static str| Endpoint {
        id: (*name).into(),
        name: (*name).into(),
        label: "".into(),
        adapter: "".into(),
        own: Some(FORMAT),
    };
    Listing {
        endpoints: present.iter().map(endpoint).collect(),
        default: default.map(Into::into),
        ..Listing::default()
    }
}

impl World {
    fn new(present: &[&'static str]) -> Self {
        Self {
            now: Time::ZERO,
            opener: Opener::default(),
            wanted: None,
            present: present.iter().copied().collect(),
            default: present.last().copied(),
            known: BTreeSet::new(),
            known_default: None,
            seen: (BTreeSet::new(), None),
            unread: false,
            looks: 0,
            device: None,
            failed: BTreeSet::new(),
            waiting: false,
            worked: false,
        }
    }

    fn next_attempt(&self) -> Option<(&'static str, Way)> {
        let choice = &choices()[self.wanted?];
        let saved = if choice.device.is_empty() {
            self.known_default
        } else {
            self.known.get("saved").copied()
        };
        [saved, self.known_default]
            .into_iter()
            .flatten()
            .flat_map(|name| choice.ways.iter().map(move |way| (name, *way)))
            .find(|(name, way)| !self.failed.contains(&((*name).to_owned(), *way)))
    }

    fn way_failed(&mut self) {
        let device = self.device.as_ref().unwrap();
        self.failed.insert((device.name.clone(), device.way));
    }

    fn next(&self, happening: Happening) -> Option<Self> {
        let mut world = self.clone();
        let mut waited = false;
        let event = match happening {
            Happening::Want(choice) => {
                if world.wanted == Some(choice) && world.opener.status().stage != Stage::Failed {
                    return None;
                }
                world.wanted = Some(choice);
                world.failed.clear();
                world.worked = false;
                Event::Wanted(Some(choices()[choice].clone()))
            }
            Happening::Stop => {
                world.wanted.take()?;
                world.worked = false;
                Event::Wanted(None)
            }
            Happening::Listed | Happening::NotListed => {
                world.looks = world.looks.checked_sub(1)?;
                let seen = std::mem::take(&mut world.seen);
                if happening == Happening::Listed {
                    (world.known, world.known_default) = seen.clone();
                    let known = world.known.clone();
                    world.failed.retain(|(name, _)| known.contains(&**name));
                }
                world.unread = happening == Happening::NotListed;
                Event::Listed((happening == Happening::Listed).then(|| listing(&seen)))
            }
            Happening::Appears(name) => {
                if !world.present.insert(name) {
                    return None;
                }
                world.default = world.default.or(Some(name));
                Event::DevicesChanged
            }
            Happening::Disappears(name) => {
                if !world.present.remove(name) {
                    return None;
                }
                if world.default == Some(name) {
                    world.default = world.present.first().copied();
                }
                Event::DevicesChanged
            }
            Happening::DefaultIs(name) => {
                if world.default == Some(name) || !world.present.contains(name) {
                    return None;
                }
                world.default = Some(name);
                Event::DevicesChanged
            }
            Happening::Opened => {
                let device = world.device.as_mut().filter(|device| !device.opened)?;
                device.opened = true;
                Event::Opened(FORMAT)
            }
            Happening::Sound => {
                let now = world.now;
                let device = world
                    .device
                    .as_mut()
                    .filter(|device| device.opened && device.heard.is_none())?;
                device.heard = Some(now);
                world.worked = !device.closing || world.worked;
                Event::Sound
            }
            Happening::Ended => {
                let device = world.device.clone()?;
                if !device.closing {
                    if device
                        .heard
                        .is_none_or(|heard| world.now.since(heard) < SETTLED_MS)
                    {
                        world.way_failed();
                    } else {
                        world.failed.clear();
                    }
                }
                world.device = None;
                Event::Ended(LOST)
            }
            Happening::ToNextWake => {
                world.now = world.opener.next_wake()?;
                waited = true;
                Event::Tick
            }
            Happening::Wait(milliseconds) => {
                let until = world.now.after(milliseconds);
                if world.opener.next_wake().is_some_and(|wake| wake <= until) {
                    return None;
                }
                world.now = until;
                Event::Tick
            }
        };
        if waited && world.device.as_ref().is_some_and(|device| !device.closing) {
            world.way_failed();
        }
        let waited_enough = waited && world.waiting;
        if waited_enough {
            world.failed.clear();
        }
        let effects = world.opener.on_event(world.now, event);
        world.carry_out(happening, effects);
        let decided = waited && !waited_enough && self.device.is_none()
            || matches!(happening, Happening::Listed | Happening::NotListed) && world.looks == 0;
        let idle = world.device.is_none() && world.wanted.is_some();
        world.waiting = idle
            && !waited_enough
            && !matches!(happening, Happening::Want(_))
            && (world.waiting || decided && world.next_attempt().is_none());
        world.check(happening);
        Some(world)
    }

    fn carry_out(&mut self, happening: Happening, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Look => {
                    self.looks += 1;
                    self.seen = (self.present.clone(), self.default);
                }
                Effect::Open { device, way } => {
                    assert!(self.wanted.is_some(), "opened although stopped");
                    assert!(self.device.is_none(), "two streams after {happening:?}");
                    assert_eq!(
                        Some((&*device.name, way)),
                        self.next_attempt(),
                        "after {happening:?}"
                    );
                    self.device = Some(Device {
                        name: device.name.to_string(),
                        way,
                        opened: false,
                        heard: None,
                        closing: false,
                    });
                }
                Effect::Close => {
                    let device = self.device.as_mut().expect("a stream to close");
                    assert!(!device.closing, "closed twice");
                    device.closing = true;
                }
                Effect::Abandon => {
                    assert!(self.device.take().expect("a stream to abandon").closing);
                }
                Effect::Failed => {
                    assert_eq!(self.next_attempt(), None, "gave up after {happening:?}");
                }
                Effect::Tried(_) | Effect::OnlyZeros(_) => {}
            }
        }
    }

    fn check(&self, happening: Happening) {
        let status = self.opener.status();
        assert!(self.looks <= 1);
        assert!(
            !self.worked || status.stage != Stage::Failed,
            "gave a lost microphone up after {happening:?}"
        );
        if self.wanted.is_some() && self.looks == 0 && !self.unread {
            assert_eq!(
                (&self.known, self.known_default),
                (&self.present, self.default),
                "an old list after {happening:?}"
            );
        }
        let open = self
            .device
            .as_ref()
            .filter(|device| device.heard.is_some() && !device.closing);
        assert_eq!(
            status.stage == Stage::Open,
            open.is_some(),
            "{status:?} after {happening:?}"
        );
        if self.wanted.is_none() {
            assert_eq!(status.stage, Stage::Off);
            assert!(self.device.as_ref().is_none_or(|device| device.closing));
        }
        assert_eq!(
            self.opener.released(),
            self.wanted.is_none() && self.device.is_none()
        );
        if self.wanted.is_some() && !matches!(status.stage, Stage::Open | Stage::Failed) {
            assert!(
                self.opener.next_wake().is_some(),
                "nothing goes on after {happening:?}"
            );
        }
        if let Some(open) = open
            && self.looks == 0
        {
            assert_eq!(
                self.next_attempt().map(|(name, _)| name),
                Some(&*open.name),
                "after {happening:?}"
            );
        }
        if self.device.is_none()
            && self.looks == 0
            && self.wanted.is_some()
            && status.stage != Stage::Failed
        {
            assert_eq!(self.next_attempt(), None, "waits after {happening:?}");
        }
    }

    fn key(&self) -> String {
        let mut text = format!("{self:?}");
        if let Some(from) = text.find("attempts: [")
            && let Some(length) = text[from..].find("] }, wanted")
        {
            text.replace_range(from..from + length, "");
        }
        let mut key = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(at) = rest.find("Time(") {
            let (before, number) = rest.split_at(at + 5);
            let end = number.find(')').unwrap();
            let time: i64 = number[..end].parse().unwrap();
            let relative = (time - self.now.0 as i64).max(-(SETTLED_MS as i64));
            key.push_str(before);
            key.push_str(&relative.to_string());
            rest = &number[end..];
        }
        key.push_str(rest);
        key
    }
}

fn explore(first: World, happenings: &[Happening]) {
    let mut known: HashMap<String, Option<(String, Happening)>> =
        HashMap::from([(first.key(), None)]);
    let mut queue = VecDeque::from([first]);
    let mut opened = 0;
    let mut failed = 0;
    while let Some(world) = queue.pop_front() {
        let from = world.key();
        for happening in happenings {
            let next = std::panic::catch_unwind(|| world.next(*happening)).unwrap_or_else(|_| {
                let mut path = vec![*happening];
                let mut at = from.clone();
                while let Some(Some((before, happened))) = known.get(&at) {
                    path.push(*happened);
                    at = before.clone();
                }
                path.reverse();
                panic!("broken by {path:?}")
            });
            let Some(next) = next else { continue };
            let key = next.key();
            if let Entry::Vacant(unknown) = known.entry(key) {
                opened += usize::from(next.opener.status().stage == Stage::Open);
                failed += usize::from(next.opener.status().stage == Stage::Failed);
                unknown.insert(Some((from.clone(), *happening)));
                queue.push_back(next);
                assert!(known.len() < LIMIT, "not every order was tried");
            }
        }
    }
    println!("{} states, {opened} open, {failed} failed", known.len());
    assert!(opened > 0 && failed > 0);
}

#[test]
fn one_microphone_in_every_order() {
    use Happening::{
        Appears, Disappears, Ended, Listed, NotListed, Opened, Sound, Stop, ToNextWake, Wait, Want,
    };
    explore(
        World::new(&["saved"]),
        &[
            Want(0),
            Want(1),
            Stop,
            Listed,
            NotListed,
            Appears("saved"),
            Disappears("saved"),
            Opened,
            Sound,
            Ended,
            ToNextWake,
            Wait(2_500),
        ],
    );
}

#[test]
fn a_saved_microphone_and_another_default_in_every_order() {
    use Happening::{
        Appears, DefaultIs, Disappears, Ended, Listed, Opened, Sound, ToNextWake, Want,
    };
    explore(
        World::new(&["saved", "windows"]),
        &[
            Want(0),
            Listed,
            Appears("saved"),
            Disappears("saved"),
            Appears("windows"),
            Disappears("windows"),
            DefaultIs("windows"),
            Opened,
            Sound,
            Ended,
            ToNextWake,
        ],
    );
}
