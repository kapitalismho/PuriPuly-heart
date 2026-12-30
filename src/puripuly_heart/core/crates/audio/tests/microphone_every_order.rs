use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write;
use std::sync::LazyLock;

use puripuly_audio::Format;
use puripuly_audio::microphone::opener::{
    CALL_MS, Call, DEAF_RETURNS, Effect, Event, Opener, PATIENCE_MS, RETRY_MS, RETURN_MS,
    SETTLED_MS, SOUND_MS, STALL_MS,
};
use puripuly_audio::microphone::{Choice, Ending, Endpoint, Listing, Stage, Step, Way};
use puripuly_base::Time;

const LIMIT: usize = 200_000;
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
    Works,
    StaysSilent,
    Hangs,
    Breaks,
    Ended,
    ProbeAnswers(bool),
    Frees,
    ToNextWake,
}

#[derive(Clone, Copy, Debug)]
struct Device {
    name: &'static str,
    way: Way,
    saved: bool,
    opened: bool,
    due: Time,
    heard: Option<Time>,
    heard_until: Time,
    hangs: bool,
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
    failed: BTreeSet<(&'static str, Way)>,
    refused: BTreeSet<(&'static str, Way)>,
    silent: BTreeSet<(&'static str, Way)>,
    returns: usize,
    returning: bool,
    deaf_returns: usize,
    stuck: BTreeSet<(&'static str, Way)>,
    probing: Option<((&'static str, Way), Time)>,
    asks_on: bool,
    patient_until: Option<Time>,
    waiting: Option<Time>,
    worked: bool,
    answers_at_once: bool,
}

static CHOICES: LazyLock<[Choice; 3]> = LazyLock::new(|| {
    [
        Choice::saved("Windows WASAPI", "saved"),
        Choice {
            ways: [Way::Wasapi, Way::Mme].into(),
            ..Choice::saved("Windows WASAPI", "saved")
        },
        Choice {
            ways: [Way::Wasapi].into(),
            ..Choice::saved("Windows WASAPI", "saved")
        },
    ]
});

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

fn call(name: &str, way: Way) -> Call {
    Call {
        device: name.into(),
        way,
    }
}

use Happening::{
    Appears, Breaks, DefaultIs, Disappears, Ended, Frees, Hangs, Listed, NotListed, Opened,
    ProbeAnswers, Sound, StaysSilent, Stop, ToNextWake, Want, Works,
};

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
            refused: BTreeSet::new(),
            silent: BTreeSet::new(),
            returns: 0,
            returning: false,
            deaf_returns: 0,
            stuck: BTreeSet::new(),
            probing: None,
            asks_on: false,
            patient_until: None,
            waiting: None,
            worked: false,
            answers_at_once: false,
        }
    }

    fn answering_at_once(self) -> Self {
        Self {
            answers_at_once: true,
            ..self
        }
    }

    fn saved(&self) -> Option<&'static str> {
        if CHOICES[self.wanted?].device.is_empty() {
            self.known_default
        } else {
            self.known.get("saved").copied()
        }
    }

    fn patient(&self) -> bool {
        self.patient_until.is_some_and(|until| self.now < until)
    }

    fn next_attempt(&self) -> Option<(&'static str, Way)> {
        let choice = &CHOICES[self.wanted?];
        let saved = self.saved();
        let default = self
            .known_default
            .filter(|_| saved.is_none() || !self.patient());
        [saved, default]
            .into_iter()
            .flatten()
            .flat_map(|name| choice.ways.iter().map(move |way| (name, *way)))
            .find(|call| {
                !self.failed.contains(call)
                    && !self.stuck.contains(call)
                    && self.probing.is_none_or(|(probed, _)| probed != *call)
            })
    }

    fn on_fallback(&self) -> bool {
        self.saved().is_some_and(|saved| {
            self.device.as_ref().is_some_and(|device| {
                device.heard.is_some() && !device.closing && device.name != saved
            })
        })
    }

    fn nothing_happens_on_the_fallback(&self) -> bool {
        self.on_fallback()
            && self.probing.is_none()
            && self.device.as_ref().is_some_and(|device| {
                !device.hangs
                    && device
                        .heard
                        .is_some_and(|heard| self.now.since(heard) >= SETTLED_MS)
            })
    }

    fn stays_on_the_fallback(&self) -> bool {
        self.nothing_happens_on_the_fallback()
            && self
                .device
                .and_then(|device| device.heard)
                .is_some_and(|heard| self.now.since(heard) >= RETURN_MS[RETURN_MS.len() - 1])
    }

    fn way_refused(&mut self) {
        let device = self.device.unwrap();
        let call = (device.name, device.way);
        self.refused.insert(call);
        self.failed.insert(call);
    }

    fn way_unheard(&mut self) {
        let device = self.device.unwrap();
        let call = (device.name, device.way);
        if device.opened {
            self.silent.insert(call);
        }
        self.failed.insert(call);
        self.deaf_returns += usize::from(std::mem::take(&mut self.returning));
    }

    fn call_came_back(&mut self, call: (&'static str, Way)) {
        if self.failed.contains(&call) && !self.silent.contains(&call) {
            self.refused.insert(call);
        }
    }

    fn left(&mut self) {
        let settled = self.device.as_ref().is_some_and(|device| {
            device.saved
                && device
                    .heard
                    .is_some_and(|heard| self.now.since(heard) >= SETTLED_MS)
        });
        if settled {
            self.returns = 0;
            self.deaf_returns = 0;
        }
    }

    fn lost(&mut self) {
        self.left();
        self.returning = false;
        let device = self.device.unwrap();
        let settled = device
            .heard
            .is_some_and(|heard| self.now.since(heard) >= SETTLED_MS);
        if settled {
            self.forget();
        } else {
            self.way_refused();
        }
        if device.heard.is_some() && device.saved && (settled || self.patient_until.is_none()) {
            self.patient_until = Some(self.now.after(PATIENCE_MS));
        }
    }

    fn forget(&mut self) {
        self.failed.clear();
        self.refused.clear();
        self.silent.clear();
    }

    fn next(&self, happening: Happening) -> Option<Self> {
        let mut world = self.clone();
        world.advance(happening)?;
        Some(world)
    }

    fn advance(&mut self, happening: Happening) -> Option<()> {
        match happening {
            Happening::Works => {
                self.step(Happening::Opened)?;
                self.step(Happening::Sound)?;
            }
            Happening::StaysSilent => {
                self.step(Happening::Opened)?;
                self.step(Happening::ToNextWake)?;
            }
            _ => self.step(happening)?,
        }
        if happening == Happening::ToNextWake {
            for _ in 0..RETURN_MS[RETURN_MS.len() - 1] / STALL_MS {
                if !self.nothing_happens_on_the_fallback() {
                    break;
                }
                self.step(happening)?;
            }
        }
        while self.answers_at_once && self.looks > 0 {
            self.step(Happening::Listed)?;
        }
        Some(())
    }

    fn step(&mut self, happening: Happening) -> Option<()> {
        let world = self;
        world.asks_on = false;
        let mut waited = false;
        let event = match happening {
            Happening::Want(choice) => {
                if world.wanted == Some(choice) && world.opener.status().stage != Stage::Failed {
                    return None;
                }
                world.wanted = Some(choice);
                world.forget();
                world.patient_until = None;
                world.worked = false;
                world.returns = 0;
                world.returning = false;
                world.deaf_returns = 0;
                Event::Wanted(Some(CHOICES[choice].clone()))
            }
            Happening::Stop => {
                world.wanted.take()?;
                world.worked = false;
                Event::Wanted(None)
            }
            Happening::Listed | Happening::NotListed => {
                world.looks = world.looks.checked_sub(1)?;
                let seen = std::mem::take(&mut world.seen);
                world.unread = happening == Happening::NotListed;
                Event::Listed((happening == Happening::Listed).then(|| {
                    let listing = listing(&seen);
                    if (&world.known, world.known_default) != (&seen.0, seen.1) {
                        world.deaf_returns = 0;
                    }
                    (world.known, world.known_default) = seen;
                    let known = &world.known;
                    world.failed.retain(|(name, _)| known.contains(name));
                    world.refused.retain(|(name, _)| known.contains(name));
                    world.silent.retain(|(name, _)| known.contains(name));
                    world.stuck.retain(|(name, _)| known.contains(name));
                    world.probing = world.probing.filter(|((name, _), _)| known.contains(name));
                    listing
                }))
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
                let now = world.now;
                let device = world.device.as_mut().filter(|device| !device.opened)?;
                device.opened = true;
                device.due = now.after(SOUND_MS);
                Event::Opened(FORMAT)
            }
            Happening::Sound => {
                let now = world.now;
                let device = world
                    .device
                    .as_mut()
                    .filter(|device| device.opened && device.heard.is_none())?;
                device.heard = Some(now);
                device.heard_until = now;
                world.returning &= device.closing;
                world.worked = !device.closing || world.worked;
                Event::Sound
            }
            Happening::Works | Happening::StaysSilent => unreachable!("two happenings"),
            Happening::Hangs => {
                let device = world.device.as_mut()?;
                if device.heard.is_none() || device.closing || device.hangs {
                    return None;
                }
                device.hangs = true;
                return Some(());
            }
            Happening::Breaks => {
                if !world.device.as_ref()?.opened || world.device.as_ref()?.closing {
                    return None;
                }
                world.lost();
                Event::Broke(LOST)
            }
            Happening::Ended => {
                let device = world.device?;
                if device.closing {
                    world.call_came_back((device.name, device.way));
                } else {
                    world.lost();
                }
                world.device = None;
                Event::Ended(LOST)
            }
            Happening::ProbeAnswers(works) => {
                let ((name, way), _) = world.probing.take()?;
                world.asks_on = true;
                if works && world.on_fallback() && world.saved() == Some(name) {
                    world.failed.remove(&(name, way));
                    world.refused.remove(&(name, way));
                    world.silent.remove(&(name, way));
                    world.returns = (world.returns + 1).min(RETURN_MS.len() - 1);
                    world.returning = true;
                } else if world.on_fallback() && world.saved() == Some(name) {
                    world.failed.insert((name, way));
                    world.refused.insert((name, way));
                    world.silent.remove(&(name, way));
                }
                world.waiting = world.waiting.filter(|_| world.next_attempt().is_none());
                let call = call(name, way);
                Event::Returned { call, works }
            }
            Happening::Frees => {
                let (name, way) = world.stuck.pop_first()?;
                world.call_came_back((name, way));
                world.waiting = world.waiting.filter(|_| world.next_attempt().is_none());
                let call = call(name, way);
                Event::Returned { call, works: false }
            }
            Happening::ToNextWake => {
                world.now = world.opener.next_wake()?;
                waited = true;
                if let Some((call, _)) = world.probing.take_if(|(_, until)| *until <= world.now) {
                    world.stuck.insert(call);
                    world.asks_on = true;
                }
                if let Some(device) = world.device.as_mut()
                    && device.heard.is_some()
                    && !device.hangs
                    && !device.closing
                {
                    device.heard_until = world.now;
                    let effects = world
                        .opener
                        .on_event(world.now, Event::HeardUntil(world.now));
                    assert!(
                        effects
                            .iter()
                            .all(|effect| matches!(effect, Effect::Probe { .. }))
                    );
                    world.carry_out(happening, effects);
                }
                Event::Tick
            }
        };
        let live = world.device.filter(|device| waited && !device.closing);
        if live.is_some_and(|device| device.heard.is_none() && device.due <= world.now) {
            world.way_unheard();
        }
        if live.is_some_and(|device| {
            device.heard.is_some() && world.now.since(device.heard_until) >= STALL_MS
        }) {
            world.lost();
        }
        let waited_enough = waited && world.waiting.is_some_and(|until| until <= world.now);
        if waited_enough {
            world.forget();
        }
        if waited_enough || matches!(happening, Happening::Want(_) | Happening::Stop) {
            world.waiting = None;
        }
        let effects = world.opener.on_event(world.now, event);
        world.carry_out(happening, effects);
        if waited
            && world
                .opener
                .next_wake()
                .is_some_and(|wake| wake <= world.now)
        {
            panic!("time stands still");
        }
        world.asks_on = false;
        world.check(happening);
        Some(())
    }

    fn carry_out(&mut self, happening: Happening, effects: Vec<Effect>) {
        for effect in effects {
            match effect {
                Effect::Look => {
                    self.looks += 1;
                    self.seen = (self.present.clone(), self.default);
                }
                Effect::Open { device, way } => {
                    self.waiting = None;
                    assert!(self.wanted.is_some(), "opened although stopped");
                    assert!(self.device.is_none(), "two streams after {happening:?}");
                    let next = self.next_attempt();
                    assert_eq!(Some((&*device.name, way)), next, "after {happening:?}");
                    let (name, way) = next.unwrap();
                    self.device = Some(Device {
                        saved: self.saved() == Some(name),
                        name,
                        way,
                        opened: false,
                        due: self.now.after(CALL_MS),
                        heard: None,
                        heard_until: self.now,
                        hangs: false,
                        closing: false,
                    });
                }
                Effect::Forget(call) => {
                    let gone = |name: &&str| call.device != (*name).into();
                    assert!(self.known.iter().all(gone), "forgot {call:?}");
                }
                Effect::Close => {
                    self.left();
                    self.returning &= happening == Happening::ProbeAnswers(true);
                    let device = self.device.as_mut().expect("a stream to close");
                    assert!(!device.closing, "closed twice");
                    device.closing = true;
                }
                Effect::Abandon => {
                    let device = self.device.take().expect("a stream to abandon");
                    assert!(device.closing);
                    self.stuck.insert((device.name, device.way));
                }
                Effect::Probe { device, way } => {
                    assert!(self.on_fallback(), "asked in vain after {happening:?}");
                    let saved = self.saved();
                    assert_eq!(saved, Some(&*device.name));
                    let call = (saved.unwrap(), way);
                    let heard = self
                        .device
                        .as_ref()
                        .and_then(|device| device.heard)
                        .unwrap();
                    let pause = if self.silent.contains(&call) {
                        RETURN_MS[RETURN_MS.len() - 1]
                    } else {
                        assert!(self.refused.contains(&call));
                        if self.asks_on {
                            0
                        } else {
                            RETURN_MS[self.returns]
                        }
                    };
                    assert!(self.now.since(heard) >= pause, "asked too soon");
                    assert!(self.deaf_returns < DEAF_RETURNS, "asked once too often");
                    assert!(!self.stuck.contains(&call));
                    assert!(self.probing.is_none(), "asked twice at once");
                    self.probing = Some((call, self.now.after(CALL_MS)));
                }
                Effect::NothingOpened { more } => {
                    assert_eq!(self.next_attempt(), None, "gave up after {happening:?}");
                    assert_eq!(more, self.patient());
                    let retry = self.now.after(RETRY_MS);
                    self.waiting = Some(if more {
                        self.patient_until.map_or(retry, |until| until.min(retry))
                    } else {
                        retry
                    });
                }
                Effect::Stalled => {}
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
        if let Some(device) = self.device.as_ref().filter(|device| !device.closing) {
            assert!(
                device.heard.is_none() || self.now.since(device.heard_until) < STALL_MS,
                "a hanging stream stays after {happening:?}"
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
                Some(open.name),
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

    fn goes_well(&self) -> Self {
        let mut world = self.clone();
        for _ in 0..200 {
            if world.opener.status().stage == Stage::Failed {
                break;
            }
            if world.device.as_ref().is_some_and(|device| {
                device.heard.is_some() && !device.closing && !world.on_fallback()
            }) && world.looks == 0
            {
                break;
            }
            let answered = [
                Happening::Frees,
                Happening::Listed,
                Happening::ProbeAnswers(true),
                Happening::Opened,
                Happening::Sound,
            ]
            .into_iter()
            .any(|happening| world.advance(happening).is_some());
            if answered {
                continue;
            }
            if world.device.is_some_and(|device| device.closing) {
                world.advance(Happening::Ended).unwrap();
                continue;
            }
            let before = world.stays_on_the_fallback().then(|| world.key());
            world.advance(Happening::ToNextWake).unwrap();
            if before.is_some_and(|before| before == world.key()) {
                break;
            }
        }
        world
    }

    fn comes_back(&self) {
        if self.wanted.is_none()
            || self.present.is_empty()
            || self.opener.status().stage == Stage::Failed
        {
            return;
        }
        let end = self.goes_well();
        if end.opener.status().stage == Stage::Failed {
            return;
        }
        assert_eq!(end.opener.status().stage, Stage::Open, "never came back");
        if end.on_fallback() {
            assert_eq!(
                end.deaf_returns, DEAF_RETURNS,
                "stayed on another microphone"
            );
        }
    }

    fn key(&self) -> String {
        let text = format!("{self:?}");
        let attempts = format!(
            ", attempts: {:?} }}, wanted: ",
            self.opener.status().attempts
        );
        let (before, after) = text.split_once(&attempts).unwrap();
        let parts = [before, after].map(|part| {
            let times = part.match_indices("Time(");
            (
                part,
                Vec::from_iter(times.map(|(at, name)| at + name.len())),
            )
        });
        let follows =
            |part: &str, at: usize, name: &str| part.as_bytes()[..at].ends_with(name.as_bytes());
        let heard = parts.iter().any(|(part, times)| {
            times
                .iter()
                .any(|at| follows(part, *at, "heard: Some(Time("))
        });
        assert_eq!(
            heard,
            self.device.is_some_and(|device| device.heard.is_some())
        );
        let mut key = String::with_capacity(before.len() + after.len());
        for (part, times) in parts {
            let mut copied = 0;
            for at in times {
                let end = at + part[at..].find(')').unwrap();
                let past = heard
                    && ["asked: Time(", "opened: Some((Time(", "due: Time("]
                        .iter()
                        .any(|name| follows(part, at, name));
                let relative = if past {
                    0
                } else {
                    let oldest = if follows(part, at, "patient_until: Some(Time(") {
                        0
                    } else if !self.silent.is_empty() && follows(part, at, "heard: Some(Time(") {
                        -(RETURN_MS[RETURN_MS.len() - 1] as i64)
                    } else {
                        -(SETTLED_MS as i64)
                    };
                    let time: i64 = part[at..end].parse().unwrap();
                    (time - self.now.0 as i64).max(oldest)
                };
                key.push_str(&part[copied..at]);
                write!(key, "{relative}").unwrap();
                copied = end;
            }
            key.push_str(&part[copied..]);
        }
        key
    }
}

fn explore(first: World, happenings: &[Happening]) {
    let mut known = BTreeMap::from([(first.key(), 0)]);
    let mut reached: Vec<Option<(usize, Happening)>> = vec![None];
    let mut queue = VecDeque::from([(0, first)]);
    let mut opened = 0;
    let mut failed = 0;
    while let Some((from, world)) = queue.pop_front() {
        let broken = |reached: &[Option<(usize, Happening)>], last| {
            let mut path = Vec::from_iter(last);
            let mut at = from;
            while let Some((before, happened)) = reached[at] {
                path.push(happened);
                at = before;
            }
            path.reverse();
            panic!("broken by {path:?}")
        };
        if std::panic::catch_unwind(|| world.comes_back()).is_err() {
            broken(&reached, None);
        }
        for happening in happenings {
            let Ok(next) = std::panic::catch_unwind(|| world.next(*happening)) else {
                broken(&reached, Some(*happening))
            };
            let Some(next) = next else { continue };
            if let Entry::Vacant(unknown) = known.entry(next.key()) {
                opened += usize::from(next.opener.status().stage == Stage::Open);
                failed += usize::from(next.opener.status().stage == Stage::Failed);
                unknown.insert(reached.len());
                queue.push_back((reached.len(), next));
                reached.push(Some((from, *happening)));
                assert!(known.len() < LIMIT, "not every order was tried");
            }
        }
    }
    println!("{} states, {opened} open, {failed} failed", known.len());
    assert!(opened > 0 && failed > 0);
}

#[test]
fn one_microphone_in_every_order() {
    explore(
        World::new(&["saved"]),
        &[
            Want(0),
            Stop,
            Listed,
            NotListed,
            Opened,
            Sound,
            Hangs,
            Breaks,
            Ended,
            Frees,
            ToNextWake,
        ],
    );
}

#[test]
fn a_saved_microphone_and_another_default_in_every_order() {
    explore(
        World::new(&["saved", "windows"]).answering_at_once(),
        &[
            Want(1),
            Appears("saved"),
            Disappears("saved"),
            DefaultIs("saved"),
            DefaultIs("windows"),
            Works,
            Ended,
            ToNextWake,
        ],
    );
}

#[test]
fn a_saved_microphone_refuses_and_comes_back_in_every_order() {
    explore(
        World::new(&["saved", "windows"]).answering_at_once(),
        &[
            Want(1),
            Works,
            Ended,
            ProbeAnswers(true),
            ProbeAnswers(false),
            ToNextWake,
        ],
    );
}

#[test]
fn a_saved_microphone_hangs_or_stays_silent_and_comes_back_in_every_order() {
    explore(
        World::new(&["saved", "windows"]).answering_at_once(),
        &[
            Want(2),
            Appears("saved"),
            Disappears("saved"),
            Works,
            StaysSilent,
            Ended,
            Frees,
            ProbeAnswers(true),
            ProbeAnswers(false),
            ToNextWake,
        ],
    );
}
