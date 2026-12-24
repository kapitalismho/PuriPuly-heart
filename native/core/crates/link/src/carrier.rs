use std::collections::VecDeque;

use puripuly_base::Time;

use crate::helper::{Command, Event as Said, Reason};
use crate::wire::{Handshake, Key, LONGEST_FRAME, Secret};

const MOST_PENDING: usize = 16;
const MOST_LINKS: usize = 8;
const HANDOFF_MS: u64 = 1_000;
const STARTUP_MS: u64 = 22_000;
const STOP_MS: u64 = 2_000;
const FAREWELL_MS: u64 = 500;
const RETRY_MS: [u64; 3] = [1_000, 2_000, 4_000];
const REBIND_MS: u64 = 1_000;
const STABLE_MS: u64 = 15_000;

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Event {
    Said(Option<Said>),
    Ended,
    NotStarted,
    GrantFailed(u64),
    Rebind,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Do {
    Start { new_key: bool },
    Tell(Command),
    Grant(u64),
    Revoke(u64),
    Kill,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Heard {
    Identified(Key),
    Connected(Key, Box<Handshake>),
    Disconnected(Key),
    Frame(Key, Vec<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Failure {
    Cutoff,
    Rebind,
    Denied,
    Broken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Progress {
    Started,
    Identified,
    Bootstrapped,
    Listening(Time),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stage {
    Off,
    Running { since: Time, progress: Progress },
    Failing { why: Failure, stable: bool },
    Pausing(Time),
    Farewell(Time),
    Leaving(Time),
    Dying,
    GivenUp,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Link {
    number: u64,
    key: Key,
    pending: VecDeque<(Time, bool)>,
    grant: Option<u64>,
    spent: Option<u64>,
    retained: bool,
    dropped: Option<Time>,
}

impl Link {
    fn owes(&self) -> bool {
        self.pending.iter().any(|(_, sensitive)| *sensitive)
    }

    fn take_grants(&mut self) -> impl Iterator<Item = Do> + use<> {
        let grants = [self.spent.take(), self.grant.take()];
        grants.into_iter().flatten().map(Do::Revoke)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Carrier {
    stage: Stage,
    topic: Option<Secret>,
    key: Option<Key>,
    links: Vec<Link>,
    grants: u64,
    failures: usize,
    does: Vec<Do>,
    heard: VecDeque<Heard>,
}

impl Carrier {
    pub fn new() -> Self {
        Self {
            stage: Stage::Off,
            topic: None,
            key: None,
            links: Vec::new(),
            grants: 0,
            failures: 0,
            does: Vec::new(),
            heard: VecDeque::new(),
        }
    }

    pub fn take(&mut self) -> Vec<Do> {
        std::mem::take(&mut self.does)
    }

    pub fn next_heard(&mut self) -> Option<Heard> {
        self.heard.pop_front()
    }

    pub fn off(&self) -> bool {
        self.stage == Stage::Off
    }

    pub fn gave_up(&self) -> bool {
        self.stage == Stage::GivenUp
    }

    pub fn links(&self) -> impl Iterator<Item = Key> {
        self.links
            .iter()
            .filter(|link| link.dropped.is_none())
            .map(|link| link.key)
    }

    pub fn next_wake(&self) -> Option<Time> {
        let stage = match self.stage {
            Stage::Running {
                progress: Progress::Listening(_),
                ..
            } => None,
            Stage::Running { since, .. } => Some(since.after(STARTUP_MS)),
            Stage::Pausing(until) | Stage::Farewell(until) | Stage::Leaving(until) => Some(until),
            Stage::Off | Stage::Failing { .. } | Stage::Dying | Stage::GivenUp => None,
        };
        let running = matches!(self.stage, Stage::Running { .. });
        let waits = self.links.iter().filter(|_| running).filter_map(|link| {
            let pending = link.pending.front().map(|(since, _)| *since);
            Some(link.dropped.or(pending)?.after(HANDOFF_MS))
        });
        waits.chain(stage).min()
    }

    pub fn start(&mut self, now: Time) {
        match self.stage {
            Stage::Off => {
                self.key = None;
                self.failures = 0;
                self.launch(now, true);
            }
            Stage::GivenUp => self.try_again(now),
            _ => {}
        }
    }

    fn try_again(&mut self, now: Time) {
        self.failures = 0;
        self.launch(now, false);
    }

    fn launch(&mut self, now: Time, new_key: bool) {
        self.stage = Stage::Running {
            since: now,
            progress: Progress::Started,
        };
        self.does.push(Do::Start { new_key });
    }

    pub fn stop(&mut self, now: Time) {
        self.cut_off(now, false);
        self.set_topic(now, None);
        match self.stage {
            Stage::Running { .. } => {
                self.stage = Stage::Farewell(now.after(FAREWELL_MS));
                self.leave_when_told(now);
            }
            Stage::Failing { .. } => self.stage = Stage::Dying,
            Stage::Pausing(_) | Stage::GivenUp => self.stage = Stage::Off,
            Stage::Off | Stage::Farewell(_) | Stage::Leaving(_) | Stage::Dying => {}
        }
    }

    fn leave_when_told(&mut self, now: Time) {
        let Stage::Farewell(until) = self.stage else {
            return;
        };
        let told = self.links.iter().all(|link| link.pending.is_empty());
        if told {
            self.stage = Stage::Leaving(now.after(STOP_MS));
            self.disconnect_all();
            self.does.push(Do::Tell(Command::Stop));
        } else if now >= until {
            self.stage = Stage::Dying;
            self.disconnect_all();
            self.does.push(Do::Kill);
        }
    }

    fn running(&self) -> bool {
        matches!(self.stage, Stage::Running { .. })
    }

    fn fail(&mut self, now: Time, why: Failure) {
        let Stage::Running { progress, .. } = self.stage else {
            if let Stage::Farewell(_) = self.stage {
                self.stage = Stage::Dying;
                self.disconnect_all();
                self.does.push(Do::Kill);
            }
            return;
        };
        let stable =
            matches!(progress, Progress::Listening(since) if now.since(since) >= STABLE_MS);
        self.stage = Stage::Failing { why, stable };
        self.does.push(Do::Kill);
        self.disconnect_all();
    }

    fn disconnect_all(&mut self) {
        for mut link in std::mem::take(&mut self.links) {
            self.does.extend(link.take_grants());
            if link.dropped.is_none() {
                self.heard.push_back(Heard::Disconnected(link.key));
            }
        }
    }

    pub fn set_topic(&mut self, now: Time, topic: Option<Secret>) {
        if topic == self.topic {
            return;
        }
        self.topic = topic;
        self.cut_off(now, true);
        for link in &mut self.links {
            link.retained = false;
        }
        if matches!(self.stage, Stage::Running { progress, .. } if progress != Progress::Started) {
            self.does.push(Do::Tell(Command::Topic(topic)));
        }
    }

    pub fn cut_off(&mut self, now: Time, same_room: bool) {
        for link in &mut self.links {
            if !same_room {
                self.does.extend(link.take_grants());
            } else if let Some(grant) = link.grant.take() {
                self.does.extend(link.spent.replace(grant).map(Do::Revoke));
            }
        }
        if self.links.iter().any(Link::owes) {
            self.fail(now, Failure::Cutoff);
        }
    }

    pub fn revoke(&mut self, now: Time, key: Key) {
        let Some(link) = self.active(key) else {
            return;
        };
        let (owes, grants) = (link.owes(), link.take_grants());
        self.does.extend(grants);
        if owes {
            self.drop(now, key);
        }
    }

    pub fn retain(&mut self, key: Key, retained: bool) {
        if let Some(link) = self.active(key).filter(|link| link.retained != retained) {
            link.retained = retained;
            let retain = Command::Retain {
                link: link.number,
                current: retained,
            };
            self.does.push(Do::Tell(retain));
        }
    }

    pub fn send(&mut self, now: Time, key: Key, body: Vec<u8>, sensitive: bool) {
        let topic = self.topic.is_some();
        let grants = self.grants + 1;
        let Some(link) = self.active(key) else {
            return;
        };
        if sensitive && !topic || body.len() > LONGEST_FRAME || link.pending.len() >= MOST_PENDING {
            return self.drop(now, key);
        }
        let grants_now = sensitive && link.grant.is_none();
        if grants_now {
            link.grant = Some(grants);
        }
        link.pending.push_back((now, sensitive));
        let send = Command::Send {
            link: link.number,
            grant: link.grant.filter(|_| sensitive),
            body,
        };
        if grants_now {
            self.grants = grants;
            self.does.push(Do::Grant(grants));
        }
        self.does.push(Do::Tell(send));
    }

    fn active(&mut self, key: Key) -> Option<&mut Link> {
        self.links
            .iter_mut()
            .find(|link| link.key == key && link.dropped.is_none())
    }

    fn drop(&mut self, now: Time, key: Key) {
        let Some(link) = self.active(key) else {
            return;
        };
        link.dropped = Some(now);
        let (grants, number) = (link.take_grants(), link.number);
        self.does.extend(grants);
        self.does.push(Do::Tell(Command::Drop { link: number }));
        self.heard.push_back(Heard::Disconnected(key));
    }

    pub fn on_event(&mut self, now: Time, event: Event) {
        match event {
            Event::Said(said) => {
                let known = said.is_some_and(|said| self.said(now, said));
                if !known {
                    self.fail(now, Failure::Broken);
                }
            }
            Event::Ended => self.ended(now),
            Event::NotStarted => {
                self.disconnect_all();
                self.stage = match self.stage {
                    Stage::Running { .. } | Stage::Failing { .. } => Stage::GivenUp,
                    _ => Stage::Off,
                };
            }
            Event::GrantFailed(grant) => {
                let link = self.links.iter().find(|link| link.grant == Some(grant));
                if let Some(key) = link.map(|link| link.key) {
                    self.drop(now, key);
                }
            }
            Event::Rebind => {
                if self.stage == Stage::GivenUp {
                    self.try_again(now);
                } else if self.running() {
                    self.fail(now, Failure::Rebind);
                }
            }
        }
    }

    fn ended(&mut self, now: Time) {
        self.fail(now, Failure::Broken);
        self.does.clear();
        self.stage = match self.stage {
            Stage::Failing {
                why: Failure::Denied,
                ..
            } => Stage::GivenUp,
            Stage::Failing {
                why: Failure::Cutoff,
                ..
            } => return self.launch(now, false),
            Stage::Failing { why, stable } => {
                if stable {
                    self.failures = 0;
                }
                if why == Failure::Rebind {
                    Stage::Pausing(now.after(REBIND_MS))
                } else if let Some(pause) = RETRY_MS.get(self.failures) {
                    self.failures += 1;
                    Stage::Pausing(now.after(*pause))
                } else {
                    Stage::GivenUp
                }
            }
            _ => Stage::Off,
        };
    }

    fn said(&mut self, now: Time, said: Said) -> bool {
        let Stage::Running { since, progress } = self.stage else {
            if let Said::Sent { link } = said
                && let Some(link) = self.links.iter_mut().find(|known| known.number == link)
            {
                link.pending.pop_front();
                self.leave_when_told(now);
            }
            return true;
        };
        let next = match (&said, progress) {
            (Said::Failed(reason), _) => {
                let why = if *reason == Reason::AccessDenied {
                    Failure::Denied
                } else {
                    Failure::Broken
                };
                self.fail(now, why);
                return true;
            }
            (Said::Identity(key), Progress::Started) => {
                if self.key.is_some_and(|known| known != *key) {
                    return false;
                }
                self.key = Some(*key);
                self.does.push(Do::Tell(Command::Topic(self.topic)));
                self.heard.push_back(Heard::Identified(*key));
                Some(Progress::Identified)
            }
            (Said::Bootstrapped, Progress::Identified) => Some(Progress::Bootstrapped),
            (Said::Listening, Progress::Bootstrapped) => Some(Progress::Listening(now)),
            (_, Progress::Listening(_)) => None,
            _ => return false,
        };
        if let Some(progress) = next {
            self.stage = Stage::Running { since, progress };
            return true;
        }
        self.linked(said)
    }

    fn linked(&mut self, said: Said) -> bool {
        let known = |number: u64| self.links.iter().position(|link| link.number == number);
        match said {
            Said::Connected {
                link,
                key,
                handshake,
            } => {
                let doubled = self.links.iter().any(|other| other.key == key);
                if known(link).is_some()
                    || doubled
                    || self.links.len() >= MOST_LINKS
                    || self.key == Some(key)
                {
                    return false;
                }
                self.links.push(Link {
                    number: link,
                    key,
                    pending: VecDeque::new(),
                    grant: None,
                    spent: None,
                    retained: false,
                    dropped: None,
                });
                self.heard.push_back(Heard::Connected(key, handshake));
                true
            }
            Said::Sent { link } => {
                known(link).is_some_and(|index| self.links[index].pending.pop_front().is_some())
            }
            Said::Frame { link, body } => {
                let Some(index) = known(link) else {
                    return false;
                };
                let link = &mut self.links[index];
                self.does.extend(link.spent.take().map(Do::Revoke));
                if link.dropped.is_none() && self.topic.is_some() {
                    self.heard.push_back(Heard::Frame(link.key, body));
                }
                true
            }
            Said::Disconnected { link } => {
                let Some(index) = known(link) else {
                    return false;
                };
                let mut link = self.links.remove(index);
                self.does.extend(link.take_grants());
                if link.dropped.is_none() {
                    self.heard.push_back(Heard::Disconnected(link.key));
                }
                true
            }
            _ => false,
        }
    }

    pub fn tick(&mut self, now: Time) {
        match self.stage {
            Stage::Running { since, progress } => {
                let slow =
                    !matches!(progress, Progress::Listening(_)) && now >= since.after(STARTUP_MS);
                let overdue = |since: Time| now >= since.after(HANDOFF_MS);
                if slow
                    || self
                        .links
                        .iter()
                        .any(|link| link.dropped.is_some_and(overdue))
                {
                    return self.fail(now, Failure::Broken);
                }
                let waiting =
                    |link: &&Link| link.pending.front().is_some_and(|(at, _)| overdue(*at));
                let stuck: Vec<Key> = self
                    .links
                    .iter()
                    .filter(|link| link.dropped.is_none())
                    .filter(waiting)
                    .map(|link| link.key)
                    .collect();
                for key in stuck {
                    self.drop(now, key);
                }
            }
            Stage::Pausing(until) if now >= until => self.launch(now, false),
            Stage::Farewell(_) => self.leave_when_told(now),
            Stage::Leaving(until) if now >= until => {
                self.stage = Stage::Dying;
                self.does.push(Do::Kill);
            }
            _ => {}
        }
    }
}
