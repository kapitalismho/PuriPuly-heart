use std::collections::BTreeSet;

use puripuly_base::Time;

use super::choice::{Choice, Way};
use super::listing::{Found, Listing};
use crate::{DeviceId, Format};

pub const LOOK_MS: u64 = 5_000;
pub const CALL_MS: u64 = 5_000;
pub const SOUND_MS: u64 = 3_000;
pub const RELEASE_MS: u64 = 800;
pub const SETTLED_MS: u64 = 5_000;
pub const RETRY_MS: u64 = 2_000;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Wanted(Option<Choice>),
    DevicesChanged,
    Listed(Option<Listing>),
    Opened(Format),
    Sound,
    OnlyZeros(bool),
    Ended(Ending),
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ending {
    pub step: Step,
    pub code: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Find,
    Format,
    Open,
    Start,
    Read,
    Stalled,
    Closed,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Look,
    Open { device: Found, way: Way },
    Close,
    Abandon,
    Tried(Attempt),
    OnlyZeros(bool),
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Attempt {
    pub device: Found,
    pub way: Way,
    pub format: Option<Format>,
    pub outcome: Outcome,
    pub after_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    Sound,
    Refused(Ending),
    Silent,
    Stuck,
    SoonLost(Ending),
    Gone,
    Dismissed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stage {
    #[default]
    Off,
    Opening,
    Open,
    Lost,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub stage: Stage,
    pub device: Option<Found>,
    pub way: Option<Way>,
    pub format: Option<Format>,
    pub fallback: bool,
    pub only_zeros: bool,
    pub attempts: Vec<Attempt>,
}

#[derive(Clone, Debug, PartialEq)]
struct Stream {
    device: Found,
    way: Way,
    asked: Time,
    opened: Option<(Time, Format)>,
    heard: Option<Time>,
    only_zeros: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Off,
    Looking { until: Time },
    Streaming(Stream),
    Closing { until: Time },
    Waiting { until: Time },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    Idle,
    Asked,
    Outdated,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Opener {
    wanted: Option<Choice>,
    phase: Phase,
    look: Look,
    listing: Listing,
    tried: BTreeSet<(DeviceId, Way)>,
    worked: bool,
    attempts: Vec<Attempt>,
}

impl Default for Opener {
    fn default() -> Self {
        Self {
            wanted: None,
            phase: Phase::Off,
            look: Look::Idle,
            listing: Listing::default(),
            tried: BTreeSet::new(),
            worked: false,
            attempts: Vec::new(),
        }
    }
}

impl Opener {
    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Wanted(choice) => self.want(now, choice, &mut effects),
            Event::DevicesChanged => self.look(&mut effects),
            Event::Listed(listing) => self.listed(now, listing, &mut effects),
            Event::Opened(format) => {
                if let Phase::Streaming(stream) = &mut self.phase {
                    stream.opened = Some((now, format));
                }
            }
            Event::Sound => self.sound(now, &mut effects),
            Event::OnlyZeros(only) => {
                if let Phase::Streaming(stream) = &mut self.phase
                    && stream.only_zeros != only
                {
                    stream.only_zeros = only;
                    effects.push(Effect::OnlyZeros(only));
                }
            }
            Event::Ended(ending) => self.ended(now, ending, &mut effects),
            Event::Tick => {}
        }
        self.pass_time(now, &mut effects);
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        match &self.phase {
            Phase::Off | Phase::Failed => None,
            Phase::Looking { until } | Phase::Closing { until } | Phase::Waiting { until } => {
                Some(*until)
            }
            Phase::Streaming(stream) => stream.deadline(),
        }
    }

    pub fn released(&self) -> bool {
        self.phase == Phase::Off
    }

    pub fn status(&self) -> Status {
        let stream = match &self.phase {
            Phase::Streaming(stream) => Some(stream),
            _ => None,
        };
        let open = stream.is_some_and(|stream| stream.heard.is_some());
        Status {
            stage: match self.phase {
                Phase::Failed => Stage::Failed,
                _ if self.wanted.is_none() => Stage::Off,
                _ if open => Stage::Open,
                _ if self.worked => Stage::Lost,
                _ => Stage::Opening,
            },
            device: stream.map(|stream| stream.device.clone()),
            way: stream.map(|stream| stream.way),
            format: stream.and_then(|stream| stream.opened.map(|(_, format)| format)),
            fallback: stream.is_some_and(|stream| self.falls_back(&stream.device)),
            only_zeros: stream.is_some_and(|stream| stream.only_zeros),
            attempts: self.attempts.clone(),
        }
    }

    fn want(&mut self, now: Time, choice: Option<Choice>, effects: &mut Vec<Effect>) {
        if self.wanted == choice && self.phase != Phase::Failed {
            return;
        }
        if self.wanted.is_none() {
            self.worked = false;
        }
        self.wanted = choice;
        if self.wanted.is_some() {
            self.start_over();
        }
        match &self.phase {
            Phase::Streaming(_) => self.part(now, Outcome::Dismissed, effects),
            Phase::Closing { .. } => {}
            Phase::Off | Phase::Looking { .. } | Phase::Waiting { .. } | Phase::Failed => {
                self.go_on(now, effects);
            }
        }
    }

    fn start_over(&mut self) {
        self.tried.clear();
        self.attempts.clear();
    }

    fn look(&mut self, effects: &mut Vec<Effect>) {
        self.look = match self.look {
            Look::Idle => {
                effects.push(Effect::Look);
                Look::Asked
            }
            Look::Asked | Look::Outdated => Look::Outdated,
        };
    }

    fn go_on(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.wanted.is_none() {
            self.phase = Phase::Off;
            return;
        }
        if self.look == Look::Idle {
            self.look(effects);
        }
        self.phase = Phase::Looking {
            until: now.after(LOOK_MS),
        };
    }

    fn listed(&mut self, now: Time, listing: Option<Listing>, effects: &mut Vec<Effect>) {
        let outdated = self.look == Look::Outdated;
        self.look = Look::Idle;
        if let Some(listing) = listing {
            self.tried.retain(|(id, _)| listing.lists(id));
            self.listing = listing;
        }
        if outdated {
            self.look(effects);
            return;
        }
        match &self.phase {
            Phase::Looking { .. } => self.open_next(now, effects),
            Phase::Waiting { .. } if self.aim().is_some() => self.open_next(now, effects),
            Phase::Streaming(stream)
                if self
                    .aim()
                    .is_none_or(|(device, _)| device.id != stream.device.id) =>
            {
                let outcome = if self.listing.lists(&stream.device.id) {
                    Outcome::Dismissed
                } else {
                    Outcome::Gone
                };
                self.part(now, outcome, effects);
            }
            _ => {}
        }
    }

    fn aim(&self) -> Option<(Found, Way)> {
        let choice = self.wanted.as_ref()?;
        let saved = self.listing.find(&choice.device);
        let default = self.listing.default_device().filter(|_| choice.fallback);
        [saved, default].into_iter().flatten().find_map(|device| {
            let way = choice
                .ways
                .iter()
                .find(|way| !self.tried.contains(&(device.id.clone(), **way)))?;
            Some((device, *way))
        })
    }

    fn falls_back(&self, device: &Found) -> bool {
        self.wanted.as_ref().is_some_and(|choice| {
            self.listing
                .find(&choice.device)
                .is_none_or(|saved| saved.id != device.id)
        })
    }

    fn open_next(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Some((device, way)) = self.aim() {
            effects.push(Effect::Open {
                device: device.clone(),
                way,
            });
            self.phase = Phase::Streaming(Stream {
                device,
                way,
                asked: now,
                opened: None,
                heard: None,
                only_zeros: false,
            });
        } else if self.worked {
            self.phase = Phase::Waiting {
                until: now.after(RETRY_MS),
            };
        } else {
            self.phase = Phase::Failed;
            effects.push(Effect::Failed);
        }
    }

    fn sound(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Phase::Streaming(stream) = &mut self.phase
            && stream.heard.is_none()
        {
            stream.heard = Some(now);
            self.worked = true;
            let attempt = stream.attempt(now, Outcome::Sound);
            self.report(attempt, effects);
        }
    }

    fn report(&mut self, attempt: Attempt, effects: &mut Vec<Effect>) {
        self.attempts.push(attempt.clone());
        effects.push(Effect::Tried(attempt));
    }

    fn part(&mut self, now: Time, outcome: Outcome, effects: &mut Vec<Effect>) {
        if let Phase::Streaming(stream) = &self.phase {
            if stream.heard.is_none() {
                let attempt = stream.attempt(now, outcome);
                self.report(attempt, effects);
            }
            effects.push(Effect::Close);
            self.phase = Phase::Closing {
                until: now.after(RELEASE_MS),
            };
        }
    }

    fn ended(&mut self, now: Time, ending: Ending, effects: &mut Vec<Effect>) {
        match &self.phase {
            Phase::Streaming(stream) => {
                let outcome = match stream.heard {
                    None => Some(Outcome::Refused(ending)),
                    Some(heard) if now.since(heard) < SETTLED_MS => Some(Outcome::SoonLost(ending)),
                    Some(_) => None,
                };
                if let Some(outcome) = outcome {
                    let attempt = stream.attempt(now, outcome);
                    self.tried.insert((attempt.device.id.clone(), attempt.way));
                    self.report(attempt, effects);
                } else {
                    self.start_over();
                }
                self.go_on(now, effects);
            }
            Phase::Closing { .. } => self.go_on(now, effects),
            Phase::Off | Phase::Looking { .. } | Phase::Waiting { .. } | Phase::Failed => {}
        }
    }

    fn pass_time(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.next_wake().is_none_or(|wake| wake > now) {
            return;
        }
        match &self.phase {
            Phase::Looking { .. } => self.open_next(now, effects),
            Phase::Streaming(stream) => {
                let outcome = if stream.opened.is_some() {
                    Outcome::Silent
                } else {
                    Outcome::Stuck
                };
                let failed = (stream.device.id.clone(), stream.way);
                self.part(now, outcome, effects);
                self.tried.insert(failed);
            }
            Phase::Closing { .. } => {
                effects.push(Effect::Abandon);
                self.go_on(now, effects);
            }
            Phase::Waiting { .. } => {
                self.start_over();
                self.go_on(now, effects);
            }
            Phase::Off | Phase::Failed => {}
        }
    }
}

impl Stream {
    fn deadline(&self) -> Option<Time> {
        match (self.opened, self.heard) {
            (_, Some(_)) => None,
            (Some((opened, _)), None) => Some(opened.after(SOUND_MS)),
            (None, None) => Some(self.asked.after(CALL_MS)),
        }
    }

    fn attempt(&self, now: Time, outcome: Outcome) -> Attempt {
        Attempt {
            device: self.device.clone(),
            way: self.way,
            format: self.opened.map(|(_, format)| format),
            outcome,
            after_ms: now.since(self.asked),
        }
    }
}

impl Status {
    pub fn failed_attempts(&self) -> impl Iterator<Item = &Attempt> {
        self.attempts
            .iter()
            .filter(|attempt| attempt.outcome != Outcome::Sound)
    }
}
