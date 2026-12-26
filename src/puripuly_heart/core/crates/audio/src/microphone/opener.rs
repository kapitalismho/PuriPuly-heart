use std::collections::{BTreeMap, BTreeSet};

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
pub const STALL_MS: u64 = 3_000;
pub const PATIENCE_MS: u64 = 6_000;
pub const RETURN_MS: [u64; 3] = [2_000, 10_000, 60_000];
const SLOWEST_RETURN_MS: u64 = RETURN_MS[RETURN_MS.len() - 1];
pub const DEAF_RETURNS: usize = 3;

pub const STALLED: Ending = Ending {
    step: Step::Stalled,
    code: 0,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Wanted(Option<Choice>),
    DevicesChanged,
    Listed(Option<Listing>),
    Opened(Format),
    Sound,
    HeardUntil(Time),
    OnlyZeros(bool),
    Broke(Ending),
    Ended(Ending),
    Returned { call: Call, works: bool },
    Tick,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Call {
    pub device: DeviceId,
    pub way: Way,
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
    Probe { device: Found, way: Way },
    Close,
    Abandon,
    Forget(Call),
    Stalled,
    NothingOpened { more: bool },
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
    saved: bool,
    asked: Time,
    opened: Option<(Time, Format)>,
    heard: Option<Time>,
    heard_until: Time,
    probe_at: Option<Time>,
    only_zeros: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Off,
    Looking { until: Time },
    Streaming(Stream),
    Closing { until: Time, call: Call },
    Waiting { until: Time },
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    Idle,
    Asked,
    Outdated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Fault {
    Refused,
    Silent,
    Hung,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Opener {
    wanted: Option<Choice>,
    phase: Phase,
    look: Look,
    listing: Listing,
    tried: BTreeMap<Call, Fault>,
    stuck: BTreeSet<Call>,
    probing: Option<(Call, Time)>,
    worked: bool,
    patient_until: Option<Time>,
    returns: usize,
    returning: bool,
    deaf_returns: usize,
    attempts: Vec<Attempt>,
}

impl Default for Opener {
    fn default() -> Self {
        Self {
            wanted: None,
            phase: Phase::Off,
            look: Look::Idle,
            listing: Listing::default(),
            tried: BTreeMap::new(),
            stuck: BTreeSet::new(),
            probing: None,
            worked: false,
            patient_until: None,
            returns: 0,
            returning: false,
            deaf_returns: 0,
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
            Event::HeardUntil(at) => {
                if let Phase::Streaming(stream) = &mut self.phase {
                    stream.heard_until = stream.heard_until.max(at);
                }
            }
            Event::OnlyZeros(only) => {
                if let Phase::Streaming(stream) = &mut self.phase
                    && stream.only_zeros != only
                {
                    stream.only_zeros = only;
                    effects.push(Effect::OnlyZeros(only));
                }
            }
            Event::Broke(ending) => {
                if self.lose(now, ending, &mut effects) {
                    self.close(now, &mut effects);
                }
            }
            Event::Ended(ending) => self.ended(now, ending, &mut effects),
            Event::Returned { call, works } => self.returned(now, &call, works, &mut effects),
            Event::Tick => {}
        }
        self.pass_time(now, &mut effects);
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        let next = match &self.phase {
            Phase::Off | Phase::Failed => return None,
            Phase::Looking { until } | Phase::Closing { until, .. } | Phase::Waiting { until } => {
                *until
            }
            Phase::Streaming(stream) => stream.deadline(),
        };
        let probed = self.probing.as_ref().map_or(next, |(_, until)| *until);
        Some(next.min(probed))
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
            self.patient_until = None;
            self.returns = 0;
            self.deaf_returns = 0;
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
            self.tried.retain(|call, _| listing.lists(&call.device));
            let gone = |call: &Call| !listing.lists(&call.device);
            let forgotten = self.stuck.extract_if(.., gone);
            let probed = self.probing.take_if(|(call, _)| gone(call));
            effects.extend(
                forgotten
                    .chain(probed.map(|(call, _)| call))
                    .map(Effect::Forget),
            );
            if self.listing != listing {
                self.deaf_returns = 0;
            }
            self.listing = listing;
        }
        if outdated {
            self.look(effects);
            return;
        }
        match &self.phase {
            Phase::Looking { .. } => self.open_next(now, effects),
            Phase::Waiting { .. } if self.aim(now).is_some() => self.open_next(now, effects),
            Phase::Streaming(_) => {
                self.prefer(now, effects);
                self.plan_probe(now);
            }
            _ => {}
        }
    }

    fn prefer(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let Phase::Streaming(stream) = &self.phase else {
            return;
        };
        let aimed = self.aim(now).map(|(device, _)| device.id);
        if aimed.as_ref() == Some(&stream.device.id) {
            return;
        }
        let outcome = if self.listing.lists(&stream.device.id) {
            Outcome::Dismissed
        } else {
            Outcome::Gone
        };
        self.part(now, outcome, effects);
    }

    fn patient(&self, now: Time) -> bool {
        self.patient_until.is_some_and(|until| now < until)
    }

    fn candidates(&self, now: Time) -> impl Iterator<Item = (Found, Way)> {
        let saved = self
            .wanted
            .as_ref()
            .and_then(|choice| self.listing.find(&choice.device));
        let waits = saved.is_some() && self.patient(now);
        let default = self
            .listing
            .default_device()
            .filter(|_| !waits && self.wanted.as_ref().is_some_and(|choice| choice.fallback));
        [saved, default].into_iter().flatten().flat_map(|device| {
            let ways = self.wanted.iter().flat_map(|choice| &*choice.ways);
            ways.map(move |way| (device.clone(), *way))
        })
    }

    fn hangs(&self, call: &Call) -> bool {
        self.stuck.contains(call)
            || self
                .probing
                .as_ref()
                .is_some_and(|(probed, _)| probed == call)
    }

    fn aim(&self, now: Time) -> Option<(Found, Way)> {
        self.candidates(now).find(|(device, way)| {
            let call = Call::new(device, *way);
            !self.tried.contains_key(&call) && !self.hangs(&call)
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
        if let Some((device, way)) = self.aim(now) {
            effects.push(Effect::Open {
                device: device.clone(),
                way,
            });
            self.phase = Phase::Streaming(Stream {
                saved: !self.falls_back(&device),
                device,
                way,
                asked: now,
                opened: None,
                heard: None,
                heard_until: now,
                probe_at: None,
                only_zeros: false,
            });
            return;
        }
        let hanging: Vec<Attempt> = self
            .candidates(now)
            .filter(|(device, way)| self.stuck.contains(&Call::new(device, *way)))
            .map(|(device, way)| Attempt {
                device,
                way,
                format: None,
                outcome: Outcome::Stuck,
                after_ms: 0,
            })
            .filter(|attempt| !self.attempts.iter().any(|tried| tried.same_call(attempt)))
            .collect();
        self.attempts.extend(hanging);
        if self.worked {
            let more = self.patient(now);
            let retry = now.after(RETRY_MS);
            effects.push(Effect::NothingOpened { more });
            self.phase = Phase::Waiting {
                until: self
                    .patient_until
                    .filter(|_| more)
                    .map_or(retry, |until| until.min(retry)),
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
            stream.heard_until = now;
            self.worked = true;
            self.returning = false;
            let attempt = stream.attempt(now, Outcome::Sound);
            self.report(attempt, effects);
            self.plan_probe(now);
        }
    }

    fn questions(&self) -> impl Iterator<Item = (Found, Way, Fault)> {
        let stream = match &self.phase {
            Phase::Streaming(stream) => Some(stream),
            _ => None,
        };
        let asked = stream
            .zip(self.wanted.as_ref())
            .filter(|_| self.deaf_returns < DEAF_RETURNS)
            .and_then(|(stream, choice)| {
                let saved = self.listing.find(&choice.device)?;
                (saved.id != stream.device.id).then_some((saved, choice))
            });
        let tried = &self.tried;
        asked.into_iter().flat_map(move |(device, choice)| {
            choice.ways.iter().filter_map(move |way| {
                let fault = *tried.get(&Call::new(&device, *way))?;
                (fault != Fault::Hung).then(|| (device.clone(), *way, fault))
            })
        })
    }

    fn next_question(&self, earliest: Time) -> Option<Time> {
        let Phase::Streaming(stream) = &self.phase else {
            return None;
        };
        let pause = match self.questions().map(|(.., fault)| fault).min()? {
            Fault::Refused => RETURN_MS[self.returns],
            _ => SLOWEST_RETURN_MS,
        };
        Some(stream.heard?.after(pause).max(earliest))
    }

    fn plan_probe(&mut self, now: Time) {
        let next = self.next_question(now);
        if let Phase::Streaming(stream) = &mut self.phase {
            stream.probe_at = stream.probe_at.or(next);
        }
    }

    fn next_probe(&self, now: Time, after: Option<Way>) -> Option<(Found, Way)> {
        let ways = &self.wanted.as_ref()?.ways;
        let place = |way: Way| ways.iter().position(|known| *known == way);
        self.questions()
            .find(|(device, way, fault)| {
                after.is_none_or(|after| place(*way) > place(after))
                    && !self.hangs(&Call::new(device, *way))
                    && (*fault == Fault::Refused || self.asks_silent_ways(now))
            })
            .map(|(device, way, _)| (device, way))
    }

    fn asks_silent_ways(&self, now: Time) -> bool {
        matches!(&self.phase, Phase::Streaming(Stream { heard: Some(heard), .. })
            if now.since(*heard) >= SLOWEST_RETURN_MS)
    }

    fn probe(&mut self, now: Time, after: Option<Way>, effects: &mut Vec<Effect>) {
        let next = self
            .next_probe(now, after)
            .filter(|_| self.probing.is_none());
        let again = if next.is_some() {
            None
        } else if after.is_some() {
            self.returns = (self.returns + 1).min(RETURN_MS.len() - 1);
            self.next_question(now.after(RETURN_MS[self.returns]))
        } else {
            self.next_question(now.after(RETRY_MS))
        };
        let Phase::Streaming(stream) = &mut self.phase else {
            return;
        };
        stream.probe_at = again;
        if let Some((device, way)) = next {
            self.probing = Some((Call::new(&device, way), now.after(CALL_MS)));
            effects.push(Effect::Probe { device, way });
        }
    }

    fn returned(&mut self, now: Time, call: &Call, works: bool, effects: &mut Vec<Effect>) {
        let hung = self.stuck.remove(call);
        let probed = self.probing.take_if(|(probed, _)| probed == call);
        if hung {
            self.came_back(call);
        }
        if hung || !self.stands_in_for(&call.device) {
            match self.phase {
                Phase::Waiting { .. } if self.aim(now).is_some() => self.go_on(now, effects),
                Phase::Streaming(_) if self.look == Look::Idle => self.prefer(now, effects),
                _ => {}
            }
            self.plan_probe(now);
        } else if probed.is_some() && works {
            self.returns = (self.returns + 1).min(RETURN_MS.len() - 1);
            self.tried.remove(call);
            self.part(now, Outcome::Dismissed, effects);
            self.returning = true;
        } else if probed.is_some() {
            self.tried.insert(call.clone(), Fault::Refused);
            self.probe(now, Some(call.way), effects);
        }
    }

    fn came_back(&mut self, call: &Call) {
        if let Some(fault) = self.tried.get_mut(call)
            && *fault == Fault::Hung
        {
            *fault = Fault::Refused;
        }
    }

    fn stands_in_for(&self, device: &DeviceId) -> bool {
        let Phase::Streaming(stream) = &self.phase else {
            return false;
        };
        let saved = self
            .wanted
            .as_ref()
            .and_then(|choice| self.listing.find(&choice.device));
        stream.heard.is_some()
            && stream.device.id != *device
            && saved.is_some_and(|saved| saved.id == *device)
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
            self.forgive(now);
            self.returning = false;
            self.close(now, effects);
        }
    }

    fn forgive(&mut self, now: Time) {
        if let Phase::Streaming(stream) = &self.phase
            && stream.saved
            && stream.settled(now)
        {
            self.returns = 0;
            self.deaf_returns = 0;
        }
    }

    fn close(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Phase::Streaming(stream) = &self.phase {
            effects.push(Effect::Close);
            self.phase = Phase::Closing {
                until: now.after(RELEASE_MS),
                call: Call::new(&stream.device, stream.way),
            };
        }
    }

    fn lose(&mut self, now: Time, ending: Ending, effects: &mut Vec<Effect>) -> bool {
        self.forgive(now);
        self.returning = false;
        let Phase::Streaming(stream) = &self.phase else {
            return false;
        };
        let settled = stream.settled(now);
        if stream.heard.is_some() && stream.saved && (settled || self.patient_until.is_none()) {
            self.patient_until = Some(now.after(PATIENCE_MS));
        }
        if settled {
            self.start_over();
        } else {
            let outcome = if stream.heard.is_some() {
                Outcome::SoonLost(ending)
            } else {
                Outcome::Refused(ending)
            };
            let attempt = stream.attempt(now, outcome);
            self.tried.insert(attempt.call(), Fault::Refused);
            self.report(attempt, effects);
        }
        true
    }

    fn ended(&mut self, now: Time, ending: Ending, effects: &mut Vec<Effect>) {
        if let Phase::Closing { call, .. } = &self.phase {
            let call = call.clone();
            self.came_back(&call);
            self.go_on(now, effects);
        } else if self.lose(now, ending, effects) {
            self.go_on(now, effects);
        }
    }

    fn pass_time(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.next_wake().is_none_or(|wake| wake > now) {
            return;
        }
        if let Some((call, _)) = self.probing.take_if(|(_, until)| *until <= now) {
            let asks_on = self.stands_in_for(&call.device);
            self.stuck.insert(call);
            if let Phase::Streaming(stream) = &mut self.phase
                && asks_on
            {
                stream.probe_at = Some(now);
            }
        }
        match &self.phase {
            Phase::Looking { until } if *until <= now => self.open_next(now, effects),
            Phase::Streaming(stream) => match stream.due(now) {
                None => {}
                Some(Due::Stall) => {
                    effects.push(Effect::Stalled);
                    self.lose(now, STALLED, effects);
                    self.close(now, effects);
                }
                Some(Due::Probe) => self.probe(now, None, effects),
                Some(Due::Failure(outcome)) => {
                    let failed = Call::new(&stream.device, stream.way);
                    let fault = if outcome == Outcome::Stuck {
                        Fault::Hung
                    } else {
                        Fault::Silent
                    };
                    if std::mem::take(&mut self.returning) {
                        self.deaf_returns += 1;
                    }
                    self.part(now, outcome, effects);
                    self.tried.insert(failed, fault);
                }
            },
            Phase::Closing { until, call } if *until <= now => {
                self.stuck.insert(call.clone());
                effects.push(Effect::Abandon);
                self.go_on(now, effects);
            }
            Phase::Waiting { until } if *until <= now => {
                self.start_over();
                self.go_on(now, effects);
            }
            _ => {}
        }
    }
}

enum Due {
    Stall,
    Probe,
    Failure(Outcome),
}

impl Call {
    pub fn new(device: &Found, way: Way) -> Self {
        Self {
            device: device.id.clone(),
            way,
        }
    }
}

impl Attempt {
    fn call(&self) -> Call {
        Call::new(&self.device, self.way)
    }

    fn same_call(&self, other: &Self) -> bool {
        self.device.id == other.device.id && self.way == other.way
    }
}

impl Stream {
    fn settled(&self, now: Time) -> bool {
        self.heard
            .is_some_and(|heard| now.since(heard) >= SETTLED_MS)
    }

    fn deadline(&self) -> Time {
        match (self.opened, self.heard) {
            (_, Some(_)) => {
                let stalls = self.heard_until.after(STALL_MS);
                self.probe_at.map_or(stalls, |at| at.min(stalls))
            }
            (Some((opened, _)), None) => opened.after(SOUND_MS),
            (None, None) => self.asked.after(CALL_MS),
        }
    }

    fn due(&self, now: Time) -> Option<Due> {
        if self.deadline() > now {
            return None;
        }
        Some(match (self.opened, self.heard) {
            (_, Some(_)) if self.heard_until.after(STALL_MS) <= now => Due::Stall,
            (_, Some(_)) => Due::Probe,
            (Some(_), None) => Due::Failure(Outcome::Silent),
            (None, None) => Due::Failure(Outcome::Stuck),
        })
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
