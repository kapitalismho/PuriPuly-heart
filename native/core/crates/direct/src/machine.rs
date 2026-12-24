use std::collections::VecDeque;
use std::mem;
use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, Failure, FailureCategory, Time};

use crate::text::{
    blank, ends_sentence, family, first_chars, from_first_word, has_other_script, joiner,
    sentence_ends, source_cut, translation_cut, trimmed, without_other_scripts,
};

const OPENS_WITHIN_MS: u64 = 6_000;
const STANDBY_MS: u64 = 30_000;
const SENT_WITHIN_MS: u64 = 2_000;
const TICK_MS: u64 = 100;
const HANGOVER_MS: u64 = 500;
const ABANDONED_MS: u64 = 4_250;
const SETTLED_MS: u64 = 8_000;
const PAUSE_MS: u64 = 1_200;
const CAUGHT_UP_MS: u64 = 800;
const SOURCE_QUIET_MS: u64 = 2_500;
const SENTENCE_SETTLES_MS: u64 = 1_500;
const TRANSLATION_QUIET_MS: u64 = 2_500;
const TRANSLATION_WAIT_MS: u64 = 6_000;
const IDLE_MS: u64 = SETTLED_MS + 5_000;
const STALLED_MS: u64 = 5_000;
const DISPLAY_CUT_MS: u64 = 6_000;
const DISPLAY_GRACE_MS: u64 = 1_500;
const QUIET_MS: u64 = 300;
const REST_MS: u64 = 100_000;
const TAIL_MS: u64 = 100;
const TAIL_FRAMES: u32 = 30;
const TAIL_AFTER_TEXT: u32 = 9;
const TAIL_SAMPLES: usize = 1_600;
const PRE_ROLL_SAMPLES: usize = 8_000;
const QUEUE_SAMPLES: usize = 32_000;
const QUEUE_PACKETS: usize = 128;
const LONGEST_CAPTION: usize = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaneId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Languages {
    pub source: Arc<str>,
    pub targets: Arc<[Arc<str>]>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Sound {
    Heard(Arc<[Arc<[f32]>]>),
    Silence(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reason {
    StartupFailed,
    AudioBackpressure,
    TransportFailed,
    TranslationStalled,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LaneNews {
    Ready,
    Sent,
    Source {
        text: String,
        language: Option<String>,
    },
    Translation(String),
    MustGo,
    Released(Option<Failure>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Prepare,
    Sound { samples: Arc<[f32]>, voiced: bool },
    Paused,
    Lane { lane: LaneId, news: LaneNews },
    Stop,
    Tick,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Open {
        lane: LaneId,
        target: Arc<str>,
    },
    Send {
        lane: LaneId,
        sound: Sound,
    },
    Close {
        lane: LaneId,
    },
    Voiced(Voiced),
    Failed {
        target: Arc<str>,
        reason: Reason,
        cause: Option<Failure>,
    },
    Working {
        target: Arc<str>,
    },
}

#[derive(Clone, Debug)]
struct Packet {
    sound: Sound,
    speech: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Waiting,
    Opening { until: Time },
    Open,
}

#[derive(Clone, Copy, Debug)]
struct Writing {
    speech: bool,
    since: Time,
}

#[derive(Clone, Debug)]
struct Lane {
    id: LaneId,
    stage: Stage,
    standby: Option<Time>,
    queue: VecDeque<Packet>,
    queued: usize,
    writing: Option<Writing>,
    tail: u32,
    tail_at: Time,
    used: bool,
    must_go: bool,
    has_speech: bool,
    speech_sent: Option<Time>,
    last_sent: Option<Time>,
    heard: Option<Time>,
    source_at: Option<Time>,
    translated_at: Option<Time>,
    has_translation: bool,
    has_input: bool,
    same_language: bool,
    other_language: bool,
}

#[derive(Clone, Debug)]
struct Place {
    language: Arc<str>,
    family: String,
    lane: Option<Lane>,
    leaving: Option<LaneId>,
    failed_burst: Option<u64>,
    refused: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Line {
    Source,
    Target(usize),
}

#[derive(Clone, Debug, Default)]
struct Goal {
    text: String,
    done: bool,
    at: Option<Time>,
}

#[derive(Clone, Debug, Default)]
struct Turn {
    voice: Option<VoiceId>,
    predecessor: Option<VoiceId>,
    source: String,
    goals: Vec<Goal>,
    shown: bool,
    source_at: Option<Time>,
    source_closed: Option<Time>,
    opened: Option<Time>,
    paused: bool,
    continued: bool,
}

#[derive(Clone, Debug)]
pub struct Machine {
    echo: bool,
    languages: Languages,
    places: Vec<Place>,
    lanes: u64,
    voices: u64,
    burst: u64,
    speaking: bool,
    paused: bool,
    quiet: bool,
    stopped: bool,
    last_sound: Option<Time>,
    last_speech: Option<Time>,
    source_idle: Option<Time>,
    tick: Option<Time>,
    turn: Turn,
    upcoming: Option<Turn>,
    held: VecDeque<Arc<[f32]>>,
    held_samples: usize,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StartupFailed => "startup_failed",
            Self::AudioBackpressure => "audio_backpressure",
            Self::TransportFailed => "transport_failed",
            Self::TranslationStalled => "translation_stalled",
        }
    }
}

impl Sound {
    pub fn len(&self) -> usize {
        match self {
            Self::Heard(pieces) => pieces.iter().map(|piece| piece.len()).sum(),
            Self::Silence(samples) => *samples,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Lane {
    fn new(id: LaneId, stage: Stage) -> Self {
        Self {
            id,
            stage,
            standby: None,
            queue: VecDeque::new(),
            queued: 0,
            writing: None,
            tail: 0,
            tail_at: Time::ZERO,
            used: false,
            must_go: false,
            has_speech: false,
            speech_sent: None,
            last_sent: None,
            heard: None,
            source_at: None,
            translated_at: None,
            has_translation: false,
            has_input: false,
            same_language: false,
            other_language: false,
        }
    }

    fn next_wake(&self) -> Option<Time> {
        let opening = match self.stage {
            Stage::Opening { until } => Some(until),
            _ => None,
        };
        let writing = self
            .writing
            .map(|writing| writing.since.after(SENT_WITHIN_MS));
        let tail = self.pads().then_some(self.tail_at);
        [self.standby, opening, writing, tail]
            .into_iter()
            .flatten()
            .min()
    }

    fn pads(&self) -> bool {
        self.tail > 0
            && self.stage == Stage::Open
            && self.writing.is_none()
            && self.queue.is_empty()
    }

    fn carries_speech(&self) -> bool {
        self.has_speech || self.queue.iter().any(|packet| packet.speech)
    }

    fn caught_up(&self) -> bool {
        self.source_at
            .is_none_or(|source| self.translated_at.is_some_and(|at| at >= source))
    }

    fn send(&mut self, now: Time, packet: Packet, effects: &mut Vec<Effect>) {
        self.used = true;
        self.last_sent = Some(now);
        self.has_speech |= packet.speech;
        self.writing = Some(Writing {
            speech: packet.speech,
            since: now,
        });
        effects.push(Effect::Send {
            lane: self.id,
            sound: packet.sound,
        });
    }

    fn go_on(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.stage != Stage::Open || self.writing.is_some() {
            return;
        }
        if let Some(packet) = self.queue.pop_front() {
            self.queued -= packet.sound.len();
            self.send(now, packet, effects);
        } else if self.tail > 0 && self.tail_at <= now {
            self.tail_at = now.after(TAIL_MS);
        }
    }

    fn pad(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.tail -= 1;
        if now.since(self.tail_at) >= TAIL_MS / 2 {
            self.tail_at = now;
        }
        self.tail_at = self.tail_at.after(TAIL_MS);
        let silence = Packet {
            sound: Sound::Silence(TAIL_SAMPLES),
            speech: false,
        };
        self.send(now, silence, effects);
    }
}

impl Turn {
    fn new(targets: usize) -> Self {
        Self {
            goals: vec![Goal::default(); targets],
            ..Self::default()
        }
    }

    fn line(&mut self, line: Line) -> &mut String {
        match line {
            Line::Source => &mut self.source,
            Line::Target(index) => &mut self.goals[index].text,
        }
    }

    fn has_text(&self) -> bool {
        !blank(&self.source) || self.has_translation()
    }

    fn has_translation(&self) -> bool {
        self.goals.iter().any(|goal| !blank(&goal.text))
    }

    fn finish_all(&mut self, now: Time) {
        self.source_closed.get_or_insert(now);
        for goal in &mut self.goals {
            goal.done = true;
        }
    }
}

impl Machine {
    pub fn new(channel: Channel, languages: Languages) -> Self {
        let places: Vec<_> = languages
            .targets
            .iter()
            .map(|language| Place {
                language: Arc::clone(language),
                family: family(language),
                lane: None,
                leaving: None,
                failed_burst: None,
                refused: false,
            })
            .collect();
        Self {
            echo: channel == Channel::Own,
            turn: Turn::new(places.len()),
            languages,
            places,
            lanes: 0,
            voices: 0,
            burst: 0,
            speaking: false,
            paused: true,
            quiet: false,
            stopped: false,
            last_sound: None,
            last_speech: None,
            source_idle: None,
            tick: None,
            upcoming: None,
            held: VecDeque::new(),
            held_samples: 0,
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        if let Event::Lane {
            lane,
            news: LaneNews::Released(cause),
        } = event
        {
            self.released(now, lane, cause, &mut effects);
            return effects;
        }
        if self.stopped {
            return effects;
        }
        self.end_overdue(now, &mut effects);
        match event {
            Event::Prepare => self.prepare(now, &mut effects),
            Event::Sound { samples, voiced } => self.sound(now, samples, voiced, &mut effects),
            Event::Paused => self.pause(now, &mut effects),
            Event::Lane { lane, news } => self.lane_news(now, lane, news, &mut effects),
            Event::Stop => self.stop(now, &mut effects),
            Event::Tick => {}
        }
        self.let_go(now, &mut effects);
        effects
    }

    pub fn next_wake(&self) -> Option<Time> {
        let lanes = self.places.iter().filter_map(|place| place.lane.as_ref());
        lanes
            .filter_map(|lane| {
                [lane.next_wake(), self.leaves_at(lane)]
                    .into_iter()
                    .flatten()
                    .min()
            })
            .chain(self.tick)
            .chain(self.quiet_at())
            .min()
    }

    pub fn is_over(&self) -> bool {
        self.stopped && self.places.iter().all(|place| place.leaving.is_none())
    }

    fn end_overdue(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let due = |at: Option<Time>| at.is_some_and(|at| at <= now);
        for index in 0..self.places.len() {
            let Some(lane) = &self.places[index].lane else {
                continue;
            };
            let rested = due(self.leaves_at(lane));
            let Some(lane) = &mut self.places[index].lane else {
                continue;
            };
            if rested || due(lane.standby) {
                self.leave(index, effects);
            } else if matches!(lane.stage, Stage::Opening { until } if until <= now) {
                self.fail(index, Reason::StartupFailed, None, effects);
            } else if due(lane.writing.map(|sent| sent.since.after(SENT_WITHIN_MS))) {
                self.fail(index, Reason::TransportFailed, None, effects);
            } else if lane.pads() && lane.tail_at <= now {
                lane.pad(now, effects);
            }
        }
        if due(self.quiet_at()) {
            self.quiet = true;
            self.start_tails(now);
        }
        if due(self.tick) {
            self.tick = None;
            self.settle(now, effects);
        }
    }

    fn let_go(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.voice_active(now) {
            return;
        }
        for index in 0..self.places.len() {
            let lane = self.places[index].lane.as_ref();
            if lane.is_some_and(|lane| lane.must_go && !self.awaits(lane)) {
                self.leave(index, effects);
            }
        }
    }

    fn awaits(&self, lane: &Lane) -> bool {
        lane.has_speech && self.turn.voice.is_some()
            || lane.writing.is_some_and(|writing| writing.speech)
            || lane.queue.iter().any(|packet| packet.speech)
    }

    fn rests(&self, lane: &Lane) -> bool {
        (self.paused || self.quiet)
            && lane.stage == Stage::Open
            && lane.used
            && lane.tail == 0
            && lane.writing.is_none()
            && lane.queue.is_empty()
            && !self.awaits(lane)
    }

    fn leaves_at(&self, lane: &Lane) -> Option<Time> {
        let last = lane.last_sent.filter(|_| self.rests(lane))?;
        Some(last.after(REST_MS))
    }

    fn quiet_at(&self) -> Option<Time> {
        self.last_sound
            .filter(|_| !self.paused && !self.quiet)
            .map(|at| at.after(QUIET_MS))
    }

    fn start_tails(&mut self, now: Time) -> bool {
        let mut said = false;
        for lane in self.lanes_mut().filter(|lane| lane.has_speech) {
            said = true;
            lane.tail = TAIL_FRAMES;
            lane.tail_at = now.after(TAIL_MS);
        }
        said
    }

    fn lanes_mut(&mut self) -> impl Iterator<Item = &mut Lane> {
        self.places
            .iter_mut()
            .filter_map(|place| place.lane.as_mut())
    }

    fn prepare(&mut self, now: Time, effects: &mut Vec<Effect>) {
        for index in 0..self.places.len() {
            if self.places[index].lane.is_none() && !self.places[index].refused {
                self.open(index, now, effects).standby = Some(now.after(STANDBY_MS));
            }
        }
    }

    fn open(&mut self, index: usize, now: Time, effects: &mut Vec<Effect>) -> &mut Lane {
        let id = LaneId(self.lanes);
        self.lanes += 1;
        let place = &mut self.places[index];
        let stage = if place.leaving.is_some() {
            Stage::Waiting
        } else {
            effects.push(Effect::Open {
                lane: id,
                target: Arc::clone(&place.language),
            });
            Stage::Opening {
                until: now.after(OPENS_WITHIN_MS),
            }
        };
        place.lane.insert(Lane::new(id, stage))
    }

    fn leave(&mut self, index: usize, effects: &mut Vec<Effect>) {
        let place = &mut self.places[index];
        if let Some(lane) = place.lane.take()
            && lane.stage != Stage::Waiting
        {
            place.leaving = Some(lane.id);
            effects.push(Effect::Close { lane: lane.id });
        }
    }

    fn fail(
        &mut self,
        index: usize,
        reason: Reason,
        cause: Option<Failure>,
        effects: &mut Vec<Effect>,
    ) {
        self.leave(index, effects);
        let place = &mut self.places[index];
        place.failed_burst = Some(self.burst);
        effects.push(Effect::Failed {
            target: Arc::clone(&place.language),
            reason,
            cause,
        });
    }

    fn released(
        &mut self,
        now: Time,
        id: LaneId,
        cause: Option<Failure>,
        effects: &mut Vec<Effect>,
    ) {
        let lane_of = |place: &Place| place.lane.as_ref().map(|lane| lane.id);
        let lanes = self.places.iter().filter_map(|place| place.lane.as_ref());
        let rested = lanes
            .into_iter()
            .any(|lane| lane.id == id && self.rests(lane));
        let Some(place) = self
            .places
            .iter_mut()
            .find(|place| place.leaving == Some(id) || lane_of(place) == Some(id))
        else {
            return;
        };
        if place.leaving == Some(id) {
            place.leaving = None;
            if let Some(lane) = &mut place.lane {
                lane.stage = Stage::Opening {
                    until: now.after(OPENS_WITHIN_MS),
                };
                effects.push(Effect::Open {
                    lane: lane.id,
                    target: Arc::clone(&place.language),
                });
            }
        } else if let Some(lane) = place.lane.take()
            && !rested
        {
            place.failed_burst = Some(self.burst);
            place.refused = cause.as_ref().is_some_and(is_refusal);
            let reason = if lane.stage == Stage::Open {
                Reason::TransportFailed
            } else {
                Reason::StartupFailed
            };
            effects.push(Effect::Failed {
                target: Arc::clone(&place.language),
                reason,
                cause,
            });
        }
    }

    fn voice_active(&self, now: Time) -> bool {
        self.last_speech
            .is_some_and(|at| now.since(at) <= HANGOVER_MS)
    }

    fn sound(&mut self, now: Time, samples: Arc<[f32]>, voiced: bool, effects: &mut Vec<Effect>) {
        if self.paused && samples.iter().all(|sample| *sample == 0.0) {
            return;
        }
        let resumed = mem::take(&mut self.paused);
        if mem::take(&mut self.quiet) || resumed {
            for lane in self.lanes_mut() {
                lane.tail = 0;
            }
        }
        if resumed {
            self.prepare(now, effects);
        }
        self.last_sound = Some(now);
        if voiced {
            self.burst += u64::from(!self.speaking);
            self.last_speech = Some(now);
            self.wake_soon(now);
        }
        self.speaking = voiced;
        self.held_samples += samples.len();
        self.held.push_back(samples);
        if self.voice_active(now) {
            self.held_samples = 0;
            let pieces: Arc<[_]> = self.held.drain(..).collect();
            self.fan_out(now, &Sound::Heard(pieces), voiced, effects);
            return;
        }
        while self.held_samples > PRE_ROLL_SAMPLES
            && let Some(expired) = self.held.pop_front()
        {
            self.held_samples -= expired.len();
            self.fan_out(now, &Sound::Silence(expired.len()), false, effects);
        }
    }

    fn fan_out(&mut self, now: Time, sound: &Sound, speech: bool, effects: &mut Vec<Effect>) {
        for index in 0..self.places.len() {
            let place = &self.places[index];
            if place.lane.is_none() {
                if !speech || place.refused || place.failed_burst == Some(self.burst) {
                    continue;
                }
                self.open(index, now, effects);
            }
            let Some(lane) = &mut self.places[index].lane else {
                continue;
            };
            if !lane.used && lane.queue.is_empty() {
                if !speech {
                    continue;
                }
                lane.standby = None;
            }
            if lane.queue.len() >= QUEUE_PACKETS || lane.queued + sound.len() > QUEUE_SAMPLES {
                self.fail(index, Reason::AudioBackpressure, None, effects);
                continue;
            }
            lane.queued += sound.len();
            lane.queue.push_back(Packet {
                sound: sound.clone(),
                speech,
            });
            if speech && self.turn.voice.is_none() {
                self.begin(now, None, effects);
            }
            if let Some(lane) = &mut self.places[index].lane {
                lane.go_on(now, effects);
            }
        }
    }

    fn pause(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let already = mem::replace(&mut self.paused, true);
        self.speaking = false;
        self.held.clear();
        self.held_samples = 0;
        for index in 0..self.places.len() {
            match &mut self.places[index].lane {
                Some(lane) if !lane.used => self.leave(index, effects),
                Some(lane) if !already => {
                    lane.queue.clear();
                    lane.queued = 0;
                }
                _ => {}
            }
        }
        if !already && !self.start_tails(now) && !self.turn.shown {
            self.abandon(now, effects);
        }
    }

    fn stop(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.stopped = true;
        self.tick = None;
        self.last_sound = None;
        for index in 0..self.places.len() {
            self.leave(index, effects);
        }
        if let Some(voice) = self.turn.voice.take() {
            let end = if self.turn.shown {
                VoiceEnd::Stopped
            } else {
                VoiceEnd::Nothing
            };
            effects.push(Effect::Voiced(Voiced::Ended {
                voice,
                end,
                at: now,
            }));
        }
    }

    fn lane_news(&mut self, now: Time, id: LaneId, news: LaneNews, effects: &mut Vec<Effect>) {
        let found = self
            .places
            .iter_mut()
            .enumerate()
            .find_map(|(index, place)| {
                let lane = place.lane.as_mut().filter(|lane| lane.id == id)?;
                Some((index, lane))
            });
        let Some((index, lane)) = found else {
            return;
        };
        match news {
            LaneNews::Ready => {
                lane.stage = Stage::Open;
                lane.go_on(now, effects);
            }
            LaneNews::Sent => {
                if let Some(sent) = lane.writing.take()
                    && sent.speech
                    && lane.has_speech
                {
                    lane.speech_sent = Some(sent.since);
                }
                lane.go_on(now, effects);
            }
            LaneNews::Source { text, language } => {
                lane.heard = Some(now);
                if lane.has_speech {
                    self.source_heard(now, index, &text, language.as_deref(), effects);
                }
            }
            LaneNews::Translation(text) => {
                lane.heard = Some(now);
                if lane.has_speech {
                    self.translation_heard(now, index, text, effects);
                }
            }
            LaneNews::MustGo => lane.must_go = true,
            LaneNews::Released(_) => {}
        }
    }

    fn source_heard(
        &mut self,
        now: Time,
        index: usize,
        text: &str,
        language: Option<&str>,
        effects: &mut Vec<Effect>,
    ) {
        let place = &mut self.places[index];
        let Some(lane) = &mut place.lane else {
            return;
        };
        let caught_up = lane.caught_up();
        let words = !blank(text);
        if words {
            lane.source_at = Some(now);
            lane.has_input = true;
            lane.other_language |= has_other_script(text, &place.family);
        }
        if let Some(language) = language.map(str::to_lowercase)
            && !matches!(&*language, "" | "auto" | "und")
        {
            let same = family(&language) == place.family;
            lane.same_language |= same;
            lane.other_language |= !same;
        }
        if index == 0 {
            self.source_idle = (!words).then_some(now);
            if !text.is_empty() {
                self.route_source(now, text, effects);
            }
            if !words {
                self.wake_soon(now);
            }
        }
        if words && caught_up {
            self.resync(now, index, effects);
        }
    }

    fn translation_heard(
        &mut self,
        now: Time,
        index: usize,
        text: String,
        effects: &mut Vec<Effect>,
    ) {
        let place = &mut self.places[index];
        let Some(lane) = &mut place.lane else {
            return;
        };
        let text = without_other_scripts(text, &place.family);
        if !blank(&text) {
            lane.translated_at = Some(now);
            if (self.paused || self.quiet) && lane.tail < TAIL_AFTER_TEXT {
                if lane.tail == 0 {
                    lane.tail_at = now.after(TAIL_MS);
                }
                lane.tail = TAIL_AFTER_TEXT;
            }
            if !mem::replace(&mut lane.has_translation, true) {
                effects.push(Effect::Working {
                    target: Arc::clone(&place.language),
                });
            }
        }
        self.route_translation(now, index, &text, effects);
    }

    fn resync(&mut self, now: Time, index: usize, effects: &mut Vec<Effect>) {
        let turn = &mut self.turn;
        let goal = &turn.goals[index];
        let Some(closed) = turn.source_closed.filter(|_| !goal.done) else {
            return;
        };
        if !turn.paused && !blank(&goal.text) || now.since(goal.at.unwrap_or(closed)) < CAUGHT_UP_MS
        {
            return;
        }
        if turn.goals.iter().any(|goal| goal.done) || turn.has_translation() {
            turn.goals[index].done = true;
            turn.continued = true;
            return;
        }
        turn.source_closed = None;
        turn.paused = false;
        if let Some(upcoming) = self.upcoming.take()
            && !blank(&upcoming.source)
        {
            let between = joiner(&self.turn.source, &upcoming.source);
            self.route_source(now, &format!("{between}{}", upcoming.source), effects);
        }
    }

    fn wake_soon(&mut self, now: Time) {
        if !self.stopped {
            self.tick.get_or_insert(now.after(TICK_MS));
        }
    }

    fn settle(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let speech_end = self.last_speech;
        let voice = self.voice_active(now);
        let quiet = |at_least: u64| speech_end.is_none_or(|end| now.since(end) >= at_least);
        if let Some(speech_end) = speech_end.filter(|_| !voice) {
            self.check_lanes(now, speech_end, effects);
        }
        if self.turn.voice.is_some() {
            if !self.turn.shown && self.upcoming.is_none() {
                if !voice && quiet(ABANDONED_MS) {
                    self.abandon(now, effects);
                    self.forget_evidence(true);
                }
            } else if !voice && speech_end.is_some() && quiet(SETTLED_MS) {
                self.turn.finish_all(now);
                self.try_finish(now, effects);
            } else if self.turn.source_closed.is_none() && self.display_cut_due(now) {
                self.roll_over(now, effects);
            } else {
                if self.turn.source_closed.is_none() && self.source_settled(now) {
                    self.turn.paused = true;
                    self.close_source(now, effects);
                }
                self.try_finish(now, effects);
            }
        }
        if self.turn.voice.is_some()
            || self.upcoming.is_some()
            || speech_end.is_some_and(|end| now.since(end) < IDLE_MS)
        {
            self.wake_soon(now);
        }
    }

    fn check_lanes(&mut self, now: Time, speech_end: Time, effects: &mut Vec<Effect>) {
        let limit = speech_end.after(SETTLED_MS);
        for index in 0..self.places.len() {
            let Some(lane) = &self.places[index].lane else {
                continue;
            };
            if !lane.carries_speech() {
                continue;
            }
            let ready = lane.stage == Stage::Open;
            let reason = match lane.speech_sent {
                Some(sent) if ready => {
                    let stalled = speech_end.max(sent).after(STALLED_MS).min(limit);
                    let silent = lane.heard.is_none_or(|heard| heard < sent);
                    (silent && now >= stalled).then_some(Reason::TranslationStalled)
                }
                _ if now < limit => None,
                _ if ready => Some(Reason::TransportFailed),
                _ => Some(Reason::StartupFailed),
            };
            if let Some(reason) = reason {
                self.fail(index, reason, None, effects);
            }
        }
    }

    fn display_cut_due(&self, now: Time) -> bool {
        let age = match self.turn.opened {
            Some(opened) if self.turn.shown && !blank(&self.turn.source) => now.since(opened),
            _ => return false,
        };
        let mut lanes = self.places.iter().filter_map(|place| place.lane.as_ref());
        age >= DISPLAY_CUT_MS + DISPLAY_GRACE_MS
            || age >= DISPLAY_CUT_MS && lanes.all(Lane::caught_up)
    }

    fn source_settled(&self, now: Time) -> bool {
        let speech_end = self.last_speech;
        if !self.turn.has_text() || speech_end.is_some_and(|end| now.since(end) < PAUSE_MS) {
            return false;
        }
        let recognized = |idle: Time| speech_end.is_none_or(|end| idle >= end.after(CAUGHT_UP_MS));
        let translated = || self.turn.goals.iter().filter_map(|goal| goal.at).max();
        self.source_idle.is_some_and(recognized)
            || self
                .turn
                .source_at
                .or_else(translated)
                .is_none_or(|last| now.since(last) >= SOURCE_QUIET_MS)
    }

    fn close_source(&mut self, now: Time, effects: &mut Vec<Effect>) {
        self.turn.source_closed = Some(now);
        let need = sentence_ends(&self.turn.source).len().max(1);
        for goal in &mut self.turn.goals {
            goal.done |= ends_sentence(&goal.text) && sentence_ends(&goal.text).len() >= need;
        }
        self.try_finish(now, effects);
    }

    fn lane_settled(&self, index: usize, now: Time, closed: Time) -> bool {
        let place = &self.places[index];
        let Some(lane) = place.lane.as_ref().filter(|lane| lane.carries_speech()) else {
            return true;
        };
        if lane.stage != Stage::Open || lane.speech_sent.is_none() {
            return false;
        }
        let source_only = !self.echo
            && !lane.other_language
            && lane.has_input
            && (lane.same_language || family(&self.languages.source) == place.family);
        if source_only || now.since(closed) >= TRANSLATION_WAIT_MS {
            return true;
        }
        let goal = &self.turn.goals[index];
        let Some(at) = goal.at.filter(|_| !blank(&goal.text)) else {
            return false;
        };
        ends_sentence(&goal.text) && now.since(at) >= SENTENCE_SETTLES_MS
            || now.since(at.max(closed)) >= TRANSLATION_QUIET_MS
    }

    fn try_finish(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let Some(closed) = self
            .turn
            .source_closed
            .filter(|_| self.turn.voice.is_some())
        else {
            return;
        };
        for index in 0..self.places.len() {
            if self.lane_settled(index, now, closed) {
                self.turn.goals[index].done = true;
            }
        }
        if self.turn.goals.iter().all(|goal| goal.done) {
            self.complete(now, effects);
        }
    }

    fn forget_evidence(&mut self, speech: bool) {
        if speech {
            self.speaking = false;
        }
        for lane in self.lanes_mut() {
            lane.has_translation = false;
            lane.has_input = false;
            lane.same_language = false;
            lane.other_language = false;
            if speech {
                lane.has_speech = false;
                lane.tail = 0;
                lane.speech_sent = None;
            }
        }
    }

    fn complete(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let finished = mem::replace(&mut self.turn, Turn::new(self.places.len()));
        end(&finished, now, effects);
        let promoted = self.upcoming.take();
        self.forget_evidence(promoted.is_none() && !finished.continued && !self.voice_active(now));
        let Some(promoted) = promoted.filter(Turn::has_text) else {
            return;
        };
        self.turn = promoted;
        self.turn.opened = Some(now);
        self.begin(now, None, effects);
        for (place, goal) in self.places.iter_mut().zip(&self.turn.goals) {
            if let Some(lane) = &mut place.lane {
                lane.has_translation |= !blank(&goal.text);
            }
        }
        let cut = source_cut("", &self.turn.source);
        if let Some(cut) = cut {
            self.split_off(cut);
        }
        self.show(now, effects);
        if cut.is_some() {
            self.close_source(now, effects);
        }
    }

    fn split_off(&mut self, cut: usize) {
        let turn = &mut self.turn;
        if blank(&turn.source[cut..]) {
            return;
        }
        let mut remainder = Turn::new(turn.goals.len());
        remainder.source = from_first_word(&turn.source[cut..]).to_owned();
        remainder.source_at = turn.source_at;
        turn.source.truncate(cut);
        let need = sentence_ends(&turn.source).len();
        for (goal, rest) in turn.goals.iter_mut().zip(&mut remainder.goals) {
            let Some(boundary) = translation_cut("", &goal.text, need) else {
                continue;
            };
            let tail = from_first_word(&goal.text[boundary..]);
            if !tail.is_empty() {
                rest.text = tail.to_owned();
                rest.at = goal.at;
                goal.text.truncate(boundary);
            }
        }
        self.upcoming = Some(remainder);
    }

    fn route_source(&mut self, now: Time, text: &str, effects: &mut Vec<Effect>) {
        let mut rest = text;
        while self.turn.source_closed.is_none() {
            let cut = if blank(rest) {
                None
            } else {
                source_cut(&self.turn.source, rest)
            };
            let Some(cut) = cut else {
                return self.append(now, Line::Source, rest, effects);
            };
            let (sentence, following) = rest.split_at(cut);
            self.append(now, Line::Source, sentence, effects);
            self.close_source(now, effects);
            if blank(following) {
                return;
            }
            rest = following;
        }
        self.append_upcoming(now, Line::Source, rest, effects);
    }

    fn route_translation(
        &mut self,
        now: Time,
        index: usize,
        text: &str,
        effects: &mut Vec<Effect>,
    ) {
        let turn = &self.turn;
        let line = Line::Target(index);
        if turn.goals[index].done {
            return self.append_upcoming(now, line, text, effects);
        }
        let cut = if turn.source_closed.is_none() || blank(text) {
            None
        } else {
            let need = sentence_ends(&turn.source).len();
            translation_cut(&turn.goals[index].text, text, need)
        };
        let Some(cut) = cut else {
            return self.append(now, line, text, effects);
        };
        let (sentence, following) = text.split_at(cut);
        self.append(now, line, sentence, effects);
        self.turn.goals[index].done = true;
        if !blank(following) {
            self.append_upcoming(now, line, following, effects);
        }
        self.try_finish(now, effects);
    }

    fn append_upcoming(&mut self, now: Time, line: Line, text: &str, effects: &mut Vec<Effect>) {
        if self.upcoming.is_none() && blank(text) {
            return;
        }
        let targets = self.places.len();
        let upcoming = self.upcoming.get_or_insert_with(|| Turn::new(targets));
        let known = upcoming.line(line);
        let text = if known.is_empty() {
            from_first_word(text)
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        if known.chars().count() + text.chars().count() > LONGEST_CAPTION {
            self.turn.finish_all(now);
            self.complete(now, effects);
            match line {
                _ if self.turn.source_closed.is_none() => self.append(now, line, text, effects),
                Line::Source => self.route_source(now, text, effects),
                Line::Target(index) => self.route_translation(now, index, text, effects),
            }
            return;
        }
        known.push_str(text);
        if !blank(text) {
            match line {
                Line::Source => upcoming.source_at = Some(now),
                Line::Target(index) => upcoming.goals[index].at = Some(now),
            }
            self.wake_soon(now);
        }
    }

    fn append(&mut self, now: Time, line: Line, text: &str, effects: &mut Vec<Effect>) {
        let mut predecessor = None;
        let mut rest = text;
        while !rest.is_empty() {
            let known = self.turn.line(line);
            let mut room = LONGEST_CAPTION.saturating_sub(known.chars().count());
            if known.is_empty() {
                rest = from_first_word(rest);
            } else if rest.chars().count() > room {
                let continuation = from_first_word(rest);
                if continuation.is_empty() {
                    known.push_str(first_chars(rest, room).0);
                    return;
                }
                predecessor = self.roll_over(now, effects);
                room = LONGEST_CAPTION;
                rest = continuation;
            }
            let (part, following) = first_chars(rest, room);
            rest = following;
            if part.is_empty() {
                return;
            }
            self.turn.line(line).push_str(part);
            if !blank(part) {
                self.turn.opened.get_or_insert(now);
                match line {
                    Line::Source => self.turn.source_at = Some(now),
                    Line::Target(index) => self.turn.goals[index].at = Some(now),
                }
                self.wake_soon(now);
                if self.turn.voice.is_none() {
                    self.begin(now, predecessor, effects);
                }
                self.show(now, effects);
            }
            if blank(rest) {
                return;
            }
            predecessor = self.roll_over(now, effects);
        }
    }

    fn roll_over(&mut self, now: Time, effects: &mut Vec<Effect>) -> Option<VoiceId> {
        let turn = &self.turn;
        let continuation = Turn {
            predecessor: turn.voice,
            source_closed: turn.source_closed,
            paused: turn.paused,
            goals: turn
                .goals
                .iter()
                .map(|goal| Goal {
                    done: goal.done,
                    ..Goal::default()
                })
                .collect(),
            ..Turn::default()
        };
        let finished = mem::replace(&mut self.turn, continuation);
        end(&finished, now, effects);
        finished.voice
    }

    fn begin(&mut self, now: Time, predecessor: Option<VoiceId>, effects: &mut Vec<Effect>) {
        let voice = VoiceId(self.voices);
        self.voices += 1;
        self.turn.voice = Some(voice);
        effects.push(Effect::Voiced(Voiced::Began {
            voice,
            continues: predecessor.or(self.turn.predecessor),
            source: Arc::clone(&self.languages.source),
            targets: Arc::clone(&self.languages.targets),
            at: now,
        }));
    }

    fn show(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let turn = &mut self.turn;
        let Some(voice) = turn.voice else {
            return;
        };
        turn.shown = true;
        effects.push(Effect::Voiced(Voiced::Text {
            voice,
            source: trimmed(&turn.source).into(),
            translations: turn
                .goals
                .iter()
                .map(|goal| trimmed(&goal.text).into())
                .collect(),
            at: now,
        }));
    }

    fn abandon(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Some(voice) = self.turn.voice.take() {
            effects.push(Effect::Voiced(Voiced::Ended {
                voice,
                end: VoiceEnd::Nothing,
                at: now,
            }));
        }
    }
}

pub(crate) fn is_refusal(cause: &Failure) -> bool {
    matches!(
        cause.category,
        FailureCategory::Authentication | FailureCategory::Authorization
    )
}

fn end(turn: &Turn, now: Time, effects: &mut Vec<Effect>) {
    if let Some(voice) = turn.voice {
        effects.push(Effect::Voiced(Voiced::Ended {
            voice,
            end: if turn.shown {
                VoiceEnd::Complete
            } else {
                VoiceEnd::Nothing
            },
            at: now,
        }));
    }
}
