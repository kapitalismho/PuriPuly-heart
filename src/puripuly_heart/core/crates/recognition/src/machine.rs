use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    BLOCK_MS, Block, Boundary, Heard, Interruption, Outcome, Position, RATE, Recognized,
    Recognizer, SegmentId, ServedStream, Server, SpeakerChange, SpeechId,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};

use crate::line::{End, Guess, Line, Segment, Tally, Work, end_of, without_outer_space};
use crate::service::{Manners, News, Order, Refusal, Speech, Terms};
use crate::status::{Phase, Status};
use crate::stream::Stream;

mod duties;
mod hearing;
mod news;

pub const WAITING_SEGMENTS: usize = 8;
pub const WAITING_MS: u64 = 12_000;
pub const HELD_SAMPLES: usize = 180 * RATE;
pub const ATTEMPTS: u8 = 3;
const FIRST_PAUSE_MS: u64 = 800;
const LONGEST_PAUSE_MS: u64 = 1_600;
const HANDOVER_MS: u64 = 7_000;
const JOINABLE_BLOCKS: u32 = 3;
pub const RELEASED_WITHIN_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub number: u64,
    pub recognizer: Arc<Recognizer>,
    pub terms: Terms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Now,
    WhenFinished,
}

#[derive(Clone, Debug)]
pub enum Event {
    Start,
    Stop(Stop),
    Choose(Arc<Choice>),
    Heard(Heard),
    Wanted { early: bool },
    Holding(Vec<SegmentId>),
    FreshSince(Option<Time>),
    News(SessionId, Box<News>),
    Tick,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Open(SessionId, Arc<Choice>),
    Order(SessionId, Order),
    Left {
        choice: Arc<Choice>,
        returning: bool,
    },
    Say(Recognized),
    Note(Note),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Note {
    Ready {
        session: SessionId,
        choice: Arc<Choice>,
        member: Option<Arc<str>>,
        after_ms: u64,
        resumes: bool,
    },
    FirstSound {
        segment: SegmentId,
        session: SessionId,
        choice: Arc<Choice>,
        since_end_ms: Option<u64>,
    },
    Closed(Closing),
    Retired {
        session: SessionId,
        choice: Arc<Choice>,
        cause: &'static str,
        resumes: bool,
    },
    Refused {
        choice: Arc<Choice>,
        failure: Failure,
        attempts: u8,
        next_in_ms: Option<u64>,
    },
    Recovered {
        choice: Arc<Choice>,
    },
    Unreleased {
        session: SessionId,
        choice: Arc<Choice>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Closing {
    pub speech: SpeechId,
    pub choice: Arc<Choice>,
    pub session: Option<SessionId>,
    pub outcome: Outcome,
    pub payloads: u64,
    pub samples: u64,
    pub content: u64,
    pub joined: usize,
    pub waited_ms: Option<u64>,
    pub result_ms: Option<u64>,
    pub open_ms: Option<u64>,
    pub recovering: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Power {
    Off,
    On,
    Finishing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Open,
    Last,
    Stuck,
    Finishing,
    Closing,
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sound {
    Nothing,
    From(Time),
    Broken,
}

#[derive(Clone, Debug, PartialEq)]
struct Session {
    id: SessionId,
    choice: Arc<Choice>,
    opened: Time,
    ready: Option<(Manners, Time)>,
    stream: u64,
    whole_from: u64,
    heard: Sound,
    busy: Vec<SegmentId>,
    useful: bool,
    stage: Stage,
    gone_by: Option<Time>,
    overdue: bool,
}

impl Session {
    fn current(&self) -> bool {
        matches!(self.stage, Stage::Open | Stage::Last | Stage::Stuck)
    }

    fn manners(&self) -> Option<&Manners> {
        self.ready.as_ref().map(|(manners, _)| manners)
    }

    fn ends_at(&self) -> Option<Time> {
        let longest = self.manners()?.longest_session?;
        Some(self.opened.after(milliseconds(longest)))
    }

    fn last_work_at(&self) -> Option<Time> {
        let manners = self.manners()?;
        let longest = milliseconds(manners.longest_session?);
        let handover = HANDOVER_MS + milliseconds(manners.final_within);
        Some(self.opened.after(longest - handover.min(longest / 2)))
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Relief {
    None,
    Pause(Time),
    Rest(Time),
    GivenUp,
}

#[derive(Clone, Debug, PartialEq)]
struct Trouble {
    choice: Arc<Choice>,
    attempts: u8,
    relief: Relief,
    exhausted: bool,
    failure: Option<Failure>,
}

#[derive(Clone, Debug, PartialEq)]
struct Sent {
    member: Option<Arc<str>>,
    up_to: Position,
}

#[derive(Clone, Debug)]
struct Used {
    choice: Arc<Choice>,
    continuous: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct Machine {
    channel: Channel,
    power: Power,
    returning: bool,
    chosen: Option<Arc<Choice>>,
    next: Option<Arc<Choice>>,
    lines: VecDeque<Line>,
    streams: VecDeque<Stream>,
    sessions: Vec<Session>,
    opened: u64,
    stream: u64,
    trouble: Option<Trouble>,
    early: bool,
    holding: Vec<SegmentId>,
    open: Option<SegmentId>,
    voiced: bool,
    muted: bool,
    active: Time,
    reached: Position,
    streamed_to: Position,
    voiced_to: Option<Time>,
    fresh_since: Option<Time>,
    cut: bool,
    serving: Option<Server>,
    broken: Option<Sent>,
    used: Vec<Used>,
    effects: Vec<Effect>,
}

impl Machine {
    pub fn new(channel: Channel) -> Self {
        Self {
            channel,
            power: Power::Off,
            returning: false,
            chosen: None,
            next: None,
            lines: VecDeque::new(),
            streams: VecDeque::new(),
            sessions: Vec::new(),
            opened: 0,
            stream: 0,
            trouble: None,
            early: false,
            holding: Vec::new(),
            open: None,
            voiced: false,
            muted: false,
            active: Time::ZERO,
            reached: Position::default(),
            streamed_to: Position::default(),
            voiced_to: None,
            fresh_since: None,
            cut: false,
            serving: None,
            broken: None,
            used: Vec::new(),
            effects: Vec::new(),
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        match event {
            Event::Start => {
                self.power = Power::On;
                self.active = now;
                self.trouble = None;
            }
            Event::Stop(stop) => self.stop(now, stop),
            Event::Choose(choice) => {
                if self.open.is_some() {
                    self.next = Some(choice);
                } else {
                    self.choose(choice);
                }
            }
            Event::Heard(heard) => {
                if self.power == Power::On {
                    self.heard(now, heard);
                }
            }
            Event::Wanted { early } => {
                if std::mem::replace(&mut self.early, early) != early
                    && let Some(session) = self.current()
                {
                    let session = session.id;
                    self.order(session, Order::Wanted { early });
                }
            }
            Event::Holding(segments) => {
                self.holding = segments;
                self.take_back_joins();
            }
            Event::FreshSince(since) => self.fresh_since = since,
            Event::News(session, news) => self.news(now, session, *news),
            Event::Tick => {}
        }
        self.advance(now);
        std::mem::take(&mut self.effects)
    }

    pub fn status(&self) -> Status {
        let trouble = self
            .trouble
            .as_ref()
            .filter(|trouble| self.chosen.as_ref() == Some(&trouble.choice));
        let attempts = trouble.map_or(0, |trouble| trouble.attempts);
        let phase = if self.power != Power::On {
            if self.is_off() {
                Phase::Off
            } else {
                Phase::Stopping
            }
        } else {
            match trouble.map(|trouble| &trouble.relief) {
                Some(Relief::GivenUp) => Phase::Failed,
                Some(Relief::Rest(until)) => Phase::Resting { until: *until },
                _ => match self
                    .current()
                    .filter(|session| self.chosen.as_ref() == Some(&session.choice))
                {
                    Some(session) if session.ready.is_some() => Phase::Ready,
                    None if self.wanted().is_none() => Phase::Idle,
                    _ if trouble.is_some() => Phase::Reconnecting,
                    _ => Phase::Connecting,
                },
            }
        };
        Status {
            recognizer: self.chosen.as_ref().map(|choice| choice.recognizer.clone()),
            phase,
            attempts,
            failure: trouble.and_then(|trouble| trouble.failure.clone()),
        }
    }

    pub fn next_wake(&self) -> Option<Time> {
        let relief = self.trouble.as_ref().and_then(|trouble| {
            match (
                &trouble.relief,
                self.wanted().as_ref() == Some(&trouble.choice),
            ) {
                (Relief::Rest(until), _) | (Relief::Pause(until), true) => Some(*until),
                _ => None,
            }
        });
        let session = self.current().and_then(|session| match &session.ready {
            None => session
                .choice
                .terms
                .ready_within
                .map(|within| session.opened.after(milliseconds(within))),
            Some(_) => [self.idle_at(session), session.ends_at()]
                .into_iter()
                .flatten()
                .min(),
        });
        self.lines
            .iter()
            .filter_map(|line| match self.waiting(line) {
                Some(segment) => segment.end.map(|end| end.at.after(WAITING_MS)),
                None => line.unresolved().and_then(|segment| segment.due),
            })
            .chain(self.sessions.iter().filter_map(|session| session.gone_by))
            .chain(relief)
            .chain(session)
            .min()
    }

    fn is_off(&self) -> bool {
        self.power != Power::On
            && self.lines.is_empty()
            && self.sessions.iter().all(|session| session.overdue)
    }

    pub fn may_use(&self, choice: &Arc<Choice>) -> bool {
        self.chosen.as_ref() == Some(choice)
            || self.next.as_ref() == Some(choice)
            || self.used.iter().any(|used| used.choice == *choice)
            || self.lines.iter().any(|line| line.choice == *choice)
            || self.streams.iter().any(|stream| stream.choice == *choice)
    }

    fn choose(&mut self, choice: Arc<Choice>) {
        self.next = None;
        self.chosen = Some(choice);
        for stream in &mut self.streams {
            stream.settle_ordered();
        }
    }

    fn stop(&mut self, now: Time, stop: Stop) {
        self.returning = stop == Stop::WhenFinished;
        self.power = match stop {
            Stop::Now => Power::Off,
            Stop::WhenFinished => Power::Finishing,
        };
        let open = self.open.take();
        self.voiced = false;
        if let Some(open) = open
            && let Some(line) = self.line_of(open)
        {
            line.forced = true;
            line.close(Outcome::Cancelled);
            let choice = line.choice.clone();
            self.break_off(open, &choice);
        }
        for line in &mut self.lines {
            if stop == Stop::Now {
                line.forced = true;
                if line.outcome.is_none() {
                    line.close(Outcome::Cancelled);
                }
            }
        }
        if let Some(choice) = self.next.take() {
            self.choose(choice);
        }
        if stop == Stop::Now {
            self.trouble = None;
            self.streams.clear();
            for index in 0..self.sessions.len() {
                if !matches!(self.sessions[index].stage, Stage::Closing | Stage::Lost) {
                    self.close(now, index, "stopped");
                }
            }
        }
        self.active = now;
    }

    fn advance(&mut self, now: Time) {
        self.drop_idle_streams();
        self.make_room();
        self.expire(now);
        self.end_overdue(now);
        self.end_unreleased(now);
        self.relieve(now);
        self.give(now);
        self.end_streamed();
        self.retire(now);
        self.connect(now);
        self.tell_serving();
        self.tell(now);
        self.leave();
    }

    fn tell_serving(&mut self) {
        let server = self.current().and_then(|session| {
            let manners = session.manners()?;
            let provider = &session.choice.recognizer.provider;
            Some(Server {
                service: manners.member.as_ref().unwrap_or(provider).clone(),
                stream: manners.continuous.then_some(ServedStream {
                    from_number: session.whole_from,
                    heard_from: match session.heard {
                        Sound::From(since) => Some(since),
                        Sound::Nothing | Sound::Broken => None,
                    },
                }),
            })
        });
        if server != self.serving {
            self.serving.clone_from(&server);
            self.say(Recognized::Serving {
                channel: self.channel,
                server,
            });
        }
    }

    fn wanted(&self) -> Option<Arc<Choice>> {
        let waiting = self.lines.iter().find_map(|line| {
            let segment = line.unresolved()?;
            (segment.session.is_none() && self.is_continuous(&line.choice) != Some(true))
                .then_some(&line.choice)
        });
        let streaming = self.streams.front().filter(|stream| {
            self.is_continuous(&stream.choice) == Some(true)
                && (self.power == Power::On || self.awaits(&stream.choice))
                && self.unheard(stream)
        });
        let choice = match (waiting, streaming) {
            (Some(waiting), Some(stream)) if self.chosen.as_ref() == Some(&stream.choice) => {
                Some(waiting)
            }
            (_, Some(stream)) => Some(&stream.choice),
            (Some(waiting), None) => Some(waiting),
            (None, None) => self.chosen.as_ref().filter(|choice| {
                self.power == Power::On
                    && choice.terms.opens_at_start
                    && !self.owes_any()
                    && !self
                        .trouble
                        .as_ref()
                        .is_some_and(|trouble| trouble.choice == **choice && trouble.exhausted)
            }),
        }?;
        Some(choice.clone())
    }

    fn idle_at(&self, session: &Session) -> Option<Time> {
        let idle = session.manners()?.closes_when_idle?;
        let busy = self.open.is_some()
            || self.wanted().is_some()
            || self
                .lines
                .iter()
                .any(|line| line.unresolved().is_some() || unit_of(line, session.id));
        (!busy).then(|| self.active.after(milliseconds(idle)))
    }

    fn unheard(&self, stream: &Stream) -> bool {
        stream.unordered()
            || stream.unsent()
                && !self.sessions.iter().any(|session| {
                    Some(session.id) == stream.session() && session.stage != Stage::Lost
                })
    }

    fn awaits(&self, choice: &Arc<Choice>) -> bool {
        self.lines
            .iter()
            .any(|line| line.choice == *choice && line.unresolved().is_some())
    }

    fn owes(&self, session: SessionId) -> bool {
        self.lines
            .iter()
            .filter_map(Line::unresolved)
            .any(|segment| segment.session == Some(session))
    }

    fn owes_any(&self) -> bool {
        self.lines
            .iter()
            .filter_map(Line::unresolved)
            .any(|segment| segment.session.is_some())
    }

    fn is_continuous(&self, choice: &Arc<Choice>) -> Option<bool> {
        self.used
            .iter()
            .find(|used| used.choice == *choice)?
            .continuous
    }

    fn current(&self) -> Option<&Session> {
        self.sessions.iter().find(|session| session.current())
    }

    fn current_mut(&mut self) -> Option<&mut Session> {
        self.sessions.iter_mut().find(|session| session.current())
    }

    fn line_of(&mut self, segment: SegmentId) -> Option<&mut Line> {
        self.lines
            .iter_mut()
            .rfind(|line| line.speech == SpeechId::Segment(segment))
    }

    fn order(&mut self, session: SessionId, order: Order) {
        self.effects.push(Effect::Order(session, order));
    }

    fn say(&mut self, recognized: Recognized) {
        self.effects.push(Effect::Say(recognized));
    }

    fn note(&mut self, note: Note) {
        self.effects.push(Effect::Note(note));
    }
}

fn unit_of(line: &Line, id: SessionId) -> bool {
    line.outcome.is_none() && matches!(line.work, Work::Unit { session, .. } if session == id)
}

fn end_order(
    segment: SegmentId,
    boundary: Boundary,
    silence_ms: u64,
    length_ms: u64,
    at: Time,
) -> Order {
    Order::End {
        segment,
        boundary,
        silence_ms,
        length_ms,
        expires: at.after(WAITING_MS),
    }
}

fn failure(choice: &Choice, operation: &str, cause: &str, category: FailureCategory) -> Failure {
    Failure::new("provider.stt", operation, &format!("stt.{cause}"), category)
        .with("provider", choice.recognizer.provider.as_ref())
        .with("recognition_cause", cause)
}

fn unreleased(choice: &Choice) -> Failure {
    failure(
        choice,
        "close",
        "provider_resource_quarantined",
        FailureCategory::Unavailable,
    )
}

fn milliseconds(duration: Duration) -> u64 {
    duration.as_millis() as u64
}
