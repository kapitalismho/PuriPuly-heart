use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, LanguageRun, Position, RATE, SegmentId, SourceLanguage, Transcript,
};
use puripuly_base::{Channel, Time};
use puripuly_recognition::Order;

use crate::catalog::{self, Model};
use crate::desk::{Answer, Heard, JobId, TenantId, Trouble};
use crate::early::{self, Pause, Speed};

const JOINED_LIMIT: usize = 12 * RATE;

pub type Sound = Arc<Vec<f32>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    pub model: Model,
    pub channel: Channel,
    pub hint: Option<Arc<str>>,
    detects: bool,
    joins: bool,
}

impl Task {
    pub fn new(model: Model, channel: Channel, language: &SourceLanguage) -> Self {
        let (language, detects) = catalog::source(language);
        let hint = catalog::hint(model, language, detects);
        Self {
            joins: catalog::joins(model, channel, detects, hint.as_deref()),
            model,
            channel,
            hint,
            detects,
        }
    }

    fn transcript(&self, heard: &Heard) -> Transcript {
        let text: Arc<str> = heard.text.trim().into();
        let language = heard
            .language
            .as_deref()
            .map(str::trim)
            .filter(|language| !language.is_empty());
        let whole = LanguageRun {
            text: 0..text.len(),
            language: language.unwrap_or_default().into(),
        };
        let runs =
            self.channel == Channel::Peer && self.detects && language.is_some() && !text.is_empty();
        let hint = self.hint.as_deref().unwrap_or_default();
        Transcript {
            languages: if runs { [whole].into() } else { [].into() },
            detected: language
                .filter(|language| catalog::primary(language) != catalog::primary(hint))
                .map(Arc::from),
            text,
            ..Transcript::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Order(Order),
    Started(JobId),
    Answer(JobId, Answer),
    Evicted(Trouble),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Submit {
        job: JobId,
        sound: Sound,
        expires: Time,
        preview: bool,
    },
    Withdraw(JobId),
    Sent {
        segment: SegmentId,
        up_to: Position,
    },
    Guess {
        segment: SegmentId,
        transcript: Transcript,
        early: bool,
    },
    Closed {
        segment: SegmentId,
        end: End,
        joined: Vec<SegmentId>,
    },
    Decoded(Attempt),
    Leave,
}

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    Final(Transcript),
    Empty,
    Suppressed,
    Failed(Trouble),
    Expired,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attempt {
    pub segment: SegmentId,
    pub audio_ms: f64,
    pub decode_ms: u64,
    pub queue_ms: u64,
    pub worker: Option<Duration>,
    pub result: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
struct Open {
    segment: SegmentId,
    from: Position,
    to: Position,
    opened: Option<Time>,
    hangover_ms: u64,
    sound: Vec<f32>,
    content: usize,
    silence: usize,
    resumed: usize,
    attempts: u8,
    pause: Pause,
    guess: Option<Guess>,
    earlier: Vec<SegmentId>,
}

#[derive(Clone, Debug, PartialEq)]
struct Guess {
    job: JobId,
    audio: usize,
    found: Option<(Transcript, Attempt)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Ended {
    segment: SegmentId,
    to: Position,
    sent: bool,
    expires: Time,
    state: State,
}

#[derive(Clone, Debug, PartialEq)]
enum State {
    Decoding {
        job: JobId,
        audio: usize,
        joined: Vec<SegmentId>,
        own: Sound,
    },
    Done {
        end: End,
        joined: Vec<SegmentId>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Seat {
    tenant: TenantId,
    task: Task,
    numbered: u64,
    speed: Speed,
    wanted: bool,
    open: Option<Open>,
    ended: VecDeque<Ended>,
    kept: VecDeque<(SegmentId, Sound)>,
    finishing: bool,
    left: bool,
}

impl Seat {
    pub fn new(tenant: TenantId, task: Task) -> Self {
        Self {
            tenant,
            task,
            numbered: 0,
            speed: Speed::default(),
            wanted: false,
            open: None,
            ended: VecDeque::new(),
            kept: VecDeque::new(),
            finishing: false,
            left: false,
        }
    }

    pub fn left(&self) -> bool {
        self.left
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        if self.left {
            return effects;
        }
        match event {
            Event::Order(order) => self.ordered(now, order, &mut effects),
            Event::Started(job) => {
                let mut ended = self.ended.iter_mut();
                if let Some(ended) = ended.find(|ended| !ended.sent && ended.waits_for(job)) {
                    ended.sent = true;
                    effects.push(Effect::Sent {
                        segment: ended.segment,
                        up_to: ended.to,
                    });
                }
            }
            Event::Answer(job, answer) => self.answered(job, answer, &mut effects),
            Event::Evicted(trouble) => {
                self.left = true;
                let failed = |segment| Effect::Closed {
                    segment,
                    end: End::Failed(trouble.clone()),
                    joined: Vec::new(),
                };
                for ended in self.ended.drain(..) {
                    effects.push(match ended.state {
                        State::Done { end, joined } => Effect::Closed {
                            segment: ended.segment,
                            end,
                            joined,
                        },
                        State::Decoding { .. } => failed(ended.segment),
                    });
                }
                effects.extend(self.open.take().map(|open| failed(open.segment)));
                return effects;
            }
        }
        while let Some(State::Done { .. }) = self.ended.front().map(|ended| &ended.state) {
            if let Some(Ended {
                segment,
                state: State::Done { end, joined },
                ..
            }) = self.ended.pop_front()
            {
                effects.push(Effect::Closed {
                    segment,
                    end,
                    joined,
                });
            }
        }
        if self.finishing && self.ended.is_empty() && !self.left {
            self.left = true;
            effects.push(Effect::Leave);
        }
        effects
    }

    fn ordered(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Wanted { early } => self.wanted = early,
            Order::Begin {
                segment,
                from,
                ends_after_ms,
            } => {
                self.open = Some(Open {
                    segment,
                    from,
                    to: from,
                    opened: None,
                    hangover_ms: ends_after_ms,
                    sound: Vec::new(),
                    content: 0,
                    silence: 0,
                    resumed: 0,
                    attempts: 0,
                    pause: Pause::default(),
                    guess: None,
                    earlier: Vec::new(),
                });
            }
            Order::Sound {
                segment: Some(segment),
                block,
            } => {
                if self
                    .open
                    .as_ref()
                    .is_some_and(|open| open.segment == segment)
                {
                    self.hear(now, &block, effects);
                }
            }
            Order::Join { segment, earlier } => self.join(segment, earlier, effects),
            Order::End {
                segment,
                boundary,
                expires,
                ..
            } => {
                if let Some(open) = self.open.take_if(|open| open.segment == segment) {
                    self.end(open, boundary, expires, effects);
                }
            }
            Order::Finish => {
                self.finishing = true;
                if let Some(guess) = self.open.take().and_then(|open| open.guess) {
                    withdraw(&guess, effects);
                }
            }
            Order::Close => {
                self.left = true;
                effects.push(Effect::Leave);
            }
            Order::Sound { segment: None, .. } | Order::Interrupted(_) => {}
        }
    }

    fn hear(&mut self, now: Time, block: &Block, effects: &mut Vec<Effect>) {
        let Some(open) = &mut self.open else {
            return;
        };
        let length = block.samples.len();
        open.sound.extend_from_slice(&block.samples);
        open.to = Position(block.at.0 + length as u64);
        if block.at < open.from {
            return;
        }
        let opened = *open
            .opened
            .get_or_insert(Time(block.heard.0.saturating_sub(milliseconds(length))));
        let before = open.content;
        open.content += length;
        open.pause.hear(block);
        let budget = match self.task.channel {
            Channel::Peer => {
                let due = samples(early::PREVIEW_MS);
                let crossed = before < due && open.content >= due;
                let age = milliseconds(open.content).max(now.since(opened));
                (self.wanted && crossed && block.voiced && age < early::PREVIEW_DUE_MS)
                    .then(|| early::PREVIEW_DUE_MS - age)
            }
            Channel::Own if block.voiced => {
                open.silence = 0;
                if open.attempts > 0 {
                    open.resumed += length;
                    if let Some(guess) = open.guess.take() {
                        withdraw(&guess, effects);
                        if guess.found.is_some() {
                            effects.push(Effect::Guess {
                                segment: open.segment,
                                transcript: Transcript::default(),
                                early: true,
                            });
                        }
                    }
                }
                None
            }
            Channel::Own => {
                let quiet = open.silence;
                open.silence += length;
                let pause = samples(early::PAUSE_MS);
                let paused = quiet < pause && open.silence >= pause;
                let alone = self.ended.is_empty();
                (paused && alone && self.wanted && open.may_guess()).then(|| {
                    open.attempts += 1;
                    open.resumed = 0;
                    open.pause.recognized_so_far();
                    early::pause_budget(open.hangover_ms, milliseconds(open.silence))
                })
            }
        };
        let Some(budget) = budget else {
            return;
        };
        let audio = open.sound.len();
        let task = &self.task;
        if self
            .speed
            .has_room(task.model, task.channel, audio_ms(audio), budget)
        {
            let job = JobId {
                tenant: self.tenant,
                number: self.numbered,
            };
            self.numbered += 1;
            open.guess = Some(Guess {
                job,
                audio,
                found: None,
            });
            effects.push(Effect::Submit {
                job,
                sound: Arc::new(open.sound.clone()),
                expires: now.after(budget),
                preview: true,
            });
        }
    }

    fn end(
        &mut self,
        mut open: Open,
        boundary: Boundary,
        expires: Time,
        effects: &mut Vec<Effect>,
    ) {
        let own = Arc::new(open.sound);
        let together = self.together(&open.earlier, &own);
        self.keep(open.segment, &own);
        let guess = open.guess.take();
        let sure = together.is_none()
            && self.task.channel == Channel::Own
            && boundary == Boundary::Silence
            && open.pause.only_silence_followed();
        let state = match guess {
            Some(Guess {
                found: Some((transcript, attempt)),
                ..
            }) if sure && has_words(&transcript.text) => {
                effects.push(Effect::Sent {
                    segment: open.segment,
                    up_to: open.to,
                });
                effects.push(Effect::Decoded(Attempt {
                    result: "early",
                    ..attempt
                }));
                State::Done {
                    end: End::Final(transcript),
                    joined: Vec::new(),
                }
            }
            guess => {
                if let Some(guess) = guess {
                    withdraw(&guess, effects);
                }
                let (sound, joined) = together.unwrap_or_else(|| (own.clone(), Vec::new()));
                self.decode(sound, own, joined, expires, effects)
            }
        };
        self.ended.push_back(Ended {
            segment: open.segment,
            to: open.to,
            sent: matches!(state, State::Done { .. }),
            expires,
            state,
        });
    }

    fn decode(
        &mut self,
        sound: Sound,
        own: Sound,
        joined: Vec<SegmentId>,
        expires: Time,
        effects: &mut Vec<Effect>,
    ) -> State {
        let job = JobId {
            tenant: self.tenant,
            number: self.numbered,
        };
        self.numbered += 1;
        let audio = sound.len();
        effects.push(Effect::Submit {
            job,
            sound,
            expires,
            preview: false,
        });
        State::Decoding {
            job,
            audio,
            joined,
            own,
        }
    }

    fn join(&mut self, segment: SegmentId, earlier: Vec<SegmentId>, effects: &mut Vec<Effect>) {
        if !self.task.joins {
            return;
        }
        if let Some(open) = self.open.as_mut().filter(|open| open.segment == segment) {
            open.earlier = earlier;
            return;
        }
        let withdrawn = self.ended.iter().position(|ended| {
            ended.segment == segment
                && earlier.is_empty()
                && matches!(&ended.state, State::Decoding { joined, .. } if !joined.is_empty())
        });
        if let Some(index) = withdrawn {
            self.alone(index, true, effects);
        }
    }

    fn alone(&mut self, index: usize, running: bool, effects: &mut Vec<Effect>) {
        let expires = self.ended[index].expires;
        if let State::Decoding { job, own, .. } = &self.ended[index].state {
            if running {
                effects.push(Effect::Withdraw(*job));
            }
            let own = own.clone();
            self.ended[index].state = self.decode(own.clone(), own, Vec::new(), expires, effects);
        }
    }

    fn together(&self, earlier: &[SegmentId], own: &Sound) -> Option<(Sound, Vec<SegmentId>)> {
        let first = earlier.first()?;
        let from = self.kept.iter().position(|(kept, _)| kept == first)?;
        let parts = || self.kept.iter().skip(from);
        let known = earlier
            .iter()
            .all(|segment| parts().any(|(kept, _)| kept == segment));
        let length = parts().map(|(_, sound)| sound.len()).sum::<usize>() + own.len();
        if !known || length > JOINED_LIMIT {
            return None;
        }
        let mut sound = Vec::with_capacity(length);
        for (_, part) in parts() {
            sound.extend_from_slice(part);
        }
        sound.extend_from_slice(own);
        Some((
            Arc::new(sound),
            parts().map(|(segment, _)| *segment).collect(),
        ))
    }

    fn keep(&mut self, segment: SegmentId, sound: &Sound) {
        if !self.task.joins {
            return;
        }
        self.kept.push_back((segment, sound.clone()));
        let mut length: usize = self.kept.iter().map(|(_, sound)| sound.len()).sum();
        while length > JOINED_LIMIT
            && let Some((_, dropped)) = self.kept.pop_front()
        {
            length -= dropped.len();
        }
    }

    fn answered(&mut self, job: JobId, answer: Answer, effects: &mut Vec<Effect>) {
        if self
            .open
            .as_ref()
            .and_then(|open| open.guess.as_ref())
            .is_some_and(|guess| guess.job == job)
        {
            self.guessed(answer, effects);
            return;
        }
        let Some(index) = self.ended.iter().position(|ended| ended.waits_for(job)) else {
            return;
        };
        let State::Decoding { audio, joined, .. } = &mut self.ended[index].state else {
            return;
        };
        let audio_ms = audio_ms(*audio);
        let mut joined = std::mem::take(joined);
        let segment = self.ended[index].segment;
        let end = match answer {
            Answer::Heard {
                heard,
                decode_ms,
                queue_ms,
            } => {
                self.speed.learn(decode_ms, audio_ms);
                effects.push(Effect::Decoded(Attempt {
                    segment,
                    audio_ms,
                    decode_ms,
                    queue_ms,
                    worker: Some(heard.took),
                    result: "success",
                }));
                let transcript = self.task.transcript(&heard);
                let invented = self.task.model.invented(&transcript.text);
                if !joined.is_empty() && (invented || !has_words(&transcript.text)) {
                    self.alone(index, false, effects);
                    return;
                }
                if invented {
                    End::Suppressed
                } else if transcript.text.is_empty() {
                    End::Empty
                } else {
                    End::Final(transcript)
                }
            }
            Answer::Failed {
                trouble,
                decode_ms,
                queue_ms,
            } => {
                effects.push(Effect::Decoded(Attempt {
                    segment,
                    audio_ms,
                    decode_ms,
                    queue_ms,
                    worker: None,
                    result: "failure",
                }));
                End::Failed(trouble)
            }
            Answer::Expired | Answer::Skipped => End::Expired,
        };
        if !matches!(end, End::Final(_)) {
            joined.clear();
        }
        self.ended[index].state = State::Done { end, joined };
    }

    fn guessed(&mut self, answer: Answer, effects: &mut Vec<Effect>) {
        let Some(open) = &mut self.open else {
            return;
        };
        let guess = open.guess.take();
        if let (
            Some(mut guess),
            Answer::Heard {
                heard,
                decode_ms,
                queue_ms,
            },
        ) = (guess, answer)
        {
            let own = self.task.channel == Channel::Own;
            let audio_ms = audio_ms(guess.audio);
            if own {
                self.speed.learn(decode_ms, audio_ms);
            }
            let transcript = self.task.transcript(&heard);
            if transcript.text.is_empty() || self.task.model.invented(&transcript.text) {
                return;
            }
            effects.push(Effect::Guess {
                segment: open.segment,
                transcript: transcript.clone(),
                early: own,
            });
            guess.found = Some((
                transcript,
                Attempt {
                    segment: open.segment,
                    audio_ms,
                    decode_ms,
                    queue_ms,
                    worker: Some(heard.took),
                    result: "early",
                },
            ));
            open.guess = Some(guess);
        }
    }
}

impl Ended {
    fn waits_for(&self, asked: JobId) -> bool {
        matches!(&self.state, State::Decoding { job, .. } if *job == asked)
    }
}

impl Open {
    fn may_guess(&self) -> bool {
        let silence = milliseconds(self.silence);
        self.attempts < early::ATTEMPTS
            && self.hangover_ms >= early::SHORTEST_HANGOVER_MS
            && silence + early::LEFT_AFTER_PAUSE_MS <= self.hangover_ms
            && self.content >= self.silence + samples(early::SHORTEST_SPEECH_MS)
            && (self.attempts == 0 || self.resumed >= samples(early::SHORTEST_SPEECH_MS))
            && self.content <= samples(early::LONGEST_SPEECH_MS)
    }
}

fn withdraw(guess: &Guess, effects: &mut Vec<Effect>) {
    if guess.found.is_none() {
        effects.push(Effect::Withdraw(guess.job));
    }
}

fn has_words(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn samples(milliseconds: u64) -> usize {
    milliseconds as usize * RATE / 1000
}

fn milliseconds(samples: usize) -> u64 {
    (samples * 1000 / RATE) as u64
}

fn audio_ms(samples: usize) -> f64 {
    samples as f64 * 1000.0 / RATE as f64
}
