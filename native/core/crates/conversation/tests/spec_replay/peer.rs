use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use puripuly_base::speech::{
    Outcome, Recognized, Recognizer, SegmentId, SpeakerChange, SpeechId, Transcript,
};
use puripuly_base::{Channel, Seen, TargetState, Time, TurnId};
use puripuly_conversation::{Conversation, Effect, Event, Kind, Limits, Settings, Ticket};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

use crate::common::{
    SERVICE, began, closed, conversation, ended, failure, guess, languages, recognizer, runs, said,
    segment, settings,
};

const LONG: i64 = 1_000;
const FINISHED: i64 = 10_000;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Told {
    text: Vec<i64>,
    result: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Request {
    id: i64,
    piece: i64,
    kind: String,
    text: Vec<i64>,
    context: Vec<Told>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Shown {
    text: Vec<i64>,
    result: i64,
    preview: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Line {
    id: i64,
    text: Vec<i64>,
    result: i64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    open: BTreeSet<Request>,
    screen: BTreeMap<i64, Shown>,
    lines: Vec<Line>,
}

struct World {
    conversation: Conversation,
    settings: Settings,
    recognizer: Arc<Recognizer>,
    now: Time,
    begun: u64,
    segments: VecDeque<SegmentId>,
    tickets: Vec<Ticket>,
    open: BTreeSet<Request>,
    screen: BTreeMap<i64, Shown>,
    lines: Vec<Line>,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            open: world.open.clone(),
            screen: world.screen.clone(),
            lines: world.lines.clone(),
        })
    }
}

fn word(number: i64) -> String {
    let long = "x".repeat(if number % FINISHED >= LONG { 110 } else { 0 });
    let end = if number >= FINISHED { "." } else { "" };
    format!("W{}{long}{end}", number % LONG)
}

fn text(speech: u64, count: i64, ending: i64) -> String {
    let words = (1..=count).map(|place| {
        let ending = if place == count { ending } else { 0 };
        word(speech as i64 * 10 + place + ending)
    });
    words.collect::<Vec<_>>().join(" ")
}

fn numbers(text: &str) -> Vec<i64> {
    let number = |word: &str| {
        let digits = word.trim_matches(|character: char| !character.is_ascii_digit());
        let number: i64 = digits.parse().expect("every model word has a number");
        let long = if word.contains('x') { LONG } else { 0 };
        let finished = if word.ends_with('.') { FINISHED } else { 0 };
        number + long + finished
    };
    text.split_whitespace().map(number).collect()
}

fn answer(text: &str) -> i64 {
    text.parse().expect("every answer is a number")
}

fn result(state: &TargetState) -> i64 {
    match state {
        TargetState::Ready(text) => answer(text),
        TargetState::Failed => -1,
        TargetState::Expired => -2,
        TargetState::SourceOnly => -3,
        TargetState::Pending | TargetState::Cancelled => -4,
    }
}

fn kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Preview => "preview",
        Kind::Final => "final",
        Kind::Continuation => "continuation",
        Kind::Repair => "repair",
    }
}

fn number(turn: TurnId) -> i64 {
    turn.0 as i64
}

impl World {
    fn new(corrects: bool) -> Self {
        let settings = settings(&["en"]);
        let limits = Limits {
            pieces: 2,
            ..Limits::default()
        };
        let provider = if corrects {
            "elevenlabs_scribe"
        } else {
            "soniox"
        };
        Self {
            conversation: conversation(&settings, limits),
            settings,
            recognizer: recognizer(provider, "en"),
            now: Time::ZERO,
            begun: 0,
            segments: VecDeque::new(),
            tickets: Vec::new(),
            open: BTreeSet::new(),
            screen: BTreeMap::new(),
            lines: Vec::new(),
        }
    }

    fn corrects(&self) -> bool {
        &*self.recognizer.provider == "elevenlabs_scribe"
    }

    fn send(&mut self, event: Event) {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    self.tickets.push(request.ticket);
                    let context = request.context.iter().map(|entry| Told {
                        text: numbers(&entry.source.text),
                        result: entry
                            .translations
                            .iter()
                            .find(|told| told.language == request.target)
                            .map_or(0, |told| answer(&told.text)),
                    });
                    self.open.insert(Request {
                        id: self.tickets.len() as i64,
                        piece: if request.kind == Kind::Preview {
                            0
                        } else {
                            number(request.turn)
                        },
                        kind: kind(request.kind).to_owned(),
                        text: numbers(&request.source.text),
                        context: context.collect(),
                    });
                }
                Effect::StopTranslation(ticket) => {
                    let known = self.tickets.iter().position(|known| *known == ticket);
                    let id = known.expect("only what was asked is stopped") as i64 + 1;
                    self.open.retain(|request| request.id != id);
                }
                Effect::Piece(piece) => {
                    for absorbed in &piece.absorbs {
                        self.screen.remove(&number(*absorbed));
                    }
                    let shown = Shown {
                        text: numbers(&piece.source.text),
                        result: piece.translation.as_deref().map_or(0, answer),
                        preview: piece.preview,
                    };
                    self.screen.insert(number(piece.id), shown);
                }
                Effect::PieceGone(piece) => {
                    self.screen.remove(&number(piece));
                }
                Effect::Turn(turn) => {
                    let line = Line {
                        id: number(turn.id),
                        text: numbers(&turn.source.text),
                        result: result(&turn.targets[0].state),
                    };
                    let place = |id: TurnId| self.lines.iter().position(|l| l.id == number(id));
                    match (place(turn.id), turn.after.and_then(place)) {
                        (Some(known), _) => self.lines[known] = line,
                        (None, Some(before)) => self.lines.insert(before + 1, line),
                        (None, None) => self.lines.push(line),
                    }
                }
                Effect::Withdrawn(turn) => self.lines.retain(|line| line.id != number(turn)),
                _ => {}
            }
        }
    }

    fn transcript(&self, text: &str, labels: &[i64]) -> Transcript {
        let names = labels.iter().map(|label| match label {
            0 => None,
            1 => Some("a"),
            2 => Some("b"),
            _ => Some("c"),
        });
        let mut transcript = said(text);
        if self.corrects() {
            transcript.speakers = runs(text, &names.collect::<Vec<_>>());
        }
        transcript
    }

    fn pass(&mut self, time: u64) {
        self.now = self.now.after(time * 100);
        self.send(Event::Tick);
    }

    fn see(&mut self, piece: i64, seen: Seen) {
        self.send(Event::Seen {
            piece: TurnId(piece as u64),
            seen,
        });
    }
}

impl Driver for World {
    type State = Visible;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(corrects: bool) => *self = World::new(corrects),
            begin => {
                self.begun += 1;
                let segment = segment(Channel::Peer, self.begun);
                self.segments.push_back(segment);
                self.send(began(segment, &self.recognizer, self.now));
            },
            end => {
                let segment = *self.segments.back().expect("someone speaks");
                self.send(ended(segment, self.now));
            },
            recognitionGuesses(speech: u64, count: i64) => {
                let segment = segment(Channel::Peer, speech);
                self.send(guess(segment, &self.recognizer, &text(speech, count, 0), 0, false, self.now));
            },
            recognitionHears(ending: i64, labels: Vec<i64>) => {
                let segment = self.segments.pop_front().expect("a segment is open");
                let text = if self.corrects() {
                    text(segment.number, 3, FINISHED)
                } else {
                    text(segment.number, 2, ending)
                };
                let words = Outcome::Final(self.transcript(&text, &labels));
                self.send(closed(segment, &self.recognizer, words, self.now));
            },
            closeEmpty => {
                let segment = self.segments.pop_front().expect("a segment is open");
                self.send(closed(segment, &self.recognizer, Outcome::Empty, self.now));
            },
            speakersChange(speech: u64, labels: Vec<i64>) => {
                let speakers = self.transcript(&text(speech, 3, FINISHED), &labels).speakers;
                self.send(Event::Recognized(Recognized::Speakers(SpeakerChange::Revised {
                    speech: SpeechId::Segment(segment(Channel::Peer, speech)),
                    speakers,
                })));
            },
            captionsRead(piece: i64) => {
                let result = self.screen[&piece].result.to_string();
                self.see(piece, Seen::Whole(result.into()));
            },
            captionsLeave(piece: i64) => {
                self.screen.remove(&piece);
                self.see(piece, Seen::Over);
            },
            translatorAnswers(id: i64, ok: i64) => {
                self.open.retain(|request| request.id != id);
                let ticket = self.tickets[id as usize - 1];
                let result = if ok == 1 {
                    Err(failure())
                } else {
                    Ok(id.to_string().into())
                };
                self.send(Event::Answered { ticket, result });
            },
            stop => {
                self.segments.clear();
                self.send(Event::Stopped(Channel::Peer));
            },
            clear => {
                self.segments.clear();
                self.screen.clear();
                self.send(Event::Cleared);
            },
            switchTranslation => {
                self.settings.translating = !self.settings.translating;
                self.send(Event::Configured(Arc::new(self.settings.clone())));
            },
            changeLanguages => {
                let target = if &*self.settings.peer.targets[0] == "ko" { "ja" } else { "ko" };
                self.settings.peer = languages("en", &[target]);
                self.send(Event::Configured(Arc::new(self.settings.clone())));
            },
            serviceChanges(available: bool) => {
                self.send(Event::ServiceReplaced(available.then_some(SERVICE)));
            },
            timePasses(time: u64) => self.pass(time),
            momentPasses(time: u64) => self.pass(time),
        })
    }
}

#[quint_run(spec = "spec/peer.qnt", max_samples = 200, max_steps = 30)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new(false)
}

#[quint_run(
    spec = "spec/peer.qnt",
    step = "busyStep",
    max_samples = 200,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_under_load() -> impl Driver {
    World::new(false)
}

#[quint_run(
    spec = "spec/peer.qnt",
    step = "changingStep",
    max_samples = 200,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_while_the_user_changes_things() -> impl Driver {
    World::new(false)
}
