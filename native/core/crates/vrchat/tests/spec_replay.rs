use std::num::NonZeroUsize;
use std::sync::Arc;

use puripuly_base::{Channel, Origin, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_vrchat::machine::{Chatbox, Effect, Event};
use puripuly_vrchat::{ChatboxSettings, OwnTurn, TypingReason};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const PAGE_CHARS: NonZeroUsize = NonZeroUsize::new(4).unwrap();
const GREETING: i64 = 700;
const ORIGINAL: i64 = 900;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct SentPage {
    page: i64,
    ok: bool,
    at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Dotted {
    on: bool,
    ok: bool,
}

#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
struct Visible {
    sent: Vec<SentPage>,
    dotted: Vec<Dotted>,
}

#[derive(Clone, Copy)]
struct Line {
    spoken: bool,
    closed: bool,
}

struct World {
    chatbox: Chatbox,
    now: Time,
    lines: Vec<Line>,
    broken: String,
    attempts: usize,
    visible: Visible,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            sent: world.visible.sent.clone(),
            dotted: world.visible.dotted.clone(),
        })
    }
}

fn settings(with_source: bool, notices: bool) -> Arc<ChatboxSettings> {
    Arc::new(ChatboxSettings {
        max_chars: PAGE_CHARS,
        include_source: with_source,
        source_format: "{translation} {original}".to_owned(),
        notices,
        ..ChatboxSettings::default()
    })
}

fn page(number: i64) -> String {
    format!("p{number:03}")
}

fn text(pages: &[i64]) -> String {
    pages
        .iter()
        .map(|number| page(*number))
        .collect::<Vec<_>>()
        .join(" ")
}

impl World {
    fn new() -> Self {
        Self {
            chatbox: Chatbox::new(settings(false, true)),
            now: Time::ZERO,
            lines: Vec::new(),
            broken: String::new(),
            attempts: 0,
            visible: Visible::default(),
        }
    }

    fn begin(&mut self, broken: &str) {
        self.broken = broken.to_owned();
        self.attempts = 0;
        self.visible = Visible::default();
    }

    fn attempt(&mut self) -> bool {
        self.attempts += 1;
        match self.broken.as_str() {
            "none" => true,
            "first" => self.attempts > 1,
            _ => false,
        }
    }

    fn feed(&mut self, now: Time, event: Event) {
        for effect in self.chatbox.on_event(now, event) {
            let outcome = match effect {
                Effect::Send(text) => {
                    let page = text.strip_prefix('p').and_then(|page| page.parse().ok());
                    let (ok, at) = (self.attempt(), now.0 as i64);
                    self.visible.sent.push(SentPage {
                        page: page.unwrap_or(-1),
                        ok,
                        at,
                    });
                    Event::Sent(ok)
                }
                Effect::Typing(on) => {
                    let ok = self.attempt();
                    self.visible.dotted.push(Dotted { on, ok });
                    Event::TypingSent(ok)
                }
                Effect::Shown(_) => continue,
            };
            self.feed(now, outcome);
        }
    }

    fn happens(&mut self, broken: &str, event: Event) {
        self.begin(broken);
        self.feed(self.now, event);
    }

    fn turn(&self, id: i64, state: TargetState, phase: TurnPhase) -> Event {
        let turn = Turn {
            id: TurnId(id as u64),
            place: TurnId(id as u64),
            after: None,
            channel: Channel::Own,
            origin: if self.lines[id as usize - 1].spoken {
                Origin::Spoken
            } else {
                Origin::Typed
            },
            heard: Arc::default(),
            source: Text {
                text: page(ORIGINAL + id).into(),
                language: "ko".into(),
            },
            targets: vec![Target {
                language: "en".into(),
                state,
            }],
            phase,
            started: Time::ZERO,
        };
        Event::Turn(OwnTurn::new(Arc::new(turn)).expect("an own turn"))
    }

    fn translated(&self, id: i64, text: &[i64], last: bool) -> Event {
        let pages: Vec<i64> = text.iter().map(|position| id * 10 + position).collect();
        let phase = match (last, self.lines[id as usize - 1].closed) {
            (true, _) => TurnPhase::Complete,
            (false, true) => TurnPhase::Closed,
            (false, false) => TurnPhase::Open,
        };
        self.turn(id, TargetState::Ready(self::text(&pages).into()), phase)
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
            init => *self = World::new(),
            lineBegins(spoken: bool, open: bool) => {
                let closed = !(spoken && open);
                self.lines.push(Line { spoken, closed });
                let phase = if closed { TurnPhase::Closed } else { TurnPhase::Open };
                let event = self.turn(self.lines.len() as i64, TargetState::Pending, phase);
                self.happens("none", event);
            },
            lineEnds(id: i64, cancelled: bool, broken: String) => {
                self.lines[id as usize - 1].closed = true;
                let (state, phase) = if cancelled {
                    (TargetState::Cancelled, TurnPhase::Cancelled)
                } else {
                    (TargetState::Pending, TurnPhase::Closed)
                };
                let event = self.turn(id, state, phase);
                self.happens(&broken, event);
            },
            translationComes(id: i64, text: Vec<i64>, last: bool, broken: String) => {
                let event = self.translated(id, &text, last);
                self.happens(&broken, event);
            },
            originalIsShown(id: i64, broken: String) => {
                let event = self.turn(id, TargetState::SourceOnly, TurnPhase::Complete);
                self.happens(&broken, event);
            },
            lineIsWithdrawn(id: i64, broken: String) => {
                self.happens(&broken, Event::Withdrawn(TurnId(id as u64)));
            },
            userChangesSettings(original: bool, notices: bool) => {
                self.happens("none", Event::Settings(settings(original, notices)));
            },
            noticeComes(pages: Vec<i64>, broken: String) => {
                self.happens(&broken, Event::Disclosed(text(&pages).into()));
            },
            greetingComes(broken: String) => {
                self.happens(&broken, Event::Announced(page(GREETING).into()));
            },
            dotsAreAsked(why: String, on: bool, broken: String) => {
                let reason = match why.as_str() {
                    "input" => TypingReason::Input,
                    "submitted" => TypingReason::Submitted(TurnId(0)),
                    _ => TypingReason::Speech,
                };
                self.happens(&broken, Event::Typing(reason, on));
            },
            dotsAreCleared(broken: String) => self.happens(&broken, Event::TypingCleared),
            timePasses(milliseconds: u64, broken: String) => {
                self.begin(&broken);
                let until = self.now.after(milliseconds);
                while let Some(wake) = self.chatbox.next_wake().filter(|wake| *wake <= until) {
                    self.feed(wake.max(self.now), Event::Tick);
                }
                self.now = until;
            },
            timerIsLate(milliseconds: u64) => {
                self.begin("none");
                self.now = self.now.after(milliseconds);
            },
            programEnds => self.happens("none", Event::Closed),
        })
    }
}

#[quint_run(spec = "spec/chatbox.qnt", max_samples = 400, max_steps = 30)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new()
}

#[quint_run(
    spec = "spec/chatbox.qnt",
    step = "busyStep",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_under_load() -> impl Driver {
    World::new()
}
