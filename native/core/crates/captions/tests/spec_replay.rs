use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_base::{
    Channel, Origin, Piece, Seen, Target as Language, TargetState, Text, Time, Turn, TurnId,
    TurnPhase, Voice,
};
use puripuly_captions::machine::{Effect, Event, Exit, Launch, Machine};
use puripuly_captions::stage::{Block, Picture};
use puripuly_captions::{
    Command, Content, Guide, GuideRequest, Line, ReadingSpan, Report, Settings, Target,
};
use puripuly_messages::renderer::{
    FailureReason, FromRenderer, Notice, RendererFailure, StopReason,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const SECOND: u64 = 1_000;

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ShownBlock {
    id: u64,
    part: u32,
    primary: u64,
    secondary: u64,
    primary_guide: bool,
    secondary_guide: bool,
    room_below: bool,
    leaves_at: u64,
    appearance: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
struct Shown {
    blocks: Vec<ShownBlock>,
    lower: bool,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    sent: Shown,
    answered: bool,
    told: BTreeMap<u64, String>,
}

struct Room {
    now: Time,
    machine: Machine,
    settings: Settings,
    turns: BTreeMap<u64, Turn>,
    pieces: BTreeMap<u64, Piece>,
    versions: u64,
    told: BTreeMap<u64, String>,
    asked: BTreeMap<(u64, Line), GuideRequest>,
    sent: Picture,
    unanswered: Option<u64>,
}

impl State<Room> for Told {
    fn from_driver(room: &Room) -> Result<Self> {
        let sent = Shown {
            blocks: room.sent.blocks.iter().map(shown_block).collect(),
            lower: room.sent.lower_slot,
        };
        Ok(Self {
            sent,
            answered: room.unanswered.is_none(),
            told: room.told.clone(),
        })
    }
}

fn number(text: &str) -> u64 {
    text.lines().next().unwrap_or("0").parse().unwrap()
}

fn shown_block(block: &Block) -> ShownBlock {
    let ready = |guide: &Guide| matches!(guide, Guide::Ready(_));
    let secondary = block.secondary_enabled && !block.secondary.text.is_empty();
    ShownBlock {
        id: block.id.turn.0,
        part: block.id.part,
        primary: number(&block.primary.text),
        secondary: if secondary {
            number(&block.secondary.text)
        } else {
            0
        },
        primary_guide: ready(&block.primary.guide),
        secondary_guide: secondary && ready(&block.secondary.guide),
        room_below: block.secondary_enabled,
        leaves_at: block.expires.unwrap().0 / SECOND,
        appearance: block.appearance,
    }
}

fn turn(id: u64, words: &str) -> Turn {
    let (state, phase) = match words {
        "waiting" => (TargetState::Pending, TurnPhase::Closed),
        "translated" => (
            TargetState::Ready((id * 10 + 1).to_string().into()),
            TurnPhase::Complete,
        ),
        "failed" => (TargetState::Failed, TurnPhase::Failed),
        _ => (TargetState::SourceOnly, TurnPhase::Complete),
    };
    Turn {
        id: TurnId(id),
        place: TurnId(id),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Arc::default(),
        source: Text {
            text: (id * 10).to_string().into(),
            language: "ko".into(),
        },
        targets: vec![Language {
            language: "en".into(),
            state,
        }],
        phase,
        started: Time::ZERO,
    }
}

impl Room {
    fn new() -> Self {
        let settings = Settings::default();
        let mut room = Self {
            now: Time::ZERO,
            machine: Machine::new(settings.clone()),
            settings,
            turns: BTreeMap::new(),
            pieces: BTreeMap::new(),
            versions: 99,
            told: BTreeMap::new(),
            asked: BTreeMap::new(),
            sent: Picture::default(),
            unanswered: None,
        };
        room.send(Event::Command(Command::Set(true)));
        room.send(Event::Renderer(FromRenderer::Ready));
        room.answer();
        room
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Read(request) => {
                    self.asked.insert((request.turn.0, request.line), request);
                }
                Effect::Report(Report::Seen(id, seen)) => {
                    let seen = match seen {
                        Seen::Whole(_) => "whole",
                        Seen::Partly => "partly",
                        Seen::Over => "over",
                    };
                    self.told.insert(id.0, seen.to_owned());
                }
                _ => {}
            }
        }
        if let Some(frame) = self.machine.next_frame(self.now) {
            self.unanswered = Some(frame.number);
            self.sent = frame.picture;
        }
    }

    fn say(&mut self, turn: Turn) {
        self.turns.insert(turn.id.0, turn.clone());
        self.send(Event::Turn(Arc::new(turn)));
    }

    fn next_id(&self) -> u64 {
        (self.turns.len() + self.pieces.len()) as u64 + 1
    }

    fn tell(&mut self, id: u64, parts: u64, early: bool, absorbs: &[u64]) {
        self.versions += 1;
        let version = self.versions;
        let lines: Vec<_> = (0..parts)
            .flat_map(|part| [version * 10 + part; 2])
            .map(|line| line.to_string())
            .collect();
        let absorbs: Vec<_> = absorbs.iter().copied().map(TurnId).collect();
        let piece = Piece {
            id: TurnId(id),
            place: TurnId(id),
            source: Text {
                text: (version * 10 + 9).to_string().into(),
                language: "en".into(),
            },
            heard: Arc::default(),
            target: "ko".into(),
            translation: Some(lines.join("\n").into()),
            preview: early,
            as_original: false,
            needs: absorbs.clone(),
            absorbs,
            voice: Voice::Undivided,
        };
        self.pieces.insert(id, piece.clone());
        self.send(Event::Piece(Arc::new(piece)));
    }

    fn switch_off_and_on(&mut self) {
        self.unanswered = None;
        self.send(Event::Command(Command::Set(false)));
        self.send(Event::Exited(Exit::Code(Some(0))));
        self.send(Event::Command(Command::Set(true)));
        self.send(Event::Renderer(FromRenderer::Ready));
    }

    fn answer(&mut self) {
        if let Some(scene) = self.unanswered.take() {
            self.send(Event::Renderer(FromRenderer::Applied { scene }));
        }
    }

    fn read(&mut self, id: u64, line: &str) {
        let line = if line == "source" {
            Line::Source
        } else {
            Line::Translation
        };
        if let Some(request) = self.asked.get(&(id, line)).cloned() {
            self.send(Event::Guide(
                request,
                Guide::Ready(
                    [ReadingSpan {
                        start: 0,
                        end: 1,
                        text: "1".into(),
                        reading: Some("a".into()),
                        language: None,
                        scheme: None,
                    }]
                    .into(),
                ),
            ));
        }
    }

    fn replace_renderer(&mut self) {
        self.settings.compatibility = !self.settings.compatibility;
        self.unanswered = None;
        self.send(Event::Command(Command::Configure(self.settings.clone())));
        self.send(Event::Exited(Exit::Code(Some(0))));
        self.send(Event::Renderer(FromRenderer::Ready));
    }
}

impl Driver for Room {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::captions::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Room::new(),
            lineComes(words: String) => self.say(turn(self.next_id(), &words)),
            resultComes(id: u64, words: String) => self.say(turn(id, &words)),
            lineIsWithdrawn(id: u64) => self.send(Event::Withdrawn(TurnId(id))),
            pieceComes(parts: u64, early: bool) => self.tell(self.next_id(), parts, early, &[]),
            pieceChanges(id: u64, parts: u64, early: bool) => self.tell(id, parts, early, &[]),
            pieceAbsorbs(id: u64, other: u64, parts: u64) => self.tell(id, parts, false, &[other]),
            pieceFreezes(id: u64, returns: bool) => {
                self.send(Event::PieceFrozen { piece: TurnId(id), may_return: returns });
            },
            pieceIsGone(id: u64) => self.send(Event::PieceGone(TurnId(id))),
            listeningStops => self.send(Event::PiecesStopped),
            captionsAreSwitchedOffAndOn => self.switch_off_and_on(),
            guideComes(id: u64, line: String) => self.read(id, &line),
            guidesChange => self.send(Event::GuidesChanged),
            userChangesView(translation: bool, original: bool) => {
                self.settings.content = Content {
                    show_translation: translation,
                    show_peer_original: original,
                    translating: true,
                };
                self.send(Event::Command(Command::Configure(self.settings.clone())));
            },
            rendererAnswers => self.answer(),
            rendererIsReplaced => self.replace_renderer(),
            timePasses(seconds: u64) => {
                self.now = self.now.after(seconds * SECOND);
                self.send(Event::Tick);
            },
        })
    }
}

#[quint_run(
    spec = "spec/captions.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn captions_follow_the_spec() -> impl Driver {
    Room::new()
}

#[quint_run(
    spec = "spec/captions.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn captions_follow_the_spec_when_lines_meet() -> impl Driver {
    Room::new()
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Supervised {
    wanted: bool,
    lifecycle: String,
    lives: String,
    cause: String,
    fallback: bool,
    orders: Vec<String>,
}

struct House {
    now: Time,
    machine: Machine,
    settings: Settings,
    lives: &'static str,
    unanswered: Option<u64>,
    orders: Vec<String>,
}

impl State<House> for Supervised {
    fn from_driver(house: &House) -> Result<Self> {
        let status = house.machine.status();
        Ok(Self {
            wanted: status.wanted,
            lifecycle: status.lifecycle.as_str().to_owned(),
            lives: house.lives.to_owned(),
            cause: status.cause.map_or("", |cause| cause.as_str()).to_owned(),
            fallback: status.fallback.is_some(),
            orders: house.orders.clone(),
        })
    }
}

fn target(name: &str) -> Target {
    if name == "steamvr" {
        Target::SteamVr
    } else {
        Target::Desktop
    }
}

impl House {
    fn new(target: Target) -> Self {
        let mut settings = Settings {
            target,
            ..Settings::default()
        };
        settings.calibration.offset_x = 1.0;
        Self {
            now: Time::ZERO,
            machine: Machine::new(settings.clone()),
            settings,
            lives: "none",
            unanswered: None,
            orders: Vec::new(),
        }
    }

    fn send(&mut self, event: Event) {
        self.orders.clear();
        self.happens(event);
    }

    fn happens(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            let order = match effect {
                Effect::Start(Launch::SteamVr { .. }) => {
                    self.lives = "steamvr";
                    "start steamvr"
                }
                Effect::Start(Launch::Desktop { .. }) => {
                    self.lives = "desktop";
                    "start desktop"
                }
                Effect::Close => "close",
                Effect::Kill => "kill",
                Effect::Notice(_) => "notice",
                Effect::Failed(_) => continue,
                other => panic!("{other:?} is not in the spec"),
            };
            self.orders.push(order.to_owned());
        }
        if let Some(frame) = self.machine.next_frame(self.now) {
            self.unanswered = Some(frame.number);
            self.orders.push("scene".to_owned());
        }
    }

    fn configure(&mut self) {
        self.send(Event::Command(Command::Configure(self.settings.clone())));
    }

    fn renderer_gone(&mut self, event: Event) {
        self.lives = "none";
        self.send(event);
    }

    fn pass(&mut self, milliseconds: u64) {
        self.orders.clear();
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.machine.next_wake().filter(|wake| *wake <= until) {
            self.now = wake;
            self.happens(Event::Tick);
        }
        self.now = until;
        self.happens(Event::Tick);
    }
}

impl Driver for House {
    type State = Supervised;

    fn config() -> Config {
        Config {
            state: &["real::supervision::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(target: String) => *self = House::new(self::target(&target)),
            userSwitches(on: bool) => self.send(Event::Command(Command::Set(on))),
            userSwitchesOn => self.send(Event::Command(Command::Set(true))),
            userMovesCaptions(target: String) => {
                self.settings.target = self::target(&target);
                self.configure();
            },
            userSetsCompatibility(on: bool) => {
                self.settings.compatibility = on;
                self.configure();
            },
            pictureChanges => {
                self.settings.calibration.offset_x += 1.0;
                self.configure();
            },
            noticeComes => self.send(Event::Notice(Some(Notice { text: "note".into(), ttl_ms: 1 }))),
            programIsMissing(why: String) => {
                self.renderer_gone(Event::NotStarted(puripuly_captions::Cause::parse(&why)));
            },
            rendererIsReady => self.send(Event::Renderer(FromRenderer::Ready)),
            rendererAnswers => {
                let scene = self.unanswered.take().unwrap_or(0);
                self.send(Event::Renderer(FromRenderer::Applied { scene }));
            },
            rendererFails(why: String) => {
                let reason = FailureReason::parse(&why).expect("the spec names known failures");
                let failure = RendererFailure { reason, phase: None, native: None, cleanup: None };
                self.send(Event::Renderer(FromRenderer::Failed(failure)));
            },
            steamvrCloses => self.send(Event::Renderer(FromRenderer::Stopped { reason: StopReason::RuntimeQuit })),
            rendererExits(code: i32) => self.renderer_gone(Event::Exited(Exit::Code(Some(code)))),
            timePasses(milliseconds: u64) => self.pass(milliseconds),
        })
    }
}

#[quint_run(
    spec = "spec/supervision.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn supervision_follows_the_spec() -> impl Driver {
    House::new(Target::SteamVr)
}

#[quint_run(
    spec = "spec/supervision.qnt",
    main = "real",
    step = "brokenStep",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn supervision_of_a_breaking_renderer_follows_the_spec() -> impl Driver {
    House::new(Target::SteamVr)
}
