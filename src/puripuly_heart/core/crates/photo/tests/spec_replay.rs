use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use jiff::ToSpan;
use jiff::civil::{Date, date};
use puripuly_base::Time;
use puripuly_messages::photo::PhotoPhase;
use puripuly_photo::machine::{Capture, Effect, Event, Machine, Plan, Quota, Route};
use puripuly_photo::{FileId, News, Picture, Problem};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::{Deserialize, Deserializer};
use serde_json::json;
use uuid::Uuid;

const OFFERED: u64 = 10_000;

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Card {
    id: u64,
    phase: String,
    attempt: u64,
    visible: bool,
    blocks: Vec<u64>,
    excluded: usize,
    drawn: bool,
    #[serde(rename = "failure", deserialize_with = "is_told")]
    failed: bool,
}

fn is_told<'de, D: Deserializer<'de>>(told: D) -> std::result::Result<bool, D::Error> {
    String::deserialize(told).map(|why| !why.is_empty())
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Told {
    card: Card,
    used: u8,
    untold: bool,
    renderer_starts: u64,
    questions: u64,
    buzzes: u64,
}

struct Room {
    now: Time,
    today: Date,
    machine: Machine,
    routes: u64,
    taken: u64,
    blocks: u64,
    begun: bool,
    google: bool,
    renderer_starts: u64,
    questions: u64,
    buzzes: u64,
    shown: Option<u64>,
}

fn number(id: &str) -> u64 {
    id.parse::<Uuid>().unwrap().as_u128() as u64
}

fn id(number: u64) -> Uuid {
    Uuid::from_u128(number.into())
}

impl State<Room> for Told {
    fn from_driver(room: &Room) -> Result<Self> {
        let photo = room.machine.shown();
        let card = photo.map_or(
            Card {
                id: 0,
                phase: "none".to_owned(),
                attempt: 0,
                visible: false,
                blocks: Vec::new(),
                excluded: 0,
                drawn: false,
                failed: false,
            },
            |photo| {
                let sources = photo.blocks.iter().map(|block| &block.source);
                Card {
                    id: number(&photo.photo_id),
                    phase: phase(photo.phase),
                    attempt: photo.attempt_id,
                    visible: photo.visible,
                    blocks: sources.map(|source| source.parse().unwrap()).collect(),
                    excluded: photo.excluded_blocks.len(),
                    drawn: photo.first_block_drawn,
                    failed: photo.failure_code.is_some(),
                }
            },
        );
        Ok(Self {
            card,
            used: 20 - room.machine.helium_left(),
            untold: room.shown != Some(room.machine.revision()),
            renderer_starts: room.renderer_starts,
            questions: room.questions,
            buzzes: room.buzzes,
        })
    }
}

fn phase(phase: PhotoPhase) -> String {
    let phase = serde_json::to_value(phase).unwrap();
    phase.as_str().unwrap().to_owned()
}

fn plan(name: &str) -> Option<Plan> {
    match name {
        "managed" => Some(Plan::Managed),
        "custom" => Some(Plan::Custom),
        "gemini managed" => Some(Plan::Gemini {
            managed_fallback: true,
        }),
        "gemini alone" => Some(Plan::Gemini {
            managed_fallback: false,
        }),
        _ => None,
    }
}

fn problem(why: &str) -> Problem {
    let (code, again) = match why {
        "again" => ("photo_transport_failed", true),
        "quota" => ("photo_quota_exhausted", true),
        "unavailable" => ("photo_provider_unavailable", true),
        "limit" => ("photo_allowance_exhausted", false),
        _ => ("photo_request_rejected", false),
    };
    Problem {
        code,
        again,
        quota: why == "quota",
        wait: (why == "limit").then_some(Duration::from_secs(60)),
    }
}

impl Room {
    fn new(plan: &str, used: u8) -> Self {
        let today = date(2026, 1, 10);
        let quota = Quota { day: today, used };
        let mut room = Self {
            now: Time::ZERO,
            today,
            machine: Machine::new(today, Some(quota), "ko".into()),
            routes: 0,
            taken: 0,
            blocks: 0,
            begun: false,
            google: false,
            renderer_starts: 0,
            questions: 0,
            buzzes: 0,
            shown: Some(0),
        };
        room.route(plan);
        room
    }

    fn send(&mut self, event: Event) {
        let effects = self.machine.on_event(self.now, event);
        let closes = effects
            .iter()
            .any(|effect| matches!(effect, Effect::CloseRenderer));
        for effect in effects {
            match effect {
                Effect::StartRenderer => {
                    self.renderer_starts += 1;
                    self.shown = None;
                }
                Effect::Ask(_) => {
                    self.questions += 1;
                    self.blocks = 0;
                    self.begun = false;
                }
                Effect::Open(model) => self.google = model.is_google(),
                Effect::Buzz { .. } => self.buzzes += 1,
                Effect::Show if !closes => self.shown = Some(self.machine.revision()),
                _ => {}
            }
        }
    }

    fn route(&mut self, name: &str) {
        self.routes += 1;
        let number = self.routes;
        self.send(Event::Route(plan(name).map(|plan| Route { number, plan })));
    }

    fn take(&mut self, age: u64) {
        self.taken += 1;
        self.send(Event::Captured(self.capture(self.taken, age)));
    }

    fn capture(&self, number: u64, age: u64) -> Capture {
        Capture {
            photo: id(number),
            path: Arc::from(Path::new("photo.png")),
            id: FileId {
                volume: 1,
                file: number.into(),
            },
            length: 1,
            shutter_unix_ms: number,
            offered_until: self.now.after(OFFERED - age),
        }
    }

    fn current(&self) -> Option<(Uuid, u8)> {
        let photo = self.machine.shown()?;
        let attempt = u8::try_from(photo.attempt_id).unwrap();
        Some((photo.photo_id.parse().unwrap(), attempt))
    }

    fn say(&mut self, text: String) {
        self.send(Event::Service(News::Text(text)));
    }

    fn begin_block(&mut self) {
        let before = match self.blocks {
            0 => "{\"blocks\":[",
            _ => ",",
        };
        let field = if self.google { "box_2d" } else { "bbox" };
        self.begun = true;
        self.say(format!("{before}{{\"{field}\":[100,100,300,200],"));
    }

    fn end_block(&mut self, usable: bool) {
        self.begun = false;
        self.blocks += 1;
        let photo = self.machine.shown().unwrap();
        let source = number(&photo.photo_id);
        let translation = if usable { "translated" } else { " " };
        self.say(format!(
            "\"source\":\"{source}\",\"translation\":\"{translation}\"}}"
        ));
    }

    fn end_answer(&mut self) {
        if !self.begun {
            let end = if self.blocks == 0 {
                "{\"blocks\":[]}"
            } else {
                "]}"
            };
            self.say(end.to_owned());
        }
        self.send(Event::Service(News::Finished {
            model: "gpt-6-luna".to_owned(),
            usage: json!({}),
        }));
    }

    fn prepare(&mut self, usable: bool) {
        let Some((photo, attempt)) = self.current() else {
            return;
        };
        let picture = Picture {
            path: "photo.png".into(),
            jpeg_base64: "/9j/2Q==".into(),
            size: [1280, 720],
            scale: 1.0,
            offset: [0, 0],
            preparation_ms: 1.0,
        };
        let picture = usable
            .then(|| Arc::new(picture))
            .ok_or("photo_preparation_invalid");
        self.send(Event::Prepared {
            photo,
            attempt,
            picture,
        });
    }

    fn pass(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        let mut handled = BTreeSet::new();
        while let Some(at) = self.machine.next_at().filter(|at| *at <= until) {
            handled.insert(at);
            assert!(handled.len() < 100, "time stands still at {at:?}");
            self.now = at.max(self.now);
            self.send(Event::Tick);
        }
        self.now = until;
        self.send(Event::Tick);
    }
}

impl Driver for Room {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::photo::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(plan: String, used: u8) => *self = Room::new(&plan, used),
            photoIsTaken(age: u64) => self.take(age),
            nextPhotoIsTaken(age: u64) => self.take(age),
            olderPhotoComes => {
                let older = self.capture(0, 0);
                self.send(Event::Captured(older));
            },
            userPulls(id: u64) => self.send(Event::Pulled(self::id(id))),
            userPullsWhatIsShown => {
                let (photo, _) = self.current().unwrap();
                self.send(Event::Pulled(photo));
            },
            userHides(id: u64) => self.send(Event::Hidden(self::id(id))),
            serviceOpens => self.send(Event::Service(News::Opened { took_ms: 1.0 })),
            serviceFails(why: String) => self.send(Event::Service(News::Failed(problem(&why)))),
            requestIsSent => self.send(Event::Service(News::Sent(None))),
            blockBegins => self.begin_block(),
            blockComes(usable: bool) => self.end_block(usable),
            answerEnds => self.end_answer(),
            pictureComes(usable: bool) => self.prepare(usable),
            pictureIsReady => self.prepare(true),
            rendererIsReady => self.send(Event::Ready),
            rendererAnswers => self.send(Event::Seen(self.shown.unwrap())),
            rendererEnds => self.send(Event::Ended),
            blockIsDrawn(attempt: u8) => {
                let (photo, _) = self.current().unwrap();
                self.send(Event::Drawn { photo, attempt, block: self.first_block() });
            },
            allowanceComes(spent: bool) => self.send(Event::Allowance { exhausted: spent }),
            routeChanges(plan: String) => self.route(&plan),
            dayTurns => {
                self.today += 1.day();
                self.send(Event::Day(self.today));
            },
            appCloses => self.send(Event::Close),
            timePasses(milliseconds: u64) => self.pass(milliseconds),
            aMomentPasses(milliseconds: u64) => self.pass(milliseconds),
        })
    }
}

impl Room {
    fn first_block(&self) -> u64 {
        let photo = self.machine.shown().unwrap();
        photo.blocks.first().map_or(0, |block| block.block_id)
    }
}

#[quint_run(
    spec = "spec/photo.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn photos_follow_the_spec() -> impl Driver {
    Room::new("managed", 0)
}

#[quint_run(
    spec = "spec/photo.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn photos_follow_the_spec_when_they_come_one_after_another() -> impl Driver {
    Room::new("managed", 0)
}

#[quint_run(
    spec = "spec/photo.qnt",
    main = "real",
    step = "calmStep",
    max_samples = 600,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn translated_photos_follow_the_spec() -> impl Driver {
    Room::new("managed", 0)
}
