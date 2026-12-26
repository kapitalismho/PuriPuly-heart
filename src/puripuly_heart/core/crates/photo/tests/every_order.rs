use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt::{Debug, Write};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use jiff::civil::date;
use puripuly_base::Time;
use puripuly_messages::photo::{Photo, PhotoPhase};
use puripuly_photo::machine::{Capture, Effect, Event, Machine, Plan, Quota, Route};
use puripuly_photo::{FileId, Model, News, Picture, Problem};
use serde_json::json;
use uuid::Uuid;

const LIMIT: usize = 200_000;
const HELIUM_LEFT: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Input {
    Taken,
    Pulled(u64),
    Opened,
    Refused,
    Sent,
    Answered,
    Cut,
    Prepared,
    NotPrepared,
    Ready,
    Silent,
    Heard,
    Ended,
    Drawn,
    Time,
    Rerouted,
    Closed,
}

const INPUTS: [Input; 18] = [
    Input::Taken,
    Input::Pulled(1),
    Input::Pulled(2),
    Input::Opened,
    Input::Refused,
    Input::Sent,
    Input::Answered,
    Input::Cut,
    Input::Prepared,
    Input::NotPrepared,
    Input::Ready,
    Input::Silent,
    Input::Heard,
    Input::Ended,
    Input::Drawn,
    Input::Time,
    Input::Rerouted,
    Input::Closed,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Service {
    Away,
    Opening,
    Open,
    Asked,
    Sent,
}

#[derive(Clone, Debug)]
struct World {
    now: Time,
    machine: Machine,
    plan: Plan,
    left: BTreeMap<Input, u8>,
    routes: u64,
    taken: u64,
    pulled: BTreeSet<u64>,
    asked: Vec<u64>,
    failures: BTreeMap<u64, usize>,
    released: BTreeSet<u64>,
    service: Service,
    google: bool,
    helium: bool,
    preparing: Option<(u64, u8)>,
    renderer: bool,
    ready: bool,
    leaving: bool,
    starts: u8,
    seen: Option<Photo>,
    silent: bool,
    unanswered: Option<u64>,
    drawn: BTreeSet<(u64, u8)>,
    buzzed: BTreeSet<(u64, u8)>,
    helium_sent: u8,
    used: u8,
    closed: bool,
}

fn two_photos() -> BTreeMap<Input, u8> {
    BTreeMap::from([
        (Input::Taken, 2),
        (Input::Pulled(1), 1),
        (Input::Pulled(2), 1),
        (Input::Refused, 1),
        (Input::Cut, 1),
        (Input::NotPrepared, 0),
        (Input::Silent, 0),
        (Input::Ended, 1),
        (Input::Drawn, 1),
        (Input::Time, 1),
        (Input::Rerouted, 1),
        (Input::Closed, 1),
    ])
}

fn one_photo() -> BTreeMap<Input, u8> {
    BTreeMap::from([
        (Input::Taken, 1),
        (Input::Pulled(1), 2),
        (Input::Refused, 1),
        (Input::Cut, 1),
        (Input::NotPrepared, 1),
        (Input::Silent, 0),
        (Input::Ended, 3),
        (Input::Drawn, 2),
        (Input::Time, 4),
        (Input::Rerouted, 0),
        (Input::Closed, 1),
    ])
}

fn a_silent_renderer() -> BTreeMap<Input, u8> {
    BTreeMap::from([
        (Input::Taken, 2),
        (Input::Pulled(1), 1),
        (Input::Pulled(2), 1),
        (Input::Refused, 0),
        (Input::Cut, 1),
        (Input::NotPrepared, 0),
        (Input::Silent, 1),
        (Input::Ended, 1),
        (Input::Drawn, 1),
        (Input::Time, 2),
        (Input::Rerouted, 0),
        (Input::Closed, 0),
    ])
}

fn id(number: u64) -> Uuid {
    Uuid::from_u128(number.into())
}

fn number(id: Uuid) -> u64 {
    id.as_u128() as u64
}

fn failure() -> Event {
    Event::Service(News::Failed(Problem {
        code: "photo_provider_unavailable",
        again: true,
        quota: false,
        wait: None,
    }))
}

impl World {
    fn new(plan: Plan, left: BTreeMap<Input, u8>) -> Self {
        let today = date(2026, 1, 10);
        let used = 20 - HELIUM_LEFT;
        let quota = Quota { day: today, used };
        let mut world = Self {
            now: Time::ZERO,
            machine: Machine::new(today, Some(quota), "ko".into()),
            plan,
            left,
            routes: 0,
            taken: 0,
            pulled: BTreeSet::new(),
            asked: Vec::new(),
            failures: BTreeMap::new(),
            released: BTreeSet::new(),
            service: Service::Away,
            google: false,
            helium: false,
            preparing: None,
            renderer: false,
            ready: false,
            leaving: false,
            starts: 0,
            seen: None,
            silent: false,
            unanswered: None,
            drawn: BTreeSet::new(),
            buzzed: BTreeSet::new(),
            helium_sent: 0,
            used,
            closed: false,
        };
        world.happens(Event::Route(Some(Route { number: 0, plan })));
        world
    }

    fn current(&self) -> Option<(u64, u8, PhotoPhase)> {
        let photo = self.machine.shown()?;
        let attempt = u8::try_from(photo.attempt_id).unwrap();
        Some((
            number(photo.photo_id.parse().unwrap()),
            attempt,
            photo.phase,
        ))
    }

    fn next(&self, input: Input) -> Option<Self> {
        let mut world = self.clone();
        if let Some(left) = world.left.get_mut(&input) {
            *left = left.checked_sub(1)?;
        }
        let current = self.current();
        let heard = matches!(self.service, Service::Asked | Service::Sent);
        let event = match input {
            Input::Taken => {
                world.taken += 1;
                world.starts = 0;
                Event::Captured(Capture {
                    photo: id(world.taken),
                    path: Arc::from(Path::new("photo.png")),
                    id: FileId {
                        volume: 1,
                        file: world.taken.into(),
                    },
                    length: 1,
                    shutter_unix_ms: world.taken,
                    offered_until: self.now.after(10_000),
                })
            }
            Input::Pulled(photo) if self.ready && photo <= self.taken => {
                let offered = |(current, _, phase)| current == photo && phase == PhotoPhase::Offer;
                if !self.leaving && current.is_some_and(offered) {
                    world.pulled.insert(photo);
                }
                Event::Pulled(id(photo))
            }
            Input::Opened if self.service == Service::Opening => {
                world.service = Service::Open;
                Event::Service(News::Opened { took_ms: 1.0 })
            }
            Input::Refused if self.service == Service::Opening => {
                world.service = Service::Away;
                failure()
            }
            Input::Sent if self.service == Service::Asked => {
                world.service = Service::Sent;
                world.helium_sent += u8::from(self.helium);
                Event::Service(News::Sent(None))
            }
            Input::Answered if self.service == Service::Sent => {
                let field = if self.google { "box_2d" } else { "bbox" };
                let photo = self.asked.last()?;
                let answer = format!(
                    r#"{{"blocks":[{{"{field}":[100,100,300,200],"source":"{photo}","translation":"translated"}}]}}"#
                );
                world.happens(Event::Service(News::Text(answer)));
                world.service = Service::Away;
                Event::Service(News::Finished {
                    model: "gpt-6-luna".to_owned(),
                    usage: json!({}),
                })
            }
            Input::Cut if heard => {
                world.service = Service::Away;
                *world.failures.entry(*self.asked.last()?).or_default() += 1;
                failure()
            }
            Input::Prepared | Input::NotPrepared if self.ready => {
                let (photo, attempt) = world.preparing.take()?;
                let picture = Arc::new(Picture {
                    path: photo.to_string().into(),
                    jpeg_base64: "/9j/2Q==".into(),
                    size: [1280, 720],
                    scale: 1.0,
                    offset: [0, 0],
                    preparation_ms: 1.0,
                });
                Event::Prepared {
                    photo: id(photo),
                    attempt,
                    picture: if input == Input::Prepared {
                        Ok(picture)
                    } else {
                        Err("photo_preparation_invalid")
                    },
                }
            }
            Input::Ready if self.renderer && !self.ready && !self.leaving => {
                world.ready = true;
                Event::Ready
            }
            Input::Silent if self.renderer && !self.leaving && !self.silent => {
                world.silent = true;
                return Some(world);
            }
            Input::Heard if self.silent && !self.leaving => {
                world.silent = false;
                Event::Seen(world.unanswered.take()?)
            }
            Input::Ended if self.renderer => {
                world.renderer = false;
                world.ready = false;
                world.leaving = false;
                world.preparing = None;
                Event::Ended
            }
            Input::Drawn if self.ready => {
                let (photo, attempt, _) = current?;
                if !self.machine.shown()?.blocks.is_empty() {
                    world.drawn.insert((photo, attempt));
                }
                Event::Drawn {
                    photo: id(photo),
                    attempt,
                    block: 0,
                }
            }
            Input::Time => {
                world.now = self.machine.next_at()?.max(self.now);
                Event::Tick
            }
            Input::Rerouted => {
                world.routes += 1;
                Event::Route(Some(Route {
                    number: world.routes,
                    plan: self.plan,
                }))
            }
            Input::Closed => {
                world.closed = true;
                Event::Close
            }
            _ => return None,
        };
        world.happens(event);
        while !world.silent
            && !world.leaving
            && let Some(shown) = world.unanswered.take()
        {
            world.happens(Event::Seen(shown));
        }
        world.check(input);
        Some(world)
    }

    fn happens(&mut self, event: Event) {
        let before = self.current();
        let ticks = matches!(event, Event::Tick);
        let mut effects = self
            .machine
            .on_event(self.now, event)
            .into_iter()
            .peekable();
        while let Some(effect) = effects.next() {
            match effect {
                Effect::Open(model) => {
                    self.service = Service::Opening;
                    self.google = model.is_google();
                    self.helium = model == Model::Helium;
                }
                Effect::Leave => self.service = Service::Away,
                Effect::Ask(question) => {
                    assert_eq!(self.service, Service::Open);
                    let photo = question.picture.path.to_str().unwrap().parse().unwrap();
                    assert!(self.pulled.contains(&photo), "{photo} was never pulled");
                    assert_eq!(self.current().map(|(current, ..)| current), Some(photo));
                    self.asked.push(photo);
                    self.service = Service::Asked;
                }
                Effect::StartRenderer => {
                    assert!(!self.renderer, "two renderers live at once");
                    assert!(!self.closed);
                    self.renderer = true;
                    self.silent = false;
                    self.unanswered = None;
                    self.seen = None;
                    self.starts += 1;
                    assert!(self.starts <= 3, "the renderer was started again and again");
                }
                Effect::CloseRenderer | Effect::KillRenderer => self.leaving = true,
                Effect::Prepare { photo, attempt } => {
                    assert!(self.pulled.contains(&number(photo)));
                    assert_eq!(self.seen, self.machine.shown());
                    self.preparing = Some((number(photo), attempt));
                }
                Effect::Buzz { photo, attempt, .. } => {
                    let attempt = (number(photo), attempt);
                    assert!(self.drawn.contains(&attempt));
                    assert!(
                        self.seen
                            .as_ref()
                            .is_some_and(|photo| photo.first_block_drawn)
                    );
                    assert!(self.buzzed.insert(attempt), "{attempt:?} buzzed twice");
                }
                Effect::Keep(quota) => {
                    assert!(quota.used > self.used && quota.used <= 20);
                    self.used = quota.used;
                }
                Effect::Release {
                    capture,
                    translated,
                } => {
                    let known = before.is_some_and(|(photo, _, phase)| {
                        photo == number(capture.photo)
                            && matches!(
                                phase,
                                PhotoPhase::Completed
                                    | PhotoPhase::CompletedCorrected
                                    | PhotoPhase::Partial
                            )
                    });
                    assert_eq!(translated, known);
                    assert!(!ticks || self.now >= capture.offered_until.after(590_000));
                    assert!(self.released.insert(number(capture.photo)));
                }
                Effect::Show => {
                    assert!(self.renderer && !self.leaving);
                    let urgent = matches!(
                        effects.peek(),
                        Some(Effect::Prepare { .. } | Effect::Buzz { .. } | Effect::CloseRenderer)
                    );
                    assert!(
                        urgent || self.unanswered.is_none(),
                        "states pile up at a silent renderer"
                    );
                    self.seen = self.machine.shown();
                    self.unanswered = Some(self.machine.revision());
                }
                Effect::AskAllowance | Effect::Note(_) => {}
            }
        }
    }

    fn check(&self, input: Input) {
        for photo in 1..=self.taken {
            let uploads = self.asked.iter().filter(|asked| **asked == photo).count();
            let failures = self.failures.get(&photo).copied().unwrap_or_default();
            assert!(uploads <= 2 && uploads <= 1 + failures, "after {input:?}");
        }
        assert_eq!(self.used, 20 - HELIUM_LEFT + self.helium_sent);
        assert!(self.machine.next_at().is_none_or(|at| at > self.now) || input != Input::Time);
        if self.renderer && !self.leaving && self.unanswered.is_none() {
            assert_eq!(self.seen, self.machine.shown(), "after {input:?}");
        }
        if self.ready && !self.leaving && self.unanswered.is_some() {
            let ends = self.machine.next_at().map(|at| at.since(self.now));
            assert!(
                ends.is_some_and(|ends| ends <= 5_000),
                "a silent renderer stays"
            );
        }
        let Some(shown) = self.machine.shown() else {
            assert_eq!(self.service, Service::Away);
            return;
        };
        let photo = number(shown.photo_id.parse().unwrap());
        assert!(!self.closed && !self.released.contains(&photo));
        assert!(
            shown
                .blocks
                .iter()
                .all(|block| block.source == photo.to_string())
        );
        assert!(shown.attempt_id == 0 || self.pulled.contains(&photo));
        if shown.phase == PhotoPhase::Offer && !self.renderer && self.starts < 3 {
            let again = self.machine.next_at().map(|at| at.since(self.now));
            assert!(
                again.is_some_and(|again| again <= 500),
                "nobody offers the photo"
            );
        }
        let ended = !matches!(
            shown.phase,
            PhotoPhase::Offer | PhotoPhase::Preparing | PhotoPhase::Requesting
        );
        assert!(!ended || self.service == Service::Away, "after {input:?}");
        if self.preparing.is_none() && self.service == Service::Away {
            assert!(ended, "{:?} waits for nothing after {input:?}", shown.phase);
        }
        assert_eq!(
            shown.phase == PhotoPhase::Failed,
            shown.failure_code.is_some()
        );
        let stuck = self
            .preparing
            .is_some_and(|(preparing, _)| preparing == photo)
            && shown.failure_code.as_deref() == Some("photo_preparation_failed");
        assert!(
            !stuck || !self.renderer || self.leaving,
            "a stuck renderer stays"
        );
    }

    fn fingerprint(&self) -> u64 {
        struct Hashed(DefaultHasher);
        impl Write for Hashed {
            fn write_str(&mut self, text: &str) -> std::fmt::Result {
                text.hash(&mut self.0);
                Ok(())
            }
        }
        fn write(sink: &mut Hashed, value: &impl Debug) {
            write!(sink, "{value:?}").unwrap();
        }
        let mut hashed = Hashed(DefaultHasher::new());
        write(&mut hashed, self);
        hashed.0.finish()
    }
}

fn explore(plan: Plan, left: BTreeMap<Input, u8>) {
    let first = World::new(plan, left);
    let mut known = HashSet::from([first.fingerprint()]);
    let mut waiting = VecDeque::from([first]);
    let (mut finished, mut again) = (0, 0);
    while let Some(world) = waiting.pop_front() {
        let phase = world.current().map(|(.., phase)| phase);
        finished += usize::from(phase == Some(PhotoPhase::Completed));
        again += usize::from(world.current().is_some_and(|(_, attempt, _)| attempt == 2));
        for input in INPUTS {
            if let Some(next) = world.next(input)
                && known.insert(next.fingerprint())
            {
                waiting.push_back(next);
                assert!(known.len() < LIMIT);
            }
        }
    }
    println!("{plan:?}: {} states, {finished} finished", known.len());
    assert!(finished > 0);
    assert_eq!(again > 0, matches!(plan, Plan::Gemini { .. }));
}

fn explore_all(plan: Plan) {
    explore(plan, one_photo());
    explore(plan, two_photos());
    explore(plan, a_silent_renderer());
}

#[test]
fn a_photo_survives_every_order_with_one_service() {
    explore_all(Plan::Managed);
}

#[test]
fn a_photo_survives_every_order_with_a_second_choice() {
    explore_all(Plan::Gemini {
        managed_fallback: true,
    });
}

#[test]
fn a_photo_survives_every_order_with_two_models_of_one_service() {
    explore_all(Plan::Gemini {
        managed_fallback: false,
    });
}
