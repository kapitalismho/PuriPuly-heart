use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::Time;
use puripuly_local::desk::{Answer, Desk, Effect, Event, Heard, JobId, Setup, TenantId, Trouble};
use puripuly_local::{Gpu, Model, Place, Route, Stage};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const SECOND: u64 = 1_000;
const EXPIRY: u64 = 12;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Seen {
    stage: String,
    wakes: i64,
    seats: BTreeMap<String, String>,
    pending: BTreeMap<String, u64>,
    told: BTreeSet<(String, String)>,
}

struct Channel {
    tenant: TenantId,
    seat: &'static str,
    jobs: BTreeSet<JobId>,
}

struct Room {
    now: Time,
    desk: Desk,
    nvidia: bool,
    channels: BTreeMap<String, Channel>,
    numbered: u64,
    told: BTreeSet<(String, String)>,
}

impl State<Room> for Seen {
    fn from_driver(room: &Room) -> Result<Self> {
        let stage = match room.desk.stage() {
            Stage::Empty => "empty",
            Stage::Looking => "looking",
            Stage::Fetching => "fetching",
            Stage::Loading(_) => "loading",
            Stage::Ready(_) => "ready",
            Stage::Stopping => "stopping",
        };
        let channels = || room.channels.iter();
        Ok(Self {
            stage: stage.to_owned(),
            wakes: room
                .desk
                .next_wake()
                .map_or(-1, |wake| (wake.since(room.now) / SECOND) as i64),
            seats: channels()
                .map(|(name, channel)| (name.clone(), channel.seat.to_owned()))
                .collect(),
            pending: channels()
                .map(|(name, channel)| (name.clone(), channel.jobs.len() as u64))
                .collect(),
            told: room.told.clone(),
        })
    }
}

impl Room {
    fn new(nvidia: bool) -> Self {
        let channel = || Channel {
            tenant: 0,
            seat: "none",
            jobs: BTreeSet::new(),
        };
        Self {
            now: Time::ZERO,
            desk: Desk::new(Place::Gpu),
            nvidia,
            channels: [("self", channel()), ("peer", channel())]
                .map(|(name, channel)| (name.to_owned(), channel))
                .into(),
            numbered: 0,
            told: BTreeSet::new(),
        }
    }

    fn channel(&mut self, tenant: TenantId) -> (&String, &mut Channel) {
        self.channels
            .iter_mut()
            .find(|(_, channel)| channel.tenant == tenant)
            .expect("a channel")
    }

    fn send(&mut self, event: Event) {
        self.told.clear();
        for effect in self.desk.on_event(self.now, event) {
            let route = |what: &str, route: Route| format!("{what} {}", route.as_str());
            let (what, who) = match effect {
                Effect::Spawn(by) => (route("spawn", by), None),
                Effect::Load(by) => (route("load", by), None),
                Effect::Look => ("look".to_owned(), None),
                Effect::Fetch => ("fetch".to_owned(), None),
                Effect::DropFetch => ("drop fetch".to_owned(), None),
                Effect::Close => ("close".to_owned(), None),
                Effect::Kill => ("kill".to_owned(), None),
                Effect::Decode(job) => ("decode".to_owned(), Some(job.tenant)),
                Effect::Cancel(job) => ("cancel".to_owned(), Some(job.tenant)),
                Effect::Opened(tenant) => {
                    self.channel(tenant).1.seat = "seated";
                    ("opened".to_owned(), Some(tenant))
                }
                Effect::Refused(tenant, _) => ("refused".to_owned(), Some(tenant)),
                Effect::Evicted(tenant, _) => ("evicted".to_owned(), Some(tenant)),
                Effect::Gone(tenant) => ("gone".to_owned(), Some(tenant)),
                Effect::Answer(job, answer) => {
                    let known = self.channel(job.tenant).1.jobs.remove(&job);
                    assert!(known, "{job:?} was answered twice");
                    let what = match answer {
                        Answer::Heard { .. } => "heard",
                        Answer::Failed { .. } => "failed",
                        Answer::Expired => "expired",
                        Answer::Skipped => "skipped",
                    };
                    (what.to_owned(), Some(job.tenant))
                }
                Effect::Note(_) => continue,
            };
            let who = who.map(|tenant| {
                let (name, channel) = self.channel(tenant);
                if matches!(what.as_str(), "refused" | "evicted" | "gone") {
                    channel.seat = "none";
                    channel.jobs.clear();
                }
                name.clone()
            });
            self.told.insert((what, who.unwrap_or_default()));
        }
    }
}

impl Driver for Room {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::desk::seen"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(has: bool) => *self = Room::new(has),
            userStarts(who: String) => {
                self.numbered += 1;
                let tenant = self.numbered;
                let channel = self.channels.get_mut(&who).expect("a channel");
                channel.tenant = tenant;
                channel.seat = "waiting";
                self.send(Event::Open {
                    tenant,
                    setup: Setup {
                        model: Model::QwenGpu,
                        device: "auto".into(),
                        words: [].into(),
                    },
                });
            },
            sentenceEnds(who: String) => {
                self.numbered += 1;
                let channel = self.channels.get_mut(&who).expect("a channel");
                let job = JobId {
                    tenant: channel.tenant,
                    number: self.numbered,
                };
                channel.jobs.insert(job);
                self.send(Event::Submit {
                    job,
                    expires: self.now.after(EXPIRY * SECOND),
                    preview: false,
                });
            },
            userStops(who: String) => {
                let channel = self.channels.get_mut(&who).expect("a channel");
                channel.seat = "leaving";
                channel.jobs.clear();
                let tenant = channel.tenant;
                self.send(Event::Leave { tenant, at_once: true });
            },
            workerFinds => {
                let gpus: Arc<[Gpu]> = [Gpu {
                    id: "gpu:0".into(),
                    name: "GPU 0".into(),
                    description: "NVIDIA GeForce RTX 4070".into(),
                    runs_cuda: self.nvidia,
                }]
                .into();
                self.send(Event::Found(gpus));
            },
            filesCome(whole: bool) => self.send(Event::Fetched(whole)),
            workerLoads => self.send(Event::Loaded),
            workerRefuses => self.send(Event::Refused(Trouble::new("backend_failure"))),
            workerAnswers => self.send(Event::Answered(Ok(Heard {
                text: "text".into(),
                language: None,
            }))),
            workerCancels => self.send(Event::Answered(Err(Trouble::new("cancelled")))),
            workerFails => self.send(Event::Answered(Err(Trouble::new("decode_failure")))),
            workerExits => self.send(Event::Exited(Trouble::new("worker_process_exited"))),
            timePasses(seconds: u64) => {
                let wake = self.desk.next_wake().map_or(u64::MAX, |wake| wake.since(self.now));
                self.now = self.now.after(wake.min(seconds * SECOND));
                self.send(Event::Tick);
            },
        })
    }
}

#[quint_run(
    spec = "spec/desk.qnt",
    main = "real",
    max_samples = 600,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_shared_worker_follows_the_spec() -> impl Driver {
    Room::new(false)
}

#[quint_run(
    spec = "spec/desk.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 600,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_shared_worker_follows_the_spec_when_both_channels_talk() -> impl Driver {
    Room::new(false)
}
