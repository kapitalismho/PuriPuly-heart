use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use puripuly_base::speech::{Outcome, Recognizer};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_recognition::{Manners, News, Order, Refusal, Service, Session, Speech, Terms};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;

use crate::catalog::{self, Model, Place};
use crate::desk::{Event as DeskEvent, Setup, TenantId, Trouble};
use crate::owner::{DeskHandle, Status, Told, Work};
use crate::packages::Packages;
use crate::seat::{Attempt, Effect, End, Event, Seat, Task};
use crate::worker::Programs;

const FINAL_WITHIN: Duration = Duration::from_secs(45);
const AUTOMATIC: &str = "local_cpu_auto";

#[derive(Clone)]
pub struct Local {
    gpu: DeskHandle,
    own: DeskHandle,
    peer: DeskHandle,
    packages: Arc<dyn Packages>,
    numbers: Arc<AtomicU64>,
    clock: Clock,
}

pub fn start(packages: Arc<dyn Packages>, programs: Programs, clock: Clock) -> Local {
    let desk = |place, channel| {
        DeskHandle::start(place, channel, packages.clone(), programs.clone(), clock)
    };
    Local {
        gpu: desk(Place::Gpu, None),
        own: desk(Place::Cpu, Some(Channel::Own)),
        peer: desk(Place::Cpu, Some(Channel::Peer)),
        numbers: Arc::default(),
        packages,
        clock,
    }
}

impl Local {
    pub fn service(&self, provider: &str, device: &str, words: Vec<Arc<str>>) -> Arc<dyn Service> {
        Arc::new(LocalService {
            local: self.clone(),
            number: self.number(),
            provider: provider.into(),
            device: device.into(),
            words: words.into(),
        })
    }

    pub fn gpu(&self) -> watch::Receiver<Status> {
        self.gpu.status()
    }

    pub fn processor(&self, channel: Channel) -> watch::Receiver<Status> {
        self.desk(Place::Cpu, channel).status()
    }

    pub fn look_for_gpus(&self) {
        self.gpu.tell(DeskEvent::Look);
    }

    pub async fn release(&self, model: Model) -> bool {
        match model.place() {
            Place::Gpu => self.gpu.release(model).await,
            Place::Cpu => {
                let (own, peer) = tokio::join!(self.own.release(model), self.peer.release(model));
                own && peer
            }
        }
    }

    fn number(&self) -> u64 {
        self.numbers.fetch_add(1, Ordering::Relaxed)
    }

    fn desk(&self, place: Place, channel: Channel) -> &DeskHandle {
        match (place, channel) {
            (Place::Gpu, _) => &self.gpu,
            (Place::Cpu, Channel::Own) => &self.own,
            (Place::Cpu, Channel::Peer) => &self.peer,
        }
    }
}

struct LocalService {
    local: Local,
    number: u64,
    provider: Arc<str>,
    device: Arc<str>,
    words: Arc<[Arc<str>]>,
}

impl Service for LocalService {
    fn provider(&self) -> &str {
        &self.provider
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms {
            ready_within: None,
            opens_at_start: true,
            overlapping: false,
        }
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, _clock: Clock) -> Session {
        self.sit(channel, recognizer, true, [].into())
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        _clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        self.sit(channel, recognizer, false, words)
    }

    fn left(&self, channel: Channel, returning: bool) {
        for place in [Place::Cpu, Place::Gpu] {
            self.local.desk(place, channel).tell(DeskEvent::LetGo {
                by: self.number,
                returning,
            });
        }
    }
}

impl LocalService {
    fn sit(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        waits: bool,
        words: Arc<[String]>,
    ) -> Session {
        let (language, _) = catalog::source(&recognizer.source);
        let model = Model::chosen(&self.provider, language);
        let automatic = &*self.provider == AUTOMATIC;
        let local = self.local.clone();
        let provider = self.provider.clone();
        let setup = model.map(|model| Setup {
            model,
            device: match model.place() {
                Place::Gpu => self.device.clone(),
                Place::Cpu => "cpu".into(),
            },
            words: if model == Model::Kanaria {
                self.words.clone()
            } else {
                [].into()
            },
        });
        if let Some(setup) = &setup {
            local
                .desk(setup.model.place(), channel)
                .tell(DeskEvent::Hold {
                    by: self.number,
                    setup: setup.clone(),
                });
        }
        Session::start(move |orders, news| async move {
            let trouble = match setup {
                None => "unsupported_source_language",
                Some(_) if automatic && !local.has_all_for_the_processor().await => "model_missing",
                Some(setup) => {
                    let sitting = Sitting {
                        desk: local.desk(setup.model.place(), channel).clone(),
                        tenant: local.number(),
                        task: Task::new(setup.model, channel, &recognizer.source),
                        words,
                        clock: local.clock,
                        news,
                        totals: Totals::default(),
                        provider,
                    };
                    sitting.run(setup, waits, orders).await;
                    return;
                }
            };
            let _ = news.send(News::Lost(refusal(&Trouble::new(trouble))));
        })
    }
}

impl Local {
    async fn has_all_for_the_processor(&self) -> bool {
        for model in Model::ALL {
            if model.place() == Place::Cpu && self.packages.installed(model).await.is_none() {
                return false;
            }
        }
        true
    }
}

struct Sitting {
    desk: DeskHandle,
    tenant: TenantId,
    task: Task,
    words: Arc<[String]>,
    clock: Clock,
    news: UnboundedSender<News>,
    totals: Totals,
    provider: Arc<str>,
}

impl Sitting {
    async fn run(mut self, setup: Setup, waits: bool, mut orders: UnboundedReceiver<Order>) {
        let mut told = self.desk.open(self.tenant, setup, waits);
        let mut seat = Seat::new(self.tenant, self.task.clone());
        while !seat.left() {
            let event = tokio::select! {
                order = orders.recv() => {
                    Event::Order(order.unwrap_or(Order::Close))
                }
                told = told.recv() => match told {
                    Some(Told::Opened) => {
                        self.say(News::Ready(Manners {
                            member: None,
                            continuous: false,
                            at_once: 2,
                            longest_session: None,
                            closes_when_idle: None,
                            final_within: FINAL_WITHIN,
                        }));
                        continue;
                    }
                    Some(Told::Started(job)) => Event::Started(job),
                    Some(Told::Answer(job, answer)) => Event::Answer(job, answer),
                    Some(Told::Refused(trouble)) => {
                        self.say(News::Lost(refusal(&trouble)));
                        break;
                    }
                    Some(Told::Evicted(trouble)) => {
                        self.act(&mut seat, Event::Evicted(trouble.clone()));
                        self.say(News::Lost(refusal(&trouble)));
                        break;
                    }
                    None => break,
                },
            };
            self.act(&mut seat, event);
        }
        self.totals.log(&self.provider, self.task.channel);
    }

    fn act(&mut self, seat: &mut Seat, event: Event) {
        for effect in seat.on_event(self.clock.now(), event) {
            match effect {
                Effect::Submit {
                    job,
                    sound,
                    expires,
                    preview,
                } => {
                    let work = Work {
                        channel: self.task.channel,
                        language: self.task.hint.clone(),
                        words: self.words.clone(),
                        sound,
                    };
                    self.desk.submit(job, work, expires, preview);
                }
                Effect::Withdraw(job) => self.desk.tell(DeskEvent::Withdraw(job)),
                Effect::Leave => self.desk.tell(DeskEvent::Leave(self.tenant)),
                Effect::Sent { segment, up_to } => self.say(News::Sent {
                    segment: Some(segment),
                    up_to,
                }),
                Effect::Guess {
                    segment,
                    transcript,
                    early,
                } => self.say(News::Guess {
                    speech: Speech::Segment(segment),
                    transcript,
                    settled: 0,
                    early,
                }),
                Effect::Closed {
                    segment,
                    end,
                    joined,
                } => self.say(News::Closed {
                    speech: Speech::Segment(segment),
                    outcome: outcome(end),
                    joined,
                }),
                Effect::Decoded(attempt) => {
                    attempt_line(self.task.channel, &self.provider, &attempt);
                    self.totals.add(&attempt);
                }
            }
        }
    }

    fn say(&self, news: News) {
        let _ = self.news.send(news);
    }
}

#[derive(Default)]
struct Totals {
    count: u32,
    audio_ms: f64,
    decode_ms: f64,
    shares: f64,
}

impl Totals {
    fn add(&mut self, attempt: &Attempt) {
        if attempt.result != "failure" && attempt.audio_ms > 0.0 {
            self.count += 1;
            self.audio_ms += attempt.audio_ms;
            self.decode_ms += attempt.decode_ms as f64;
            self.shares += attempt.decode_ms as f64 / attempt.audio_ms;
        }
    }

    fn log(&self, provider: &str, channel: Channel) {
        if self.count > 0 {
            log::info!(
                "[STT][{provider}][{}] Session summary: utterances={} total_audio_ms={:.1} total_inference_ms={:.1} weighted_total_rtf={:.3} mean_rtf={:.3}",
                if channel == Channel::Own {
                    "self"
                } else {
                    "peer"
                },
                self.count,
                self.audio_ms,
                self.decode_ms,
                self.decode_ms / self.audio_ms,
                self.shares / f64::from(self.count),
            );
        }
    }
}

fn attempt_line(channel: Channel, provider: &str, attempt: &Attempt) {
    let (label, name) = match channel {
        Channel::Own => ("Self", "self"),
        Channel::Peer => ("Peer", "peer"),
    };
    let worker_ms = attempt.worker.map_or_else(
        || "none".to_owned(),
        |took| format!("{:.1}", took.as_secs_f64() * 1000.0),
    );
    log::info!(
        "[Recognition] decoded channel={name} utterance_id={} provider={provider} result={} from_preview={} decode_ms={} queue_ms={} worker_ms={worker_ms}",
        attempt.segment.number,
        attempt.result,
        u8::from(attempt.result == "early"),
        attempt.decode_ms,
        attempt.queue_ms,
    );
    let line = format!(
        "[{label} · Recognition] · Audio {:.2} s · Decode {:.2} s · RTF {:.3} · Result {} · Queue {:.2} s",
        attempt.audio_ms / 1000.0,
        attempt.decode_ms as f64 / 1000.0,
        attempt.decode_ms as f64 / attempt.audio_ms.max(1.0),
        attempt.result,
        attempt.queue_ms as f64 / 1000.0,
    );
    if attempt.result == "failure" {
        log::warn!("{line}");
    } else {
        log::info!("{line}");
    }
}

fn outcome(end: End) -> Outcome {
    match end {
        End::Final(transcript) => Outcome::Final(transcript),
        End::Empty => Outcome::Empty,
        End::Suppressed => Outcome::Suppressed,
        End::Expired => Outcome::Expired,
        End::Failed(trouble) => {
            let (code, category) = if &*trouble.code == "local_decode_timeout" {
                ("local_decode_timeout", FailureCategory::Timeout)
            } else {
                ("local_decode_failed", FailureCategory::Provider)
            };
            Outcome::Failed(described(
                Failure::new("asr_worker", "transcribe", code, category),
                &trouble,
            ))
        }
    }
}

fn refusal(trouble: &Trouble) -> Refusal {
    let category = match &*trouble.code {
        "unsupported_source_language" | "model_change_requires_quiesce" => {
            FailureCategory::Configuration
        }
        "worker_start_timeout" | "local_decode_timeout" => FailureCategory::Timeout,
        "model_missing" | "worker_executable_missing" | "device_unavailable" => {
            FailureCategory::Unavailable
        }
        _ => FailureCategory::Provider,
    };
    Refusal {
        failure: described(
            Failure::new("asr_worker", "process_lifecycle", &trouble.code, category),
            trouble,
        ),
        again: false,
        rest: None,
    }
}

fn described(failure: Failure, trouble: &Trouble) -> Failure {
    let mut failure = failure.with("native_classification", &*trouble.code);
    if let Some((reason, status)) = &trouble.native {
        failure = failure
            .with("native_reason", &**reason)
            .with("native_status", *status);
    }
    match trouble.exit {
        Some(exit) => failure.with("exit_code", exit),
        None => failure,
    }
}
