use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Channel, Clock, Time};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::time::sleep_until;

use crate::catalog::{Model, Place};
use crate::desk::{
    Answer, Desk, Effect, Event, JobId, Note, Route, Setup, Stage, TenantId, Trouble,
};
use crate::gpu::{self, FoundGpu, Gpu};
use crate::packages::{Packages, Waiting};
use crate::seat::Sound;
use crate::worker::{Engine, Loaded, News, Order, Plan, Programs, Worker};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub stage: Stage,
    pub model: Option<Model>,
    pub gpus: Option<Arc<[Gpu]>>,
    pub backend: Option<Arc<str>>,
    pub device: Option<Arc<str>>,
    pub failure: Option<Trouble>,
}

pub(crate) enum Told {
    Opened,
    Refused(Trouble),
    Evicted(Trouble),
    Started(JobId),
    Answer(JobId, Answer),
}

pub(crate) struct Work {
    pub channel: Channel,
    pub language: Option<Arc<str>>,
    pub words: Arc<[String]>,
    pub sound: Sound,
}

enum Request {
    Open {
        tenant: TenantId,
        setup: Setup,
        waits: bool,
        told: UnboundedSender<Told>,
    },
    Submit {
        job: JobId,
        work: Work,
        expires: Time,
        preview: bool,
    },
    Tell(Event),
    Release(Model, oneshot::Sender<bool>),
}

#[derive(Clone)]
pub(crate) struct DeskHandle {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

impl DeskHandle {
    pub fn start(
        place: Place,
        channel: Option<Channel>,
        packages: Arc<dyn Packages>,
        programs: Programs,
        clock: Clock,
    ) -> Self {
        let (requests, inbox) = mpsc::unbounded_channel();
        let desk = Desk::new(place);
        let (status, watching) = watch::channel(status(&desk, None));
        let owner = Owner {
            desk,
            channel,
            packages,
            programs,
            clock,
            worker: None,
            fetching: None,
            cuda: None,
            loaded: None,
            callers: BTreeMap::new(),
            work: BTreeMap::new(),
            releasing: BTreeMap::new(),
            asked: 0,
            status,
        };
        tokio::spawn(owner.run(inbox));
        Self {
            requests,
            status: watching,
        }
    }

    pub fn status(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub fn open(&self, tenant: TenantId, setup: Setup, waits: bool) -> UnboundedReceiver<Told> {
        let (told, heard) = mpsc::unbounded_channel();
        let _ = self.requests.send(Request::Open {
            tenant,
            setup,
            waits,
            told,
        });
        heard
    }

    pub fn submit(&self, job: JobId, work: Work, expires: Time, preview: bool) {
        let _ = self.requests.send(Request::Submit {
            job,
            work,
            expires,
            preview,
        });
    }

    pub fn tell(&self, event: Event) {
        let _ = self.requests.send(Request::Tell(event));
    }

    pub async fn release(&self, model: Model) -> bool {
        let (reply, answer) = oneshot::channel();
        let _ = self.requests.send(Request::Release(model, reply));
        answer.await.unwrap_or(true)
    }
}

struct Owner {
    desk: Desk,
    channel: Option<Channel>,
    packages: Arc<dyn Packages>,
    programs: Programs,
    clock: Clock,
    worker: Option<Worker>,
    fetching: Option<Waiting<'static, Option<PathBuf>>>,
    cuda: Option<PathBuf>,
    loaded: Option<Loaded>,
    callers: BTreeMap<TenantId, UnboundedSender<Told>>,
    work: BTreeMap<JobId, Work>,
    releasing: BTreeMap<u64, oneshot::Sender<bool>>,
    asked: u64,
    status: watch::Sender<Status>,
}

impl Owner {
    async fn run(mut self, mut inbox: UnboundedReceiver<Request>) {
        loop {
            let wake = self
                .desk
                .next_wake()
                .map(|at| self.clock.instant(at).into());
            let news = async {
                match &mut self.worker {
                    Some(worker) => worker.news().await,
                    None => std::future::pending().await,
                }
            };
            let fetched = async {
                match &mut self.fetching {
                    Some(fetching) => fetching.await,
                    None => std::future::pending().await,
                }
            };
            let alarm = async {
                match wake {
                    Some(wake) => sleep_until(wake).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(request) => self.answer(request),
                    None => return,
                },
                news = news => self.hear(news),
                folder = fetched => {
                    self.fetching = None;
                    self.cuda = folder;
                    self.apply(Event::Fetched(self.cuda.is_some()));
                }
                () = alarm => self.apply(Event::Tick),
            }
        }
    }

    fn answer(&mut self, request: Request) {
        match request {
            Request::Open {
                tenant,
                setup,
                waits,
                told,
            } => {
                self.callers.insert(tenant, told);
                self.apply(if waits {
                    Event::Open { tenant, setup }
                } else {
                    Event::OpenAtOnce { tenant, setup }
                });
            }
            Request::Submit {
                job,
                work,
                expires,
                preview,
            } => {
                if self.callers.contains_key(&job.tenant) {
                    self.work.insert(job, work);
                    self.apply(Event::Submit {
                        job,
                        expires,
                        preview,
                    });
                }
            }
            Request::Tell(event) => {
                match &event {
                    Event::Withdraw(job) => {
                        self.work.remove(job);
                    }
                    Event::Leave(tenant) => {
                        self.forget(*tenant);
                        self.callers.remove(tenant);
                    }
                    _ => {}
                }
                self.apply(event);
            }
            Request::Release(model, reply) => {
                self.asked += 1;
                self.releasing.insert(self.asked, reply);
                self.apply(Event::Release {
                    number: self.asked,
                    model,
                });
            }
        }
    }

    fn hear(&mut self, news: News) {
        let event = match news {
            News::Found(gpus) => Event::Found(gpus.into_iter().map(FoundGpu::judge).collect()),
            News::Loaded(loaded) => {
                if self
                    .desk
                    .setup()
                    .is_some_and(|setup| setup.model.place() == Place::Gpu)
                {
                    log::info!(
                        "[GPU ASR] backend={} device={}",
                        loaded.backend,
                        loaded.device
                    );
                }
                if loaded.rejected_words > 0 {
                    log::warn!(
                        "[STT][local_kanaria_ja] Kanaria rejected {} word recognition hints",
                        loaded.rejected_words
                    );
                }
                self.loaded = Some(loaded);
                Event::Loaded
            }
            News::Refused(trouble) => {
                if &*trouble.code == "model_invalid"
                    && let Some(setup) = self.desk.setup()
                {
                    self.packages.damaged(setup.model);
                }
                Event::Refused(trouble)
            }
            News::Answered(answer) => Event::Answered(answer),
            News::Exited(trouble) => {
                self.worker = None;
                self.loaded = None;
                Event::Exited(trouble)
            }
        };
        self.apply(event);
    }

    fn apply(&mut self, event: Event) {
        for effect in self.desk.on_event(self.clock.now(), event) {
            self.carry_out(effect);
        }
        let status = status(&self.desk, self.loaded.as_ref());
        self.status.send_if_modified(|shown| {
            let changed = *shown != status;
            if changed {
                *shown = status;
            }
            changed
        });
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Spawn(route) => {
                self.worker = Some(Worker::start(Plan {
                    programs: self.programs.clone(),
                    packages: self.packages.clone(),
                    engine: match self.desk.setup() {
                        Some(Setup {
                            model: Model::Tiny(pack, code),
                            ..
                        }) => Engine::Tiny(*pack, code),
                        Some(Setup {
                            model: Model::Kanaria,
                            words,
                            ..
                        }) => Engine::Kanaria(words.clone()),
                        _ => Engine::Speech,
                    },
                    cuda: self.cuda.clone().filter(|_| route == Route::Cuda),
                }));
            }
            Effect::Look => self.order(Order::Look),
            Effect::Fetch => self.fetching = Some(self.packages.fetch_cuda()),
            Effect::DropFetch => {
                self.fetching = None;
                self.packages.stop_fetching();
            }
            Effect::Load(route, model) => {
                let device = match (self.desk.gpus(), self.desk.setup()) {
                    (Some(gpus), Some(setup)) => gpu::bound(gpus, &setup.device),
                    _ => Route::Cpu.as_str().into(),
                };
                self.order(Order::Load {
                    model,
                    route,
                    device,
                    channel: self.channel.map(channel_name),
                });
            }
            Effect::Decode(job) => {
                if let Some(work) = self.work.remove(&job) {
                    self.order(Order::Decode {
                        id: job.number,
                        channel: channel_name(work.channel),
                        language: work.language,
                        words: work.words,
                        sound: work.sound,
                    });
                    self.tell(job.tenant, Told::Started(job));
                }
            }
            Effect::Cancel(job) => self.order(Order::Cancel(job.number)),
            Effect::Close => self.order(Order::Close),
            Effect::Kill => self.order(Order::Kill),
            Effect::Opened(tenant) => self.tell(tenant, Told::Opened),
            Effect::Refused(tenant, trouble) => {
                self.tell(tenant, Told::Refused(trouble));
                self.forget(tenant);
                self.callers.remove(&tenant);
            }
            Effect::Evicted(tenant, trouble) => {
                self.tell(tenant, Told::Evicted(trouble));
                self.forget(tenant);
                self.callers.remove(&tenant);
            }
            Effect::Released(number, gone) => {
                if let Some(reply) = self.releasing.remove(&number) {
                    let _ = reply.send(gone);
                }
            }
            Effect::Answer(job, answer) => {
                self.work.remove(&job);
                self.tell(job.tenant, Told::Answer(job, answer));
            }
            Effect::Note(note) => self.note(note),
        }
    }

    fn note(&self, note: Note) {
        match note {
            Note::Vulkan { reason } => {
                log::warn!("Local ASR using Vulkan instead of CUDA ({reason})");
            }
            Note::Incomplete(trouble) => {
                if let Some((reason, status)) = trouble.native {
                    log::warn!(
                        "Local ASR utterance failed (cause={}; native_reason={reason}; native_status={status})",
                        trouble.code
                    );
                }
            }
            Note::Restarting(trouble) => {
                failed(&trouble);
                log::warn!(
                    "Local ASR worker restarting (cause={}; utterance retry=false)",
                    trouble.code
                );
            }
            Note::Recovered => {
                log::info!("Local ASR worker recovered (utterance retry=false)");
            }
            Note::GaveUp(trouble) => failed(&trouble),
        }
    }

    fn order(&self, order: Order) {
        if let Some(worker) = &self.worker {
            worker.order(order);
        }
    }

    fn tell(&self, tenant: TenantId, told: Told) {
        if let Some(caller) = self.callers.get(&tenant) {
            let _ = caller.send(told);
        }
    }

    fn forget(&mut self, tenant: TenantId) {
        self.work.retain(|job, _| job.tenant != tenant);
    }
}

fn failed(trouble: &Trouble) {
    let exit = trouble
        .exit
        .map_or_else(|| "unknown".to_owned(), |code| code.to_string());
    log::error!(
        "Local ASR worker failed (cause={}; exit code={exit})",
        trouble.code
    );
}

fn status(desk: &Desk, loaded: Option<&Loaded>) -> Status {
    Status {
        stage: desk.stage(),
        model: desk.setup().map(|setup| setup.model),
        gpus: desk.gpus().cloned(),
        backend: loaded.map(|loaded| loaded.backend.clone()),
        device: loaded.map(|loaded| loaded.device.clone()),
        failure: desk.failure().cloned(),
    }
}

fn channel_name(channel: Channel) -> &'static str {
    match channel {
        Channel::Own => "self",
        Channel::Peer => "peer",
    }
}
