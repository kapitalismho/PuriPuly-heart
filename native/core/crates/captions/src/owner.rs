use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Clock, Failure, Piece, Turn, TurnId, paths};
use puripuly_messages::renderer::{
    Bounds, FromRenderer, Interaction, InteractionMode, Look, RendererFailure, Surface, ToRenderer,
};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::time::sleep_until;

use crate::child::{Child, News, Renderers};
use crate::machine::{Command, Effect, Event, Launch, Machine, Place, Unavailable, WindowLook};
use crate::program::centered;
use crate::status::{Cause, Guide, GuideRequest, Lifecycle, Report, Settings, Status};
use crate::wire;

pub trait Guides: Send + Sync + 'static {
    fn guide(&self, request: &GuideRequest) -> Guide;
}

pub struct Setup {
    pub settings: Settings,
    pub renderers: Renderers,
    pub guides: Arc<dyn Guides>,
    pub clock: Clock,
    pub log_directory: PathBuf,
}

impl Setup {
    pub fn new(settings: Settings, guides: Arc<dyn Guides>, clock: Clock) -> Self {
        Self {
            settings,
            renderers: Renderers::from_environment(),
            guides,
            clock,
            log_directory: paths::user_data(),
        }
    }
}

enum Request {
    Command(Command, oneshot::Sender<Result<Status, Unavailable>>),
    Event(Event),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct CaptionsHandle {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

pub fn start(setup: Setup) -> (CaptionsHandle, UnboundedReceiver<Report>) {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (reports, outbox) = mpsc::unbounded_channel();
    let machine = Machine::new(setup.settings);
    let (status, watching) = watch::channel(machine.status());
    let owner = Owner {
        machine,
        renderers: setup.renderers,
        guides: setup.guides,
        clock: setup.clock,
        log_directory: setup.log_directory,
        child: None,
        failure: None,
        said: None,
        status,
        reports,
        closing: Vec::new(),
    };
    tokio::spawn(owner.run(inbox));
    (
        CaptionsHandle {
            requests,
            status: watching,
        },
        outbox,
    )
}

impl CaptionsHandle {
    pub async fn command(&self, command: Command) -> Result<Status, Unavailable> {
        let (reply, answer) = oneshot::channel();
        self.requests
            .send(Request::Command(command, reply))
            .map_err(|_| Unavailable)?;
        answer.await.unwrap_or(Err(Unavailable))
    }

    pub fn status(&self) -> Status {
        self.status.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn settled(&self) -> Status {
        let mut status = self.status.clone();
        match status.wait_for(Status::settled).await {
            Ok(settled) => settled.clone(),
            Err(_) => self.status(),
        }
    }

    pub fn turn(&self, turn: Arc<Turn>) {
        self.tell(Event::Turn(turn));
    }

    pub fn withdrawn(&self, turn: TurnId) {
        self.tell(Event::Withdrawn(turn));
    }

    pub fn piece(&self, piece: Arc<Piece>) {
        self.tell(Event::Piece(piece));
    }

    pub fn piece_frozen(&self, piece: TurnId, may_return: bool) {
        self.tell(Event::PieceFrozen { piece, may_return });
    }

    pub fn piece_gone(&self, piece: TurnId) {
        self.tell(Event::PieceGone(piece));
    }

    pub fn pieces_stopped(&self) {
        self.tell(Event::PiecesStopped);
    }

    pub fn guide(&self, request: GuideRequest, guide: Guide) {
        self.tell(Event::Guide(request, guide));
    }

    pub fn guides_changed(&self) {
        self.tell(Event::GuidesChanged);
    }

    pub fn notify(&self, text: &str, ttl_ms: u64) {
        self.tell(Event::Notice(wire::notice(text, ttl_ms)));
    }

    pub fn clear_notice(&self) {
        self.tell(Event::Notice(None));
    }

    pub async fn close(&self) {
        let (reply, answer) = oneshot::channel();
        if self.requests.send(Request::Close(reply)).is_ok() {
            let _ = answer.await;
        }
    }

    fn tell(&self, event: Event) {
        let _ = self.requests.send(Request::Event(event));
    }
}

struct Owner {
    machine: Machine,
    renderers: Renderers,
    guides: Arc<dyn Guides>,
    clock: Clock,
    log_directory: PathBuf,
    child: Option<Child>,
    failure: Option<(Cause, Arc<Failure>)>,
    said: Option<Said>,
    status: watch::Sender<Status>,
    reports: UnboundedSender<Report>,
    closing: Vec<oneshot::Sender<()>>,
}

enum Said {
    Detail(String),
    Failure(RendererFailure),
}

impl Owner {
    async fn run(mut self, mut inbox: UnboundedReceiver<Request>) {
        loop {
            let wake = self
                .machine
                .next_wake()
                .map(|at| self.clock.instant(at).into());
            let news = async {
                match &mut self.child {
                    Some(child) => child.news().await,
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
                    Some(Request::Command(command, reply)) => {
                        let answer = if self.closing.is_empty() {
                            self.machine.accepts(&command)
                        } else {
                            Err(Unavailable)
                        };
                        if answer.is_ok() {
                            self.apply(Event::Command(command));
                        }
                        let _ = reply.send(answer.map(|()| self.status.borrow().clone()));
                    }
                    Some(Request::Event(event)) => self.apply(event),
                    Some(Request::Close(reply)) => {
                        self.closing.push(reply);
                        self.apply(Event::Command(Command::Set(false)));
                    }
                    None => return,
                },
                news = news => self.hear(news),
                () = alarm => self.apply(Event::Tick),
            }
            if !self.closing.is_empty() && self.status.borrow().lifecycle == Lifecycle::Off {
                for reply in self.closing {
                    let _ = reply.send(());
                }
                return;
            }
        }
    }

    fn hear(&mut self, news: News) {
        let event = match news {
            News::NotStarted(unusable) => {
                self.child = None;
                self.said = Some(Said::Detail(unusable.detail));
                Event::NotStarted(unusable.cause)
            }
            News::Heard(message) => {
                if let FromRenderer::Failed(failure) = &message {
                    self.said = Some(Said::Failure(failure.clone()));
                }
                Event::Renderer(message)
            }
            News::Exited(exit) => {
                self.child = None;
                Event::Exited(exit)
            }
        };
        self.apply(event);
        self.said = None;
    }

    fn apply(&mut self, event: Event) {
        let now = self.clock.now();
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(now, event) {
                self.carry_out(effect, &mut events);
            }
        }
        if let Some(frame) = self.machine.next_frame(now) {
            let scene = wire::scene(frame, |at| self.clock.wall_ms(at));
            if let Some(child) = &self.child {
                child.show(scene);
            }
        }
        let mut status = self.machine.status();
        status.failure = self
            .failure
            .as_ref()
            .filter(|(cause, _)| status.cause == Some(*cause))
            .map(|(_, failure)| failure.clone());
        self.status.send_if_modified(|shown| {
            let changed = *shown != status;
            if changed {
                if shown.lifecycle != status.lifecycle {
                    log::info!("captions: {}", status.lifecycle.as_str());
                }
                *shown = status;
            }
            changed
        });
    }

    fn carry_out(&mut self, effect: Effect, events: &mut VecDeque<Event>) {
        match effect {
            Effect::Start(launch) => {
                let surface = self.surface(launch);
                self.child = Some(Child::start(&self.renderers, surface));
            }
            Effect::Notice(Some(notice)) => self.tell(&ToRenderer::Notice(notice)),
            Effect::Notice(None) => self.tell(&ToRenderer::ClearNotice),
            Effect::Move(place) => self.tell(&ToRenderer::Bounds(bounds(place))),
            Effect::Look(shown) => self.tell(&ToRenderer::Look(look(shown))),
            Effect::Interaction(mode) => {
                self.tell(&ToRenderer::Interaction(Interaction { mode }));
            }
            Effect::Close => {
                if let Some(child) = &mut self.child {
                    child.close();
                }
            }
            Effect::Kill => {
                if let Some(child) = &mut self.child {
                    child.kill();
                }
            }
            Effect::Report(report) => {
                let _ = self.reports.send(report);
            }
            Effect::Failed(cause) => self.remember(cause),
            Effect::Read(request) => {
                let guide = self.guides.guide(&request);
                if guide != Guide::None {
                    events.push_back(Event::Guide(request, guide));
                }
            }
        }
    }

    fn remember(&mut self, cause: Cause) {
        let mut failure = Failure::new("captions", "renderer", cause.as_str(), cause.category());
        match self.said.take() {
            Some(Said::Detail(detail)) => failure = failure.with("detail", detail),
            Some(Said::Failure(said)) => {
                if let Ok(said) = serde_json::to_value(said) {
                    failure = failure.with("renderer", said);
                }
            }
            None => {}
        }
        log::warn!(
            "{failure} {}",
            serde_json::Value::from_iter(failure.fields.clone())
        );
        self.failure = Some((cause, Arc::new(failure)));
    }

    fn tell(&self, message: &ToRenderer) {
        if let Some(child) = &self.child {
            child.tell(message);
        }
    }

    fn surface(&self, launch: Launch) -> Surface {
        match launch {
            Launch::SteamVr { compatibility } => Surface::Steamvr {
                compatibility,
                log_directory: self.log_directory.clone(),
            },
            Launch::Desktop {
                locale,
                place,
                look: shown,
            } => Surface::Desktop {
                locale: locale.to_string(),
                bounds: bounds(place),
                look: look(shown),
                mode: InteractionMode::Edit,
            },
        }
    }
}

fn bounds(place: Place) -> Bounds {
    let (width, height) = place.size.pixels();
    let (x, y) = place.position.map_or_else(
        || centered(width, height),
        |position| (position.x, position.y),
    );
    Bounds {
        x,
        y,
        width,
        height,
    }
}

fn look(shown: WindowLook) -> Look {
    Look {
        background_alpha: shown.background_alpha,
        swap_caption_languages: shown.swap_languages,
    }
}
