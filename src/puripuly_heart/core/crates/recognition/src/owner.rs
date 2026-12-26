use std::collections::HashMap;
use std::sync::Arc;

use puripuly_base::speech::{Heard, Recognized, Recognizer, SegmentId};
use puripuly_base::{Channel, Clock, Time};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;
use tokio::time::sleep_until;

use crate::log_lines;
use crate::machine::{Choice, Effect, Event, Machine, SessionId, Stop};
use crate::service::{News, Order, Service};
use crate::status::{Phase, Status};

enum Request {
    Event(Event),
    Choose(Arc<Recognizer>, Arc<dyn Service>),
}

#[derive(Clone)]
pub struct Recognition {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

pub fn start(channel: Channel, clock: Clock) -> (Recognition, UnboundedReceiver<Recognized>) {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (recognized, outbox) = mpsc::unbounded_channel();
    let (news, arriving) = mpsc::unbounded_channel();
    let (status, watching) = watch::channel(Status::default());
    let owner = Owner {
        channel,
        clock,
        machine: Machine::new(channel),
        services: Vec::new(),
        chosen: 0,
        sessions: HashMap::new(),
        news,
        recognized,
        status,
    };
    tokio::spawn(owner.run(inbox, arriving));
    let handle = Recognition {
        requests,
        status: watching,
    };
    (handle, outbox)
}

impl Recognition {
    pub fn choose(&self, recognizer: Arc<Recognizer>, service: Arc<dyn Service>) {
        self.request(Request::Choose(recognizer, service));
    }

    pub fn start(&self) {
        self.tell(Event::Start);
    }

    pub fn stop(&self, stop: Stop) {
        self.tell(Event::Stop(stop));
    }

    pub fn heard(&self, heard: Heard) {
        self.tell(Event::Heard(heard));
    }

    pub fn early_useful(&self, early: bool) {
        self.tell(Event::Wanted { early });
    }

    pub fn holding(&self, segments: Vec<SegmentId>) {
        self.tell(Event::Holding(segments));
    }

    pub fn fresh_since(&self, since: Option<Time>) {
        self.tell(Event::FreshSince(since));
    }

    pub fn status(&self) -> Status {
        self.status.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn close(self) {
        let Self {
            requests,
            mut status,
        } = self;
        let _ = requests.send(Request::Event(Event::Stop(Stop::Now)));
        drop(requests);
        let _ = status.wait_for(|status| status.phase == Phase::Off).await;
    }

    fn tell(&self, event: Event) {
        self.request(Request::Event(event));
    }

    fn request(&self, request: Request) {
        let _ = self.requests.send(request);
    }
}

struct Owner {
    channel: Channel,
    clock: Clock,
    machine: Machine,
    services: Vec<(Arc<Choice>, Arc<dyn Service>)>,
    chosen: u64,
    sessions: HashMap<SessionId, UnboundedSender<Order>>,
    news: UnboundedSender<(SessionId, News)>,
    recognized: UnboundedSender<Recognized>,
    status: watch::Sender<Status>,
}

impl Owner {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut arriving: UnboundedReceiver<(SessionId, News)>,
    ) {
        let mut open = true;
        while open || self.machine.status().phase != Phase::Off {
            let wake = self.machine.next_wake().map(|at| self.clock.instant(at));
            let alarm = async {
                match wake {
                    Some(wake) => sleep_until(wake.into()).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                Some((session, news)) = arriving.recv() => {
                    if news == News::Released {
                        self.sessions.remove(&session);
                    }
                    self.handle(Event::News(session, Box::new(news)));
                }
                request = inbox.recv(), if open => match request {
                    Some(Request::Event(event)) => self.handle(event),
                    Some(Request::Choose(recognizer, service)) => {
                        self.choose(recognizer, service);
                    }
                    None => {
                        open = false;
                        self.handle(Event::Stop(Stop::Now));
                    }
                },
                () = alarm => self.handle(Event::Tick),
            }
        }
    }

    fn choose(&mut self, recognizer: Arc<Recognizer>, service: Arc<dyn Service>) {
        self.chosen += 1;
        let choice = Arc::new(Choice {
            number: self.chosen,
            recognizer,
            terms: service.terms(self.channel),
        });
        self.services.push((choice.clone(), service));
        self.handle(Event::Choose(choice));
    }

    fn handle(&mut self, event: Event) {
        let now = self.clock.now();
        for effect in self.machine.on_event(now, event) {
            match effect {
                Effect::Open(session, choice) => self.open(session, &choice),
                Effect::Order(session, order) => {
                    if let Some(orders) = self.sessions.get(&session) {
                        let _ = orders.send(order);
                    }
                }
                Effect::Left { choice, returning } => {
                    if let Some(service) = self.service(&choice) {
                        service.left(self.channel, returning);
                    }
                }
                Effect::Say(recognized) => {
                    let _ = self.recognized.send(recognized);
                }
                Effect::Note(note) => log_lines::write(self.channel, &note),
            }
        }
        self.services
            .retain(|(choice, _)| self.machine.may_use(choice));
        let status = self.machine.status();
        self.status.send_if_modified(|known| {
            let changed = *known != status;
            if changed {
                *known = status;
            }
            changed
        });
    }

    fn open(&mut self, id: SessionId, choice: &Arc<Choice>) {
        let Some(service) = self.service(choice) else {
            return;
        };
        let session = service.open(self.channel, choice.recognizer.clone(), self.clock);
        self.sessions.insert(id, session.orders);
        let news = self.news.clone();
        let mut arriving = session.news;
        tokio::spawn(async move {
            while let Some(arrived) = arriving.recv().await {
                if arrived == News::Released {
                    break;
                }
                let _ = news.send((id, arrived));
            }
            let _ = news.send((id, News::Released));
        });
    }

    fn service(&self, choice: &Arc<Choice>) -> Option<Arc<dyn Service>> {
        self.services
            .iter()
            .find(|(known, _)| known == choice)
            .map(|(_, service)| service.clone())
    }
}
