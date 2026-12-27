use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::Recognized;
use puripuly_base::{Clock, Room};
use puripuly_child::{Child, End, Launch, Manner, News};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinSet;
use tokio::time::{MissedTickBehavior, interval, sleep_until};

use crate::carrier::{Do, Event as Carried};
use crate::grants::Grants;
use crate::helper::{Command, Event as Said, Init, LONGEST_LINE};
use crate::invitation::Group;
use crate::machine::{Effect, Event, Listening, Machine, Report};
use crate::network::{Addresses, Pulse, tell_changes};
use crate::program::Program;
use crate::status::Status;
use crate::wire::Secret;

const MANNER: Manner = Manner {
    name: "direct-link",
    below_normal: false,
    log: log::Level::Trace,
};
const PULSE: Duration = Duration::from_secs(1);

pub struct Setup {
    pub clock: Clock,
    pub program: Program,
    pub addresses: fn() -> Option<Addresses>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;

impl fmt::Display for Stopped {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Direct Link has ended")
    }
}

impl std::error::Error for Stopped {}

enum Order {
    Start(oneshot::Sender<()>),
    Stop(oneshot::Sender<()>),
    Invite(oneshot::Sender<String>),
    Join(String, oneshot::Sender<bool>),
}

enum Request {
    Order(Order),
    Event(Event),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Link {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

pub fn start(setup: Setup) -> (Link, UnboundedReceiver<Report>) {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (reports, outbox) = mpsc::unbounded_channel();
    let (status, watching) = watch::channel(Status::default());
    let (changes, changed) = mpsc::unbounded_channel();
    let owner = Owner {
        clock: setup.clock,
        program: setup.program,
        addresses: setup.addresses,
        machine: Machine::new(random()),
        seed: random(),
        carried: None,
        network: None,
        pulse: Pulse::now(),
        changes,
        waiting: VecDeque::new(),
        stops: Vec::new(),
        status,
        reports,
    };
    tokio::spawn(owner.run(inbox, changed));
    let link = Link {
        requests,
        status: watching,
    };
    (link, outbox)
}

fn random() -> Secret {
    let mut secret = [0; 32];
    getrandom::fill(&mut secret).expect("Windows always has random numbers");
    secret
}

impl Link {
    pub async fn start(&self) -> Result<(), Stopped> {
        self.order(Order::Start).await
    }

    pub async fn stop(&self) -> Result<(), Stopped> {
        self.order(Order::Stop).await
    }

    pub async fn invite(&self) -> Result<String, Stopped> {
        self.order(Order::Invite).await
    }

    pub async fn join(&self, invitation: &str) -> Result<bool, Stopped> {
        let invitation = invitation.to_owned();
        self.order(|reply| Order::Join(invitation, reply)).await
    }

    pub fn room(&self, room: Option<Arc<Room>>, vrchat_running: bool) {
        self.tell(Event::Room {
            room,
            vrchat_running,
        });
    }

    pub fn talk(&self, provider: Option<Arc<str>>) {
        self.tell(Event::Talk(provider));
    }

    pub fn listening(&self, listening: Listening) {
        self.tell(Event::Listening(listening));
    }

    pub fn recognized(&self, recognized: Recognized) {
        self.tell(Event::Recognized(Box::new(recognized)));
    }

    pub fn translated(&self, originals: Vec<u64>, text: Arc<str>) {
        self.tell(Event::Translated { originals, text });
    }

    pub fn status(&self) -> Status {
        self.status.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn close(&self) {
        let (closed, done) = oneshot::channel();
        if self.requests.send(Request::Close(closed)).is_ok() {
            let _ = done.await;
        }
    }

    async fn order<T>(
        &self,
        order: impl FnOnce(oneshot::Sender<T>) -> Order,
    ) -> Result<T, Stopped> {
        let (reply, answer) = oneshot::channel();
        self.requests
            .send(Request::Order(order(reply)))
            .map_err(|_| Stopped)?;
        answer.await.map_err(|_| Stopped)
    }

    fn tell(&self, event: Event) {
        let _ = self.requests.send(Request::Event(event));
    }
}

struct Running {
    child: Child<std::io::Error>,
    grants: Grants,
}

struct Owner {
    clock: Clock,
    program: Program,
    addresses: fn() -> Option<Addresses>,
    machine: Machine,
    seed: Secret,
    carried: Option<Running>,
    network: Option<JoinSet<()>>,
    pulse: Pulse,
    changes: UnboundedSender<()>,
    waiting: VecDeque<Order>,
    stops: Vec<oneshot::Sender<()>>,
    status: watch::Sender<Status>,
    reports: UnboundedSender<Report>,
}

async fn next_news(running: &mut Option<Running>) -> News<std::io::Error> {
    match running {
        Some(running) => running.child.next().await,
        None => std::future::pending().await,
    }
}

impl Owner {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut changed: UnboundedReceiver<()>,
    ) {
        let mut pulse = interval(PULSE);
        pulse.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut closing = Vec::new();
        loop {
            let wake = self.machine.next_wake();
            let clock = self.clock;
            let alarm = async {
                match wake {
                    Some(at) => sleep_until(clock.instant(at).into()).await,
                    None => std::future::pending().await,
                }
            };
            let on = self.machine.on();
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(Request::Order(order)) if closing.is_empty() => {
                        self.waiting.push_back(order);
                    }
                    Some(Request::Order(_)) => {}
                    Some(Request::Event(event)) => self.apply(event),
                    Some(Request::Close(closed)) => {
                        closing.push(closed);
                        self.waiting.clear();
                        self.apply(Event::Listening(Listening::default()));
                        self.apply(Event::Stop);
                    }
                    None => return,
                },
                news = next_news(&mut self.carried) => self.news(news),
                Some(()) = changed.recv() => self.apply(Event::Carrier(Carried::Rebind)),
                _ = pulse.tick(), if on => {
                    self.check_gap();
                    self.pulse = Pulse::now();
                }
                () = alarm => self.apply(Event::Tick),
            }
            while !self.machine.stopping()
                && let Some(order) = self.waiting.pop_front()
            {
                self.obey(order);
            }
            if !closing.is_empty() && !self.machine.stopping() {
                for closed in closing {
                    let _ = closed.send(());
                }
                return;
            }
        }
    }

    fn obey(&mut self, order: Order) {
        let wall_ms = self.clock.wall_ms(self.clock.now());
        match order {
            Order::Start(reply) => {
                self.apply(Event::Start);
                let _ = reply.send(());
            }
            Order::Stop(reply) => {
                self.stops.push(reply);
                self.apply(Event::Stop);
            }
            Order::Invite(reply) => {
                self.apply(Event::Invite { wall_ms });
                if let Some(group) = self.machine.invitation() {
                    let _ = reply.send(group.write());
                }
            }
            Order::Join(text, reply) => {
                let group = Group::read(&text).filter(|group| group.until_ms > wall_ms);
                let _ = reply.send(group.is_some_and(|group| self.join(wall_ms, group)));
            }
        }
    }

    fn join(&mut self, wall_ms: u64, group: Group) -> bool {
        self.apply(Event::Join { wall_ms, group });
        self.machine.invitation().is_some_and(|entered| {
            entered.session == group.session
                && entered.secret == group.secret
                && entered.until_ms >= group.until_ms
        })
    }

    fn check_gap(&mut self) {
        if self.machine.on() && self.pulse.missed() {
            self.pulse = Pulse::now();
            self.apply(Event::Carrier(Carried::Rebind));
        }
    }

    fn watch_network(&mut self) {
        if !self.machine.on() {
            self.network = None;
        } else if self.network.is_none() {
            let mut network = JoinSet::new();
            network.spawn(tell_changes(self.addresses, self.changes.clone()));
            self.network = Some(network);
            self.pulse = Pulse::now();
        }
    }

    fn apply(&mut self, event: Event) {
        if !matches!(event, Event::Carrier(_)) {
            self.check_gap();
        }
        let now = self.clock.now();
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(now, event) {
                match effect {
                    Effect::Carry(order) => events.extend(self.carry(order).map(Event::Carrier)),
                    Effect::Report(report) => {
                        let _ = self.reports.send(report);
                    }
                }
            }
        }
        self.watch_network();
        self.status.send_if_modified(|shown| {
            let changed = shown != self.machine.status();
            if changed {
                shown.clone_from(self.machine.status());
            }
            changed
        });
        if !self.machine.stopping() {
            for stopped in self.stops.drain(..) {
                let _ = stopped.send(());
            }
        }
    }

    fn carry(&mut self, order: Do) -> Option<Carried> {
        if let Do::Start { new_key } = order {
            if new_key {
                self.seed = random();
            }
            return self.start().err().map(|error| {
                log::warn!("Direct Link could not start its helper: {error}");
                Carried::NotStarted
            });
        }
        let running = self.carried.as_mut()?;
        match order {
            Do::Start { .. } => {}
            Do::Tell(command) => {
                running.child.tell(command.write());
                if command == Command::Stop {
                    running.child.close();
                }
            }
            Do::Grant(grant) => {
                if running.grants.give(grant).is_err() {
                    return Some(Carried::GrantFailed(grant));
                }
            }
            Do::Revoke(grant) => {
                if running.grants.revoke(grant).is_err() {
                    return Some(Carried::Said(None));
                }
            }
            Do::Kill => running.child.kill(),
        }
        None
    }

    fn start(&mut self) -> std::io::Result<()> {
        let grants = Grants::new()?;
        let first_line = Init {
            seed: self.seed,
            grants: grants.path().to_string_lossy().into_owned(),
        }
        .write();
        let program = self.program.clone();
        let child = Child::start(MANNER, move || {
            Ok(Launch {
                command: program.command()?,
                first_line: Some(first_line),
            })
        });
        self.carried = Some(Running { child, grants });
        Ok(())
    }

    fn news(&mut self, news: News<std::io::Error>) {
        match news {
            News::Said(line) => {
                self.check_gap();
                let line = Some(line.as_bytes()).filter(|line| line.len() <= LONGEST_LINE);
                let said = line.and_then(Said::read);
                self.apply(Event::Carrier(Carried::Said(said)));
            }
            News::Ended(end) => {
                let Some(running) = self.carried.take() else {
                    return;
                };
                let cleaned = running.grants.close();
                let ended = match (end, cleaned) {
                    (End::NotFound(error) | End::NotStarted(_, error), _) | (_, Err(error)) => {
                        log::warn!("Direct Link could not go on: {error}");
                        Carried::NotStarted
                    }
                    (End::Exited(_) | End::Unconfirmed, Ok(())) => Carried::Ended,
                };
                self.apply(Event::Carrier(ended));
            }
        }
    }
}
