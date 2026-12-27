use std::collections::{HashSet, VecDeque};
use std::io;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use puripuly_base::{Clock, Failure, FailureCategory, Time, TurnId};
use puripuly_host::{Disposition, Severity};
use tokio::net::{UdpSocket, lookup_host};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio::time::sleep_until;

use crate::chatbox::{Chatbox, ChatboxSettings, Effect, Event, OwnTurn, TypingReason};
use crate::controls::{ControlEvent, Controls, Ticket};
use crate::discovery::{Discovery, Found, Request, ServiceTypes, VRCHAT_SERVICES, unreachable};
use crate::parameters::{AvatarState, Wish};
use crate::presence;
use crate::status::{
    Availability, ConnectionMode, DestinationSource, ListenerObservation, Observation, Rediscovery,
    RediscoveryOutcome, RediscoveryReason, Remote, Status, Unpublished,
};
use crate::wire::{
    Incoming, MAX_PACKET_BYTES, Sender, chatbox_packet, incoming, parameter_packet, typing_packet,
};

const REDISCOVERY_TIMEOUT_MS: u64 = 5_000;
const RECEIVE_PAUSE: Duration = Duration::from_millis(100);
const FAILURES_KEPT: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectionSettings {
    pub mode: ConnectionMode,
    pub host: String,
    pub send_port: u16,
    pub receive_port: u16,
    pub mute_sync: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Incident {
    pub failure: Failure,
    pub severity: Severity,
    pub disposition: Disposition,
    pub stage: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Fault {
    Receiver,
    Page,
    Announcement,
    Typing,
    Publication,
    Avatar,
    DiscoveryStart,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VrchatEvent {
    Status(Box<Status>),
    Wish { ticket: Ticket, wish: Wish },
    Muted(Option<bool>),
    Sent(TurnId),
    OscDisabled(bool),
    Failed(Incident),
}

enum Command {
    Chatbox(Event),
    Connect(ConnectionSettings),
    Publish(AvatarState),
    Decided { ticket: Ticket, applied: bool },
    Rediscover(oneshot::Sender<Rediscovery>),
    Close(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct VrchatHandle {
    commands: mpsc::UnboundedSender<Command>,
    status: watch::Receiver<Status>,
}

impl Incident {
    fn degraded(failure: Failure) -> Self {
        Self {
            failure,
            severity: Severity::Warning,
            disposition: Disposition::Degraded,
            stage: None,
        }
    }
}

impl VrchatHandle {
    pub fn start(
        connection: ConnectionSettings,
        chatbox: ChatboxSettings,
    ) -> (Self, mpsc::UnboundedReceiver<VrchatEvent>) {
        Self::launch(VRCHAT_SERVICES, connection, chatbox)
    }

    fn launch(
        types: ServiceTypes,
        connection: ConnectionSettings,
        chatbox: ChatboxSettings,
    ) -> (Self, mpsc::UnboundedReceiver<VrchatEvent>) {
        let (commands, receiver) = mpsc::unbounded_channel();
        let (events, event_receiver) = mpsc::unbounded_channel();
        let (status_sender, status) = watch::channel(Status::default());
        let (watched, target) = watch::channel(None);
        tokio::spawn(presence::watch(target, events.clone()));
        let owner = Owner::new(types, connection, chatbox, events, status_sender, watched);
        tokio::spawn(owner.run(receiver));
        (Self { commands, status }, event_receiver)
    }

    fn send(&self, command: Command) {
        let _ = self.commands.send(command);
    }

    pub fn turn(&self, turn: OwnTurn) {
        self.send(Command::Chatbox(Event::Turn(turn)));
    }

    pub fn withdrawn(&self, turn: TurnId) {
        self.send(Command::Chatbox(Event::Withdrawn(turn)));
    }

    pub fn typing(&self, reason: TypingReason, on: bool) {
        self.send(Command::Chatbox(Event::Typing(reason, on)));
    }

    pub fn stop_typing(&self) {
        self.send(Command::Chatbox(Event::TypingCleared));
    }

    pub fn announce(&self, text: impl Into<Arc<str>>) {
        self.send(Command::Chatbox(Event::Announced(text.into())));
    }

    pub fn disclose(&self, text: impl Into<Arc<str>>) {
        self.send(Command::Chatbox(Event::Disclosed(text.into())));
    }

    pub fn configure_chatbox(&self, settings: ChatboxSettings) {
        self.send(Command::Chatbox(Event::Settings(Arc::new(settings))));
    }

    pub fn connect(&self, settings: ConnectionSettings) {
        self.send(Command::Connect(settings));
    }

    pub fn publish(&self, avatar: AvatarState) {
        self.send(Command::Publish(avatar));
    }

    pub fn decided(&self, ticket: Ticket, applied: bool) {
        self.send(Command::Decided { ticket, applied });
    }

    pub fn status(&self) -> Status {
        self.status.borrow().clone()
    }

    pub async fn rediscover(&self) -> Rediscovery {
        let (reply, answer) = oneshot::channel();
        self.send(Command::Rediscover(reply));
        answer
            .await
            .unwrap_or_else(|_| Rediscovery::stopped(self.status()))
    }

    pub async fn close(&self) {
        let (done, closed) = oneshot::channel();
        self.send(Command::Close(done));
        let _ = closed.await;
    }
}

struct Receiver {
    socket: UdpSocket,
    port: u16,
}

struct Destination {
    host: String,
    port: u16,
    address: Option<IpAddr>,
}

struct Retry {
    reply: oneshot::Sender<Rediscovery>,
    deadline: Time,
}

struct Owner {
    types: ServiceTypes,
    clock: Clock,
    events: mpsc::UnboundedSender<VrchatEvent>,
    published_status: watch::Sender<Status>,
    watched: watch::Sender<Option<(IpAddr, u16)>>,
    connection: ConnectionSettings,
    chatbox: Chatbox,
    chatbox_settings: Arc<ChatboxSettings>,
    controls: Controls,
    sender: Option<Sender>,
    destination: Destination,
    resolving: Option<JoinHandle<Option<IpAddr>>>,
    receiver: Option<Receiver>,
    muted: Option<bool>,
    discovery: Option<Discovery>,
    retiring: Option<JoinHandle<()>>,
    starting: bool,
    closed: bool,
    retry: Option<Retry>,
    status: Status,
    faults: HashSet<Fault>,
}

fn failure(operation: &str, code: &str, error: &io::Error) -> Failure {
    Failure::new(
        "osc_control",
        operation,
        code,
        FailureCategory::Connectivity,
    )
    .with("reason", error.kind().to_string())
}

fn publication(code: &str, completed: usize, requested: usize) -> Failure {
    Failure::new(
        "osc_control",
        "publish_state",
        code,
        FailureCategory::Connectivity,
    )
    .with("local_send_completed", completed)
    .with("local_send_requested", requested)
    .with("remote_delivery", "unacknowledged")
}

async fn receive(receiver: Option<&Receiver>, buffer: &mut [u8]) -> Vec<Incoming> {
    let Some(receiver) = receiver else {
        return std::future::pending().await;
    };
    loop {
        match receiver.socket.recv(buffer).await {
            Ok(length) => {
                let messages = incoming(&buffer[..length]);
                if !messages.is_empty() {
                    return messages;
                }
            }
            Err(_) => tokio::time::sleep(RECEIVE_PAUSE).await,
        }
    }
}

async fn next_found(discovery: Option<&mut Discovery>) -> Option<Found> {
    match discovery {
        Some(discovery) => discovery.found.recv().await,
        None => std::future::pending().await,
    }
}

async fn resolved(resolving: Option<&mut JoinHandle<Option<IpAddr>>>) -> Option<IpAddr> {
    match resolving {
        Some(resolving) => resolving.await.ok().flatten(),
        None => std::future::pending().await,
    }
}

async fn resolve(host: String) -> Option<IpAddr> {
    lookup_host((host, 0))
        .await
        .ok()?
        .map(|found| found.ip())
        .find(IpAddr::is_ipv4)
}

fn literal(host: &str) -> Option<IpAddr> {
    if host.eq_ignore_ascii_case("localhost") {
        return Some(Ipv4Addr::LOCALHOST.into());
    }
    host.parse().ok()
}

impl Owner {
    fn new(
        types: ServiceTypes,
        connection: ConnectionSettings,
        chatbox: ChatboxSettings,
        events: mpsc::UnboundedSender<VrchatEvent>,
        published_status: watch::Sender<Status>,
        watched: watch::Sender<Option<(IpAddr, u16)>>,
    ) -> Self {
        let chatbox_settings = Arc::new(chatbox);
        Self {
            types,
            clock: Clock::default(),
            events,
            published_status,
            watched,
            destination: Destination {
                host: String::new(),
                port: connection.send_port,
                address: None,
            },
            connection,
            chatbox: Chatbox::new(Arc::clone(&chatbox_settings)),
            chatbox_settings,
            controls: Controls::default(),
            sender: None,
            resolving: None,
            receiver: None,
            muted: None,
            discovery: None,
            retiring: None,
            starting: false,
            closed: false,
            retry: None,
            status: Status::default(),
            faults: HashSet::new(),
        }
    }

    async fn run(mut self, mut commands: mpsc::UnboundedReceiver<Command>) {
        match Sender::new() {
            Ok(sender) => self.sender = Some(sender),
            Err(error) => self.failed(Incident {
                failure: failure("sender_start", "osc_sender_unavailable", &error),
                severity: Severity::Error,
                disposition: Disposition::Failed,
                stage: None,
            }),
        }
        self.aim(self.connection.host.clone(), self.connection.send_port);
        self.open().await;
        self.report();
        let mut buffer = vec![0; MAX_PACKET_BYTES];
        let done = loop {
            let deadline = self.retry.as_ref().map(|retry| retry.deadline);
            let wake = self.chatbox.next_wake().into_iter().chain(deadline).min();
            let sleep = async {
                match wake {
                    Some(wake) => sleep_until(self.clock.instant(wake).into()).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                command = commands.recv() => match command {
                    None => break None,
                    Some(Command::Close(done)) => break Some(done),
                    Some(command) => self.obey(command).await,
                },
                found = next_found(self.discovery.as_mut()) => self.found(found).await,
                messages = receive(self.receiver.as_ref(), &mut buffer) => {
                    for message in messages {
                        self.receive(message);
                    }
                }
                address = resolved(self.resolving.as_mut()) => {
                    self.resolving = None;
                    self.set_address(address);
                    self.publish();
                }
                () = sleep => self.wake(),
            }
            self.report();
        };
        self.close().await;
        if let Some(done) = done {
            let _ = done.send(());
        }
    }

    async fn obey(&mut self, command: Command) {
        match command {
            Command::Chatbox(event) => {
                if let Event::Settings(settings) = &event {
                    self.chatbox_settings = Arc::clone(settings);
                }
                self.chat(event);
            }
            Command::Connect(settings) => self.connect(settings).await,
            Command::Publish(avatar) => {
                self.control(ControlEvent::State(avatar));
            }
            Command::Decided { ticket, applied } => {
                self.control(ControlEvent::Decided { ticket, applied });
            }
            Command::Rediscover(reply) => self.rediscover(reply),
            Command::Close(_) => {}
        }
    }

    fn wake(&mut self) {
        let now = self.clock.now();
        self.chat(Event::Tick);
        if self
            .retry
            .as_ref()
            .is_some_and(|retry| now >= retry.deadline)
        {
            let failure = unreachable().with("timed_out", true);
            self.status.query_failed = true;
            self.status.query_failure = Some(failure.clone());
            self.failed(Incident::degraded(failure));
            self.finish_retry(Some(RediscoveryReason::DiscoveryTimeout));
        }
    }

    fn unobserved(&mut self, failure: &Failure) {
        self.status.failures.push_back(failure.clone());
        while self.status.failures.len() > FAILURES_KEPT {
            self.status.failures.pop_front();
        }
    }

    fn failed(&self, incident: Incident) {
        let _ = self.events.send(VrchatEvent::Failed(incident));
    }

    fn failed_anew(&mut self, fault: Fault, incident: Incident) {
        if self.faults.insert(fault) {
            self.failed(incident);
        }
    }

    fn send(&self, packet: io::Result<Vec<u8>>) -> io::Result<()> {
        self.sender
            .as_ref()
            .ok_or(io::ErrorKind::NotConnected)?
            .send(packet)
    }

    fn delivered(&mut self, fault: Fault, operation: &str, packet: io::Result<Vec<u8>>) -> bool {
        let Err(error) = self.send(packet) else {
            self.faults.remove(&fault);
            return true;
        };
        let (severity, stage) = match fault {
            Fault::Announcement => (Severity::Error, "destination_delivery"),
            Fault::Typing => (Severity::Warning, "typing_state"),
            _ => (Severity::Warning, "chatbox_page"),
        };
        let failure = failure(operation, "osc_local_send_failed", &error)
            .with("destination", "self_chatbox")
            .with("remote_delivery", "unacknowledged");
        let incident = Incident {
            failure,
            severity,
            disposition: Disposition::Degraded,
            stage: Some(stage),
        };
        self.failed_anew(fault, incident);
        false
    }

    fn chat(&mut self, event: Event) {
        let page = match event {
            Event::Announced(_) => Fault::Announcement,
            _ => Fault::Page,
        };
        let typing = match event {
            Event::TypingCleared => "typing_clear",
            _ => "typing_reason",
        };
        let mut effects = VecDeque::from(self.chatbox.on_event(self.clock.now(), event));
        while let Some(effect) = effects.pop_front() {
            let outcome = match effect {
                Effect::Send(text) => {
                    let packet = chatbox_packet(&self.chatbox_settings, &text);
                    Event::Sent(self.delivered(page, "publish", packet))
                }
                Effect::Typing(on) => {
                    Event::TypingSent(self.delivered(Fault::Typing, typing, typing_packet(on)))
                }
                Effect::Shown(turn) => {
                    let _ = self.events.send(VrchatEvent::Sent(turn));
                    continue;
                }
            };
            for next in self
                .chatbox
                .on_event(self.clock.now(), outcome)
                .into_iter()
                .rev()
            {
                effects.push_front(next);
            }
        }
    }

    fn publish(&mut self) {
        if self.starting || self.resolving.is_some() || self.connection.mode == ConnectionMode::Off
        {
            return;
        }
        let values = self.controls.unpublished();
        for (completed, (parameter, value)) in values.iter().enumerate() {
            match self.send(parameter_packet(*parameter, *value)) {
                Ok(()) => self.controls.published(*parameter, *value),
                Err(error) => {
                    let failure = publication("osc_state_send_failed", completed, values.len())
                        .with("reason", error.kind().to_string());
                    let incident = Incident::degraded(failure.clone());
                    self.failed_anew(Fault::Publication, incident);
                    self.status.unpublished = Some(Unpublished {
                        failure,
                        completed,
                        requested: values.len(),
                    });
                    return;
                }
            }
        }
        if !values.is_empty() {
            self.faults.remove(&Fault::Publication);
            if self.status.unpublished.take().is_some() {
                self.failed(Incident {
                    failure: publication("osc_state_send_recovered", values.len(), values.len()),
                    severity: Severity::Info,
                    disposition: Disposition::Recovered,
                    stage: None,
                });
            }
        }
    }

    fn control(&mut self, event: ControlEvent) {
        for (ticket, wish) in self.controls.on_event(self.clock.now(), event) {
            let _ = self.events.send(VrchatEvent::Wish { ticket, wish });
        }
        self.publish();
    }

    fn announce(&mut self) {
        self.control(ControlEvent::Announced);
    }

    fn greet(&mut self) {
        self.control(ControlEvent::AvatarChanged);
        self.announce();
    }

    fn aim(&mut self, host: String, port: u16) {
        if self.destination.host == host && self.destination.port == port {
            return;
        }
        self.status.listener = ListenerObservation::default();
        self.resolving.take().inspect(JoinHandle::abort);
        self.destination = Destination {
            host,
            port,
            address: None,
        };
        let address = literal(&self.destination.host);
        if address.is_none() {
            self.resolving = Some(tokio::spawn(resolve(self.destination.host.clone())));
        }
        self.set_address(address);
    }

    fn set_address(&mut self, address: Option<IpAddr>) {
        self.destination.address = address;
        if let Some(sender) = &mut self.sender {
            sender.aim(address, self.destination.port);
        }
    }

    async fn connect(&mut self, settings: ConnectionSettings) {
        let moved = settings.mode != self.connection.mode
            || settings.host != self.connection.host
            || settings.send_port != self.connection.send_port
            || settings.receive_port != self.connection.receive_port;
        self.connection = settings;
        if moved {
            self.faults.clear();
            self.retire_discovery();
            self.finish_retry(Some(RediscoveryReason::ConnectionChanged));
            self.starting = false;
            self.receiver = None;
            self.status.query_running = false;
            self.status.advertised_port = None;
            self.status.remote = None;
            self.status.query_failed = false;
            self.status.listener = ListenerObservation::default();
            self.open().await;
            return;
        }
        self.bind().await;
        if self.connection.mode == ConnectionMode::Automatic && self.discovery.is_none() {
            self.discover();
        }
        self.publish();
    }

    async fn open(&mut self) {
        self.bind().await;
        match self.connection.mode {
            ConnectionMode::Off => self.control(ControlEvent::SwitchedOff),
            ConnectionMode::Manual => {
                self.aim(self.connection.host.clone(), self.connection.send_port);
                self.greet();
            }
            ConnectionMode::Automatic => {
                self.control(ControlEvent::AvatarChanged);
                self.discover();
            }
        }
    }

    async fn bind(&mut self) {
        if self.connection.mode == ConnectionMode::Off && !self.connection.mute_sync {
            self.receiver = None;
            self.faults.remove(&Fault::Receiver);
        } else if self.receiver.is_none() {
            let port = match self.connection.mode {
                ConnectionMode::Automatic => 0,
                ConnectionMode::Manual | ConnectionMode::Off => self.connection.receive_port,
            };
            let bound = async {
                let socket = UdpSocket::bind((self.connection.host.as_str(), port)).await?;
                let port = socket.local_addr()?.port();
                io::Result::Ok(Receiver { socket, port })
            };
            match bound.await {
                Ok(receiver) => {
                    self.receiver = Some(receiver);
                    self.faults.remove(&Fault::Receiver);
                }
                Err(error) if self.faults.insert(Fault::Receiver) => log::error!(
                    "VRChat mic sync receiver unavailable on {}:{port}: {error}",
                    self.connection.host
                ),
                Err(_) => {}
            }
        } else {
            return;
        }
        if self.muted.take().is_some() {
            let _ = self.events.send(VrchatEvent::Muted(None));
        }
    }

    fn discover(&mut self) {
        self.starting = true;
        self.status.query_failed = false;
        self.discovery = Some(Discovery::start(
            self.types,
            self.receiver.as_ref().map(|receiver| receiver.port),
            self.clock,
            self.retiring.take(),
        ));
    }

    fn retire_discovery(&mut self) {
        if let Some(discovery) = self.discovery.take() {
            self.retiring = Some(discovery.stop());
        }
    }

    async fn found(&mut self, found: Option<Found>) {
        match found {
            Some(Found::Target {
                service,
                observation,
                failure,
                changed,
                announce,
            }) => {
                if let Some(failure) = &failure {
                    self.unobserved(failure);
                }
                self.status.discovery = observation;
                self.status.discovery_failure = failure;
                let host = service
                    .as_ref()
                    .map_or(Ipv4Addr::LOCALHOST.into(), |found| found.host);
                self.status.remote = service.map(|service| Remote {
                    host: service.host.to_string(),
                    send_port: service.send_port,
                });
                if changed {
                    let port = self
                        .status
                        .remote
                        .as_ref()
                        .and_then(|remote| remote.send_port);
                    self.aim(host.to_string(), port.unwrap_or(self.types.port));
                }
                if announce {
                    self.greet();
                }
            }
            Some(Found::Avatar {
                observation,
                failure,
            }) => {
                if let Some(failure) = &failure {
                    self.unobserved(failure);
                    self.failed_anew(Fault::Avatar, Incident::degraded(failure.clone()));
                } else {
                    self.faults.remove(&Fault::Avatar);
                }
                self.status.avatar = observation;
                self.status.avatar_failure = failure;
            }
            Some(Found::Ready) => {
                self.faults.remove(&Fault::DiscoveryStart);
                self.starting = false;
                self.status.query_running = true;
                self.status.advertised_port = self.receiver.as_ref().map(|receiver| receiver.port);
                self.announce();
            }
            Some(Found::Answered(Request::Avatar)) => self.announce(),
            Some(Found::Answered(Request::Retry)) => {
                self.status.query_failed = false;
                self.status.query_failure = None;
                let reason = if self.status.discovery == Observation::Unavailable {
                    self.status.query_failure = self.status.discovery_failure.clone();
                    Some(RediscoveryReason::OscqueryUnavailable)
                } else if self.sender.is_none() {
                    Some(RediscoveryReason::LocalSenderUnavailable)
                } else if self
                    .status
                    .remote
                    .as_ref()
                    .is_none_or(|remote| remote.send_port.is_none())
                {
                    Some(RediscoveryReason::TargetNotFound)
                } else {
                    None
                };
                self.observe_listener().await;
                self.finish_retry(reason);
            }
            Some(Found::Trouble { failure, recovered }) => {
                let incident = Incident::degraded(failure);
                self.failed(if recovered {
                    Incident {
                        severity: Severity::Info,
                        disposition: Disposition::Recovered,
                        ..incident
                    }
                } else {
                    incident
                });
            }
            Some(Found::Stopped(failure)) => {
                self.lose_discovery();
                self.status.query_failed = true;
                self.status.query_failure = Some(failure.clone());
                self.failed_anew(Fault::DiscoveryStart, Incident::degraded(failure));
                self.aim(self.connection.host.clone(), self.types.port);
                self.announce();
                self.finish_retry(Some(RediscoveryReason::OscqueryUnavailable));
            }
            None => {
                self.lose_discovery();
                self.announce();
            }
        }
    }

    fn lose_discovery(&mut self) {
        self.retire_discovery();
        self.starting = false;
        self.status.query_running = false;
        self.status.advertised_port = None;
        self.status.remote = None;
    }

    fn rediscover(&mut self, reply: oneshot::Sender<Rediscovery>) {
        let rejection = if self.starting || self.retry.is_some() {
            Some(RediscoveryReason::DiscoveryInProgress)
        } else if self.connection.mode != ConnectionMode::Automatic {
            Some(RediscoveryReason::AutomaticModeRequired)
        } else {
            None
        };
        if let Some(reason) = rejection {
            let _ = reply.send(Rediscovery {
                outcome: RediscoveryOutcome::Rejected,
                reason: Some(reason),
                started: false,
                failure: None,
                status: self.snapshot(),
            });
            return;
        }
        if self.discovery.is_none() {
            self.discover();
        }
        if let Some(discovery) = &self.discovery {
            discovery.ask(Request::Retry);
        }
        let deadline = self.clock.now().after(REDISCOVERY_TIMEOUT_MS);
        self.retry = Some(Retry { reply, deadline });
    }

    fn finish_retry(&mut self, reason: Option<RediscoveryReason>) {
        let Some(Retry { reply, .. }) = self.retry.take() else {
            return;
        };
        let outcome = match reason {
            None => RediscoveryOutcome::Applied,
            Some(RediscoveryReason::ConnectionChanged | RediscoveryReason::LifecycleStopped) => {
                RediscoveryOutcome::Rejected
            }
            Some(_) => RediscoveryOutcome::Degraded,
        };
        let status = self.snapshot();
        let _ = reply.send(Rediscovery {
            outcome,
            reason,
            started: true,
            failure: status.query_failure.clone(),
            status,
        });
    }

    async fn observe_listener(&mut self) {
        let Some(address) = self.destination.address else {
            return;
        };
        let presence = presence::observe(address, self.destination.port).await;
        self.status.listener = ListenerObservation {
            status: presence.listener,
            vrchat_running: presence.vrchat_running,
            observed_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|now| now.as_secs_f64()),
        };
    }

    fn receive(&mut self, message: Incoming) {
        let active = self.connection.mode != ConnectionMode::Off;
        match message {
            Incoming::Muted(muted) => {
                if self.muted.replace(muted) != Some(muted) {
                    let _ = self.events.send(VrchatEvent::Muted(Some(muted)));
                }
            }
            Incoming::Control(control) if active => {
                self.control(ControlEvent::Received(control));
            }
            Incoming::Unreadable(parameter) if active => {
                log::warn!("[OSC Control] unreadable value for {}", parameter.name());
                self.control(ControlEvent::Unreadable);
            }
            Incoming::AvatarChanged if active => {
                self.control(ControlEvent::AvatarChanged);
                if self.starting {
                    return;
                }
                let asked = self
                    .discovery
                    .as_ref()
                    .is_some_and(|discovery| discovery.ask(Request::Avatar));
                if !asked {
                    self.announce();
                }
            }
            Incoming::Control(_) | Incoming::Unreadable(_) | Incoming::AvatarChanged => {}
        }
    }

    fn snapshot(&self) -> Status {
        let mode = self.connection.mode;
        let availability = if self.closed {
            Availability::Closed
        } else if mode == ConnectionMode::Off {
            Availability::Off
        } else if self.receiver.is_none() {
            Availability::ReceiverUnavailable
        } else if self.sender.is_none() {
            Availability::SenderUnavailable
        } else if self.starting {
            Availability::Starting
        } else {
            Availability::Available
        };
        let discovered = self
            .status
            .remote
            .as_ref()
            .is_some_and(|remote| remote.send_port.is_some());
        Status {
            mode,
            host: self.connection.host.clone(),
            configured_send_port: self.connection.send_port,
            configured_receive_port: self.connection.receive_port,
            availability,
            send_port: (mode != ConnectionMode::Off && self.sender.is_some())
                .then_some(self.destination.port),
            receive_port: self.receiver.as_ref().map(|receiver| receiver.port),
            destination_source: match mode {
                _ if self.closed => DestinationSource::Off,
                ConnectionMode::Off => DestinationSource::Off,
                ConnectionMode::Manual => DestinationSource::Manual,
                ConnectionMode::Automatic if discovered => DestinationSource::Discovered,
                ConnectionMode::Automatic => DestinationSource::Fallback,
            },
            ..self.status.clone()
        }
    }

    fn report(&mut self) {
        let status = self.snapshot();
        let watched = (status.send_port.is_some() && !self.starting && !self.closed)
            .then_some(self.destination.address)
            .flatten()
            .map(|address| (address, self.destination.port));
        self.watched.send_if_modified(|current| {
            let changed = *current != watched;
            *current = watched;
            changed
        });
        if *self.published_status.borrow() != status {
            self.published_status.send_replace(status.clone());
            let _ = self.events.send(VrchatEvent::Status(Box::new(status)));
        }
    }

    async fn close(&mut self) {
        self.chat(Event::Closed);
        self.closed = true;
        self.receiver = None;
        self.finish_retry(Some(RediscoveryReason::LifecycleStopped));
        let previous = self.retiring.take();
        self.lose_discovery();
        self.status.listener = ListenerObservation::default();
        self.report();
        for task in previous.into_iter().chain(self.retiring.take()) {
            let _ = task.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use mdns_sd::{ServiceDaemon, ServiceInfo};
    use serde_json::{Map, Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::time::timeout;

    use super::*;
    use crate::discovery::tests::{Scout, TEST_SERVICES};
    use crate::parameters::{LanguageId, Parameter, RecognizerId, TranslatorId};

    const CONFIGURED_SEND_PORT: u16 = 9_100;
    const GAME_SEND_PORT: u16 = 9_123;

    fn comparable(value: &Value, ports: &[(Value, Value)]) -> Value {
        match value {
            Value::Object(object) if object.contains_key("component") => {
                let mut fields = object["fields"].as_object().unwrap().clone();
                fields.retain(|name, _| {
                    ["observation_succeeded", "remote_delivery"].contains(&name.as_str())
                });
                let mut kept = json!({ "keys": sorted(object), "fields": fields });
                for name in ["component", "operation", "code", "category", "status_code"] {
                    kept[name] = object[name].clone();
                }
                kept
            }
            Value::Object(object)
                if object
                    .get("observed_at")
                    .is_some_and(|observed| !observed.is_null()) =>
            {
                json!({ "keys": sorted(object) })
            }
            Value::Object(object) => object
                .iter()
                .map(|(name, item)| {
                    let item = if name == "diagnostic_id" {
                        json!("id")
                    } else {
                        comparable(item, ports)
                    };
                    (name.clone(), item)
                })
                .collect(),
            Value::Array(items) => items.iter().map(|item| comparable(item, ports)).collect(),
            _ => ports
                .iter()
                .find(|(port, _)| port == value)
                .map_or_else(|| value.clone(), |(_, name)| name.clone()),
        }
    }

    fn sorted(object: &Map<String, Value>) -> Vec<&String> {
        let mut names: Vec<_> = object.keys().collect();
        names.sort();
        names
    }

    fn ports(owner: &Owner, output: &Value) -> Vec<(Value, Value)> {
        let mut ports = vec![
            (json!(owner.types.port), json!(VRCHAT_SERVICES.port)),
            (
                output["configured_receive_port"].clone(),
                json!("configured"),
            ),
        ];
        if !output["effective_receive_port"].is_null() {
            ports.push((output["effective_receive_port"].clone(), json!("bound")));
        }
        ports
    }

    struct Game {
        port: u16,
        answers: Arc<Mutex<(u16, Value, u16)>>,
    }

    impl Game {
        fn start() -> Self {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            let info = json!({"OSC_IP": "127.0.0.1", "OSC_PORT": GAME_SEND_PORT});
            let answers = Arc::new(Mutex::new((200, info, 200)));
            let spoken = Arc::clone(&answers);
            tokio::spawn(async move {
                loop {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        stream.read_buf(&mut request).await.unwrap();
                    }
                    let (status, info, avatar) = spoken.lock().unwrap().clone();
                    let (status, body) = if request.starts_with(b"GET /avatar ") {
                        (avatar, json!({}))
                    } else {
                        (status, info)
                    };
                    let body = body.to_string();
                    let length = body.len();
                    let answer = format!(
                        "HTTP/1.1 {status} Answer\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}"
                    );
                    stream.write_all(answer.as_bytes()).await.unwrap();
                }
            });
            Self { port, answers }
        }

        fn speak(&self, status: u16, info: Value, avatar: u16) {
            *self.answers.lock().unwrap() = (status, info, avatar);
        }
    }

    fn reports(events: &mut mpsc::UnboundedReceiver<VrchatEvent>) -> Vec<Value> {
        std::iter::from_fn(|| events.try_recv().ok())
            .filter_map(|event| match event {
                VrchatEvent::Failed(incident) => Some(json!({
                    "operation": incident.failure.operation,
                    "code": incident.failure.code,
                    "severity": incident.severity,
                    "disposition": incident.disposition,
                    "stage": incident.stage,
                })),
                _ => None,
            })
            .collect()
    }

    struct Pictures {
        owner: Owner,
        events: mpsc::UnboundedReceiver<VrchatEvent>,
        scout: Scout,
        taken: Vec<Value>,
        _fallback: std::net::UdpSocket,
    }

    impl Pictures {
        fn note(&mut self, name: &str) {
            let output = self.owner.snapshot().output();
            self.taken.push(json!({
                "name": name,
                "output": comparable(&output, &ports(&self.owner, &output)),
                "reports": reports(&mut self.events),
            }));
        }

        fn note_answer(&mut self, name: &str, answer: &Rediscovery) {
            let result = answer.output();
            let ports = ports(&self.owner, &result["output"]);
            self.taken.push(json!({
                "name": name,
                "result": comparable(&result, &ports),
                "reports": reports(&mut self.events),
            }));
        }

        async fn look(&mut self) {
            for found in self.scout.look(None).await {
                self.owner.found(Some(found)).await;
            }
        }

        fn ask(&mut self) -> oneshot::Receiver<Rediscovery> {
            let (reply, answer) = oneshot::channel();
            let deadline = self.owner.clock.now();
            self.owner.retry = Some(Retry { reply, deadline });
            answer
        }

        async fn rediscover(&mut self, name: &str) {
            let mut answer = self.ask();
            for found in self.scout.look(Some(Request::Retry)).await {
                self.owner.found(Some(found)).await;
            }
            let answer = answer.try_recv().unwrap();
            self.note_answer(name, &answer);
        }

        fn refuse(&mut self, name: &str) {
            let (reply, mut answer) = oneshot::channel();
            self.owner.rediscover(reply);
            let answer = answer.try_recv().unwrap();
            self.note_answer(name, &answer);
        }
    }

    fn free_port() -> u16 {
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.local_addr().unwrap().port()
    }

    fn settings(mode: ConnectionMode, receive_port: u16) -> ConnectionSettings {
        ConnectionSettings {
            mode,
            host: "127.0.0.1".to_owned(),
            send_port: CONFIGURED_SEND_PORT,
            receive_port,
            mute_sync: false,
        }
    }

    async fn pictures() -> Pictures {
        let fallback = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let types = ServiceTypes {
            port: fallback.local_addr().unwrap().port(),
            ..TEST_SERVICES
        };
        let (sender, events) = mpsc::unbounded_channel();
        let mut owner = Owner::new(
            types,
            settings(ConnectionMode::Automatic, free_port()),
            ChatboxSettings::default(),
            sender,
            watch::channel(Status::default()).0,
            watch::channel(None).0,
        );
        owner.sender = Some(Sender::new().unwrap());
        owner.aim("127.0.0.1".to_owned(), CONFIGURED_SEND_PORT);
        owner.bind().await;
        owner.starting = true;
        Pictures {
            owner,
            events,
            scout: Scout::new(),
            taken: Vec::new(),
            _fallback: fallback,
        }
    }

    #[tokio::test]
    async fn status_reads_like_python_in_every_exported_state() {
        let game = Game::start();
        let info = json!({"OSC_IP": "127.0.0.1", "OSC_PORT": GAME_SEND_PORT});
        let mut now = pictures().await;
        now.note("starting");
        now.refuse("asked while starting");
        for found in now.scout.begin().await {
            now.owner.found(Some(found)).await;
        }
        now.owner.found(Some(Found::Ready)).await;
        now.note("no game");
        now.scout.announce("Pretend-Game-1", game.port);
        now.look().await;
        now.note("game found");
        now.rediscover("asked with a game").await;
        game.speak(200, info.clone(), 503);
        now.rediscover("asked with a silent avatar").await;
        game.speak(200, json!({"OSC_IP": "127.0.0.1"}), 200);
        now.rediscover("asked without a port").await;
        game.speak(500, json!({}), 200);
        now.rediscover("asked with a broken game").await;
        let mut answer = now.ask();
        now.owner.wake();
        now.note_answer("asked without an answer", &answer.try_recv().unwrap());
        game.speak(200, info, 200);
        now.look().await;
        now.note("game is back");

        let off = settings(ConnectionMode::Off, free_port());
        now.owner.connect(off.clone()).await;
        now.note("off");
        now.owner
            .connect(ConnectionSettings {
                mute_sync: true,
                ..off
            })
            .await;
        now.note("off with mute sync");
        now.owner
            .connect(settings(ConnectionMode::Manual, free_port()))
            .await;
        now.note("fixed ports");
        now.refuse("asked with fixed ports");
        let occupant = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let occupied = occupant.local_addr().unwrap().port();
        now.owner
            .connect(settings(ConnectionMode::Manual, occupied))
            .await;
        now.note("port in use");
        now.owner.set_address(None);
        now.owner
            .controls
            .on_event(Time::ZERO, ControlEvent::State(avatar()));
        now.owner.announce();
        now.note("nothing could be sent");
        now.owner.set_address(literal("127.0.0.1"));
        now.owner.announce();
        now.note("sending works again");
        now.owner.close().await;
        now.note("closed");
        let last = Rediscovery::stopped(now.owner.snapshot());
        now.note_answer("asked after the end", &last);

        let mut failing = pictures().await;
        failing
            .owner
            .found(Some(Found::Stopped(unreachable())))
            .await;
        failing.note("discovery failed to start");
        now.taken.append(&mut failing.taken);

        let broken = Game::start();
        broken.speak(500, json!({}), 200);
        let mut both = pictures().await;
        for found in both.scout.begin().await {
            both.owner.found(Some(found)).await;
        }
        both.owner.found(Some(Found::Ready)).await;
        both.scout.announce("Pretend-Game-0", broken.port);
        both.scout.announce("Pretend-Game-1", game.port);
        both.rediscover("asked with a broken and a working game")
            .await;
        now.taken.append(&mut both.taken);

        let exported = exported("status.json");
        assert_eq!(now.taken.len(), exported.len());
        for (ours, python) in now.taken.iter().zip(&exported) {
            assert_eq!(ours, python);
        }
    }

    fn exported(name: &str) -> Vec<Value> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../../protocol/values/osc")
            .join(name);
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn chatbox_failures_are_reported_like_python() {
        let mut now = pictures().await;
        let ears = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        now.owner
            .aim("127.0.0.1".to_owned(), ears.local_addr().unwrap().port());
        let mut taken = Vec::new();
        for (name, works, event) in [
            ("typing", false, Event::Typing(TypingReason::Input, true)),
            ("typing", true, Event::Typing(TypingReason::Speech, true)),
            ("typing stopped", false, Event::TypingCleared),
            ("announcement", false, Event::Announced("notice".into())),
            ("page", false, Event::Disclosed("notice".into())),
        ] {
            now.owner
                .set_address(works.then_some(Ipv4Addr::LOCALHOST.into()));
            now.owner.chat(event);
            taken.push(json!({"name": name, "reports": reports(&mut now.events)}));
        }
        assert_eq!(taken, exported("chatbox_failures.json"));
    }

    #[tokio::test]
    async fn a_lasting_failure_is_reported_once_until_it_is_over() {
        fn codes(now: &mut Pictures) -> usize {
            reports(&mut now.events).len()
        }
        fn announce(now: &mut Pictures) -> usize {
            now.owner.chat(Event::Announced("notice".into()));
            codes(now)
        }

        let mut now = pictures().await;
        let ears = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = ears.local_addr().unwrap().port();
        let mut fixed = ConnectionSettings {
            send_port: port,
            ..settings(ConnectionMode::Manual, free_port())
        };
        now.owner.connect(fixed.clone()).await;
        now.owner.set_address(None);
        assert_eq!(announce(&mut now), 1);
        assert_eq!(announce(&mut now), 0);
        now.owner.set_address(literal("127.0.0.1"));
        assert_eq!(announce(&mut now), 0);
        now.owner.set_address(None);
        assert_eq!(announce(&mut now), 1);

        now.owner
            .controls
            .on_event(Time::ZERO, ControlEvent::State(avatar()));
        now.owner.connect(fixed.clone()).await;
        assert_eq!(codes(&mut now), 1);
        now.owner.connect(fixed.clone()).await;
        assert_eq!(codes(&mut now), 0);

        fixed.receive_port = port;
        now.owner.connect(fixed.clone()).await;
        assert!(now.owner.faults.contains(&Fault::Receiver));
        now.owner.connect(fixed).await;
        assert!(now.owner.receiver.is_none());
        assert_eq!(codes(&mut now), 1);
        assert_eq!(announce(&mut now), 1);

        let silent = || Found::Avatar {
            observation: Observation::Unavailable,
            failure: Some(unreachable()),
        };
        codes(&mut now);
        for expected in [1, 0] {
            now.owner.found(Some(silent())).await;
            now.owner.found(Some(Found::Stopped(unreachable()))).await;
            let failures = reports(&mut now.events);
            let discovery = failures
                .iter()
                .filter(|report| report["operation"] == "discovery");
            assert_eq!(discovery.count(), 2 * expected);
        }
    }

    fn avatar() -> AvatarState {
        let english = LanguageId::from_code("en").unwrap();
        let recognizer = RecognizerId::from_name("soniox").unwrap();
        AvatarState {
            talk: false,
            listen: false,
            translation: false,
            captions: false,
            peer_source_auto: false,
            mute_sync: false,
            chatbox_source: false,
            own_source: english,
            own_second_source: None,
            own_target: english,
            own_second_target: None,
            peer_source: english,
            peer_target: english,
            own_recognizer: recognizer,
            peer_recognizer: recognizer,
            translator: TranslatorId::from_selection("local_llm", "local").unwrap(),
            preset: None,
        }
    }

    async fn hears_everything(socket: &UdpSocket) {
        let mut buffer = [0; MAX_PACKET_BYTES];
        for _ in Parameter::ALL {
            timeout(Duration::from_secs(15), socket.recv(&mut buffer))
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "sends multicast packets; run by hand"]
    async fn automatic_mode_moves_to_the_discovered_game() {
        let fallback = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let game = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let game_port = game.local_addr().unwrap().port();
        let types = ServiceTypes {
            port: fallback.local_addr().unwrap().port(),
            ..TEST_SERVICES
        };
        let connection = ConnectionSettings {
            mode: ConnectionMode::Automatic,
            host: "127.0.0.1".to_owned(),
            send_port: types.port,
            receive_port: 0,
            mute_sync: false,
        };
        let (handle, _events) = VrchatHandle::launch(types, connection, ChatboxSettings::default());
        handle.publish(avatar());
        hears_everything(&fallback).await;
        assert_eq!(
            handle.status().destination_source,
            DestinationSource::Fallback
        );

        let daemon = ServiceDaemon::new().unwrap();
        let service = ServiceInfo::new(
            types.osc,
            "Pretend-Game-8",
            "Pretend-Game-8.local.",
            IpAddr::from(Ipv4Addr::LOCALHOST),
            game_port,
            &[("txtvers", "1")][..],
        );
        daemon.register(service.unwrap()).unwrap();
        hears_everything(&game).await;
        let retried = handle.rediscover().await;
        assert_eq!(retried.outcome, RediscoveryOutcome::Applied);
        assert_eq!(retried.status.send_port, Some(game_port));
        assert_eq!(
            retried.status.destination_source,
            DestinationSource::Discovered
        );

        let stopped = timeout(Duration::from_secs(3), handle.close()).await;
        assert!(stopped.is_ok());
        let _ = daemon.shutdown();
    }
}
