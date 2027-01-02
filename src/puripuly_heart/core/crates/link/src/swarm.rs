use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;
use std::time::Duration;

use peeroxide::{JoinOpts, KeyPair, SwarmConfig, SwarmConnection, SwarmError, SwarmHandle};
use puripuly_base::Clock;
use tokio::sync::mpsc::{self, Receiver, Sender, UnboundedSender};
use tokio::task::{AbortHandle, JoinHandle};
use tokio::time::{Instant, sleep_until, timeout, timeout_at};

use crate::grants;
use crate::helper::{Command, Event, Init, LONGEST_LINE, Reason};
use crate::reach::stay_reachable;
use crate::silence::Silence;
use crate::wire::{Key, LONGEST_FRAME, Secret};

const MOST_LINKS: usize = 8;
const MOST_CANDIDATES: usize = 8;
const FREED_LINKS: usize = 3;
const COMMANDS_PER_SECOND: u32 = 256;
const FRAMES_PER_SECOND: u32 = 64;
const INCOMING_PER_SECOND: u32 = 4;
const WAITING_LINES: usize = 64;
const WAITING_FRAMES: usize = 16;
const BUFFER_BYTES: u32 = 256 * 1024;
const STARTUP: Duration = Duration::from_secs(20);
const STOP: Duration = Duration::from_millis(1_500);
const UNPROVEN: Duration = Duration::from_secs(2);
const GRANT_CHECK: Duration = Duration::from_millis(50);
const CANDIDATE: Duration = Duration::from_secs(20);
const GIVES_WAY: Duration = Duration::from_secs(1);
const FIRST_LOOKUP: Duration = Duration::from_secs(1);
const LOOKUP_EVERY: Duration = Duration::from_secs(4);
const FIRST_LOOKUPS: u32 = 3;
const RECOVERY_LOOKUPS: u32 = 8;
const RECOVERY: Duration = Duration::from_secs(60);
const STEADY_LOOKUP: Duration = Duration::from_secs(600);
const MISSED_LOOKUP: Duration = Duration::from_secs(30);
const MISSED_LOOKUPS: u32 = 4;

pub fn run(bootstrap: Vec<String>) -> i32 {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build();
    let Ok(runtime) = runtime else {
        return 1;
    };
    let (lines, writer) = output();
    let failed = runtime.block_on(carry(bootstrap, lines));
    runtime.shutdown_background();
    let _ = writer.join();
    i32::from(failed)
}

fn output() -> (SyncSender<String>, thread::JoinHandle<()>) {
    let (lines, waiting) = sync_channel::<String>(WAITING_LINES);
    let writer = thread::spawn(move || {
        let mut output = io::stdout().lock();
        for mut line in waiting {
            line.push('\n');
            let written = output.write_all(line.as_bytes());
            if written.and_then(|()| output.flush()).is_err() {
                return;
            }
        }
    });
    (lines, writer)
}

enum Input {
    Line(Vec<u8>),
    TooLong,
    Failed,
    Ended,
}

fn input() -> Receiver<Input> {
    let (sender, receiver) = mpsc::channel(WAITING_LINES);
    thread::spawn(move || {
        let mut input = io::stdin().lock();
        loop {
            let mut line = Vec::new();
            let most = LONGEST_LINE as u64 + 1;
            let read = match input.by_ref().take(most).read_until(b'\n', &mut line) {
                Err(_) => Input::Failed,
                Ok(0) => Input::Ended,
                Ok(_) if line.pop() == Some(b'\n') => Input::Line(line),
                Ok(_) => Input::TooLong,
            };
            let last = !matches!(read, Input::Line(_));
            if sender.blocking_send(read).is_err() || last {
                return;
            }
        }
    });
    receiver
}

struct Rate {
    most: u32,
    count: u32,
    until: Instant,
}

impl Rate {
    fn new(most: u32) -> Self {
        Self {
            most,
            count: 0,
            until: Instant::now(),
        }
    }

    fn allows(&mut self) -> bool {
        let now = Instant::now();
        if now >= self.until {
            self.count = 0;
            self.until = now + Duration::from_secs(1);
        }
        self.count += 1;
        self.count <= self.most
    }
}

type Swarm = (SwarmHandle, Receiver<SwarmConnection>);

enum Happened {
    Started(Result<Swarm, Reason>),
    Reachable(Secret),
    Frame(u64, Vec<u8>),
    Sent(u64, Option<u64>),
    Closed(u64),
    Found(Secret, Option<Vec<[u8; 32]>>),
}

struct Outgoing {
    grant: Option<u64>,
    body: Vec<u8>,
}

struct Link {
    key: Key,
    stream: libudx::UdxStreamHandle,
    outgoing: Sender<Outgoing>,
    retained: bool,
    unproven_since: Instant,
    unheard: Option<u64>,
    silence: Silence,
}

struct Candidate {
    since: Instant,
    dial: Option<Instant>,
}

struct Search {
    required: u32,
    remaining: u32,
    until: Instant,
    target: usize,
    next: Instant,
}

impl Search {
    fn first() -> Self {
        let now = Instant::now();
        Self {
            required: FIRST_LOOKUPS,
            remaining: FIRST_LOOKUPS,
            until: now + RECOVERY,
            target: 0,
            next: now + FIRST_LOOKUP,
        }
    }
}

enum Going {
    On,
    Stop(Option<Reason>),
}

struct Carrying {
    clock: Clock,
    lines: SyncSender<String>,
    happened: UnboundedSender<Happened>,
    grants: PathBuf,
    keys: KeyPair,
    swarm: Option<SwarmHandle>,
    links: BTreeMap<u64, Link>,
    last_link: u64,
    wanted: Option<Secret>,
    joined: Option<Secret>,
    reachable: Option<AbortHandle>,
    leaving: Option<JoinHandle<()>>,
    candidates: HashMap<Key, Candidate>,
    search: Option<Search>,
    steady: Instant,
    missed: u32,
    looking: bool,
    incoming: Rate,
    stuck: bool,
}

async fn carry(bootstrap: Vec<String>, lines: SyncSender<String>) -> bool {
    let startup = Instant::now() + STARTUP;
    let mut input = input();
    let mut commands = Rate::new(COMMANDS_PER_SECOND);
    let first = timeout_at(startup, input.recv()).await;
    let init = match &first {
        Ok(Some(Input::Line(line))) => Init::read(line),
        _ => None,
    };
    let Some(init) = init else {
        let reason = match first {
            Err(_) => Reason::StartupTimeout,
            Ok(Some(Input::Failed)) => Reason::StdinFailed,
            Ok(None | Some(Input::Ended)) => return false,
            Ok(Some(_)) => Reason::InvalidCommand,
        };
        let _ = lines.try_send(Event::Failed(reason).write());
        return true;
    };
    let (happened, mut happenings) = mpsc::unbounded_channel();
    let keys = KeyPair::from_seed(init.seed);
    let mut carrying = Carrying {
        clock: Clock::default(),
        lines,
        happened,
        grants: init.grants.into(),
        keys: keys.clone(),
        swarm: None,
        links: BTreeMap::new(),
        last_link: 0,
        wanted: None,
        joined: None,
        reachable: None,
        leaving: None,
        candidates: HashMap::new(),
        search: None,
        steady: Instant::now() + STEADY_LOOKUP,
        missed: 0,
        looking: false,
        incoming: Rate::new(INCOMING_PER_SECOND),
        stuck: false,
    };
    carrying.say(&Event::Identity(Key(keys.public_key)));
    tokio::spawn(start(bootstrap, keys, carrying.happened.clone()));
    let mut connections = None;
    let reason = loop {
        let wake = carrying.next_wake();
        let started = carrying.swarm.is_some();
        let going = tokio::select! {
            line = input.recv() => match line {
                Some(Input::Line(line)) => match Command::read(&line) {
                    Some(command) if commands.allows() => carrying.obey(command).await,
                    _ => Going::Stop(Some(Reason::InvalidCommand)),
                },
                Some(Input::TooLong) => Going::Stop(Some(Reason::InvalidCommand)),
                Some(Input::Failed) => Going::Stop(Some(Reason::StdinFailed)),
                Some(Input::Ended) | None => Going::Stop(None),
            },
            Some(happening) = happenings.recv() => match happening {
                Happened::Started(Ok((swarm, incoming))) => {
                    connections = Some(incoming);
                    carrying.started(swarm).await
                }
                Happened::Started(Err(reason)) => Going::Stop(Some(reason)),
                Happened::Reachable(topic) => carrying.announce(topic).await,
                happening => {
                    carrying.happen(happening).await;
                    Going::On
                }
            },
            connection = next_connection(&mut connections) => match connection {
                Some(connection) => {
                    carrying.connect(connection);
                    Going::On
                }
                None => Going::Stop(Some(Reason::InternalError)),
            },
            () = sleep_until(wake) => {
                carrying.tick(Instant::now()).await;
                Going::On
            }
            () = sleep_until(startup), if !started => Going::Stop(Some(Reason::StartupTimeout)),
        };
        if carrying.stuck {
            break Some(Reason::InternalError);
        }
        if let Going::Stop(reason) = going {
            break reason;
        }
    };
    if let Some(reason) = reason {
        carrying.say(&Event::Failed(reason));
    }
    let _ = timeout(STOP, carrying.stop()).await;
    reason.is_some()
}

async fn next_connection(
    connections: &mut Option<Receiver<SwarmConnection>>,
) -> Option<SwarmConnection> {
    match connections {
        Some(connections) => connections.recv().await,
        None => std::future::pending().await,
    }
}

fn denied(error: &SwarmError) -> bool {
    let mut cause: Option<&(dyn Error + 'static)> = Some(error);
    while let Some(error) = cause {
        let kind = error.downcast_ref::<io::Error>().map(io::Error::kind);
        if kind == Some(io::ErrorKind::PermissionDenied) {
            return true;
        }
        cause = error.source();
    }
    false
}

async fn start(bootstrap: Vec<String>, keys: KeyPair, happened: UnboundedSender<Happened>) {
    let started = enter(&bootstrap, keys).await;
    let _ = happened.send(Happened::Started(started));
}

async fn enter(bootstrap: &[String], keys: KeyPair) -> Result<Swarm, Reason> {
    let mut config = SwarmConfig::with_public_bootstrap();
    config.key_pair = Some(keys);
    config.max_peers = MOST_LINKS;
    config.max_parallel = MOST_LINKS;
    config.read_buffer_limit = Some(BUFFER_BYTES);
    config.write_buffer_limit = Some(BUFFER_BYTES);
    if !bootstrap.is_empty() {
        config.dht.dht.bootstrap = bootstrap.to_vec();
    }
    if bootstrap.iter().any(|node| node.starts_with("127.")) {
        config.dht.dht.host = "127.0.0.1".to_owned();
        config.dht.dht.firewalled = false;
        config.dht.dht.ephemeral = Some(true);
    }
    match peeroxide::spawn(config).await {
        Ok((_, swarm, connections)) => match swarm.dht().table_size().await {
            Ok(nodes) if nodes > 0 => Ok((swarm, connections)),
            _ => Err(Reason::BootstrapFailed),
        },
        Err(error) if denied(&error) => Err(Reason::AccessDenied),
        Err(_) => Err(Reason::BootstrapFailed),
    }
}

impl Carrying {
    fn say(&mut self, event: &Event) {
        self.stuck |= self.lines.try_send(event.write()).is_err();
    }

    async fn stop(&mut self) {
        for link in self.links.values() {
            link.stream.destroy();
        }
        if let Some(reachable) = self.reachable.take() {
            reachable.abort();
        }
        let Some(swarm) = &self.swarm else {
            return;
        };
        if let Some(topic) = self.joined {
            let _ = swarm.leave(topic).await;
            let _ = swarm.dht().unannounce(topic, &self.keys).await;
        } else if let Some(leaving) = self.leaving.take() {
            let _ = leaving.await;
        }
        let _ = swarm.destroy().await;
    }

    fn next_wake(&self) -> Instant {
        let now = Instant::now();
        let unheard = self.links.values().any(|link| link.unheard.is_some());
        let unproven = self.links.values().filter(|link| !link.retained);
        let reclaim = unproven
            .map(|link| link.unproven_since + UNPROVEN)
            .min()
            .filter(|_| self.links.len() >= MOST_LINKS && self.wanted.is_some());
        let silences = self.links.values().filter_map(|link| link.silence.ends());
        let silent = silences.min().map(|at| self.clock.instant(at).into());
        let lookup = self.search.as_ref().map(|search| search.next);
        let lookup = lookup.filter(|_| !self.looking);
        let idle = |(key, candidate): (&Key, &Candidate)| {
            let wake = candidate.dial.unwrap_or(candidate.since + CANDIDATE);
            (!self.connected(*key)).then_some(wake)
        };
        [
            reclaim,
            silent,
            lookup,
            unheard.then_some(now + GRANT_CHECK),
        ]
        .into_iter()
        .flatten()
        .chain((!self.looking).then_some(self.steady))
        .chain(self.candidates.iter().filter_map(idle))
        .fold(now + STEADY_LOOKUP, Instant::min)
    }

    async fn tick(&mut self, now: Instant) {
        self.check_grants();
        self.hang_up_on_the_silent();
        self.reclaim(now).await;
        let expired: Vec<Key> = self
            .candidates
            .iter()
            .filter(|(key, known)| now >= known.since + CANDIDATE && !self.connected(**key))
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            self.give_up(key).await;
        }
        self.dial(now).await;
        if self.looking {
            return;
        }
        if let Some(search) = &mut self.search
            && now >= search.next
        {
            self.look();
        } else if now >= self.steady {
            self.steady = now + STEADY_LOOKUP;
            self.look();
        }
    }

    async fn dial(&mut self, now: Instant) {
        let Some(swarm) = &self.swarm else {
            return;
        };
        for (key, candidate) in &mut self.candidates {
            let connected = self.links.values().any(|link| link.key == *key);
            if !connected && candidate.dial.is_some_and(|dial| now >= dial) {
                candidate.dial = None;
                let _ = swarm.join_peer(key.0).await;
            }
        }
    }

    fn check_grants(&mut self) {
        let revoked: Vec<u64> = self
            .links
            .iter()
            .filter(|(_, link)| {
                let unheard = link.unheard;
                unheard.is_some_and(|grant| !grants::file(&self.grants, grant).exists())
            })
            .map(|(number, _)| *number)
            .collect();
        for number in revoked {
            self.close(number);
        }
    }

    fn hang_up_on_the_silent(&mut self) {
        let now = self.clock.now();
        let silent = |link: &Link| link.silence.ends().is_some_and(|ends| now >= ends);
        let numbers = self.links.iter().filter(|(_, link)| silent(link));
        let numbers: Vec<u64> = numbers.map(|(number, _)| *number).collect();
        for number in numbers {
            self.close(number);
        }
    }

    async fn reclaim(&mut self, now: Instant) {
        if self.wanted.is_none() || self.links.len() < MOST_LINKS {
            return;
        }
        let unproven: Vec<(u64, Key)> = self
            .links
            .iter()
            .filter(|(_, link)| !link.retained && now >= link.unproven_since + UNPROVEN)
            .map(|(number, link)| (*number, link.key))
            .take(FREED_LINKS)
            .collect();
        for (number, key) in unproven {
            self.close(number);
            self.give_up(key).await;
        }
    }

    async fn give_up(&mut self, key: Key) {
        if self.candidates.remove(&key).is_some()
            && let Some(swarm) = &self.swarm
        {
            let _ = swarm.leave_peer(key.0).await;
        }
    }

    fn connected(&self, key: Key) -> bool {
        self.links.values().any(|link| link.key == key)
    }

    async fn started(&mut self, swarm: SwarmHandle) -> Going {
        self.swarm = Some(swarm);
        self.say(&Event::Bootstrapped);
        self.say(&Event::Listening);
        self.apply_topic().await
    }

    async fn obey(&mut self, command: Command) -> Going {
        match command {
            Command::Stop => return Going::Stop(None),
            Command::Topic(topic) => {
                if topic != self.wanted {
                    self.wanted = topic;
                    for link in self.links.values_mut() {
                        link.retained = false;
                        link.unproven_since = Instant::now();
                    }
                }
                return self.apply_topic().await;
            }
            Command::Retain { link, current } => {
                if let Some(link) = self.links.get_mut(&link)
                    && link.retained != current
                {
                    link.retained = current;
                    link.unproven_since = Instant::now();
                }
            }
            Command::Drop { link } => self.close(link),
            Command::Send { link, grant, body } => {
                let topic = self.wanted.is_some();
                if let Some(known) = self.links.get_mut(&link) {
                    known.silence.said(&body);
                    let allowed = grant.is_none() || topic;
                    let outgoing = Outgoing { grant, body };
                    if !allowed || known.outgoing.try_send(outgoing).is_err() {
                        self.close(link);
                    }
                }
            }
        }
        Going::On
    }

    async fn apply_topic(&mut self) -> Going {
        let Some(swarm) = self.swarm.clone().filter(|_| self.joined != self.wanted) else {
            return Going::On;
        };
        self.search = None;
        if let Some(reachable) = self.reachable.take() {
            reachable.abort();
        }
        if let Some(topic) = self.joined.take() {
            for key in self.candidates.drain().map(|(key, _)| key) {
                let _ = swarm.leave_peer(key.0).await;
            }
            let _ = swarm.leave(topic).await;
            let (swarm, keys) = (swarm.clone(), self.keys.clone());
            self.leaving = Some(tokio::spawn(async move {
                let _ = swarm.dht().unannounce(topic, &keys).await;
            }));
        }
        if let Some(topic) = self.wanted {
            self.joined = Some(topic);
            let happened = self.happened.clone();
            let reachable = move || {
                let _ = happened.send(Happened::Reachable(topic));
            };
            let stays = stay_reachable(swarm.dht().clone(), self.keys.clone(), reachable);
            self.reachable = Some(tokio::spawn(stays).abort_handle());
            self.steady = Instant::now() + STEADY_LOOKUP;
            self.search = Some(Search::first());
        }
        Going::On
    }

    async fn announce(&mut self, topic: Secret) -> Going {
        let Some(swarm) = self.swarm.as_ref().filter(|_| self.joined == Some(topic)) else {
            return Going::On;
        };
        let mut announce = JoinOpts::default();
        announce.client = false;
        if swarm.join(topic, announce).await.is_err() {
            return Going::Stop(Some(Reason::TopicFailed));
        }
        self.search = Some(Search::first());
        Going::On
    }

    fn look(&mut self) {
        let (Some(swarm), Some(topic)) = (self.swarm.clone(), self.joined) else {
            return;
        };
        self.looking = true;
        let happened = self.happened.clone();
        tokio::spawn(async move {
            let found = swarm.dht().lookup_with_replies(topic).await;
            let found = found.ok().filter(|found| found.replies > 0).map(|found| {
                let peers = found.results.into_iter().flat_map(|result| result.peers);
                peers.map(|peer| peer.public_key).collect()
            });
            let _ = happened.send(Happened::Found(topic, found));
        });
    }

    async fn found(&mut self, topic: Secret, found: Option<Vec<[u8; 32]>>) {
        self.looking = false;
        if self.joined != Some(topic) {
            return;
        }
        let now = Instant::now();
        let Some(found) = found else {
            let search = self.search.get_or_insert(Search {
                required: 1,
                remaining: 1,
                until: now,
                target: 0,
                next: now,
            });
            search.until = now + RECOVERY;
            search.next = now + LOOKUP_EVERY;
            return;
        };
        let own = self.keys.public_key;
        let missed = found
            .iter()
            .any(|key| *key != own && !self.connected(Key(*key)));
        for key in found.into_iter().map(Key) {
            if self.candidates.len() >= MOST_CANDIDATES {
                break;
            }
            if key.0 != self.keys.public_key {
                let first = self.keys.public_key > key.0;
                let dial = if first { now } else { now + GIVES_WAY };
                self.candidates.entry(key).or_insert(Candidate {
                    since: now,
                    dial: Some(dial),
                });
            }
        }
        self.dial(now).await;
        if let Some(search) = &mut self.search {
            search.required = search.required.saturating_sub(1);
            search.remaining = search.remaining.saturating_sub(1);
            search.next = now + LOOKUP_EVERY;
            if search.remaining == 0 || search.next >= search.until {
                self.search = None;
            }
        }
        self.end_search();
        if self.search.is_some() {
            self.missed = 0;
        } else if missed {
            let slower = 2u32.saturating_pow(self.missed.saturating_sub(MISSED_LOOKUPS - 1));
            self.steady = now + STEADY_LOOKUP.min(MISSED_LOOKUP.saturating_mul(slower));
            self.missed = self.missed.saturating_add(1);
        }
    }

    fn end_search(&mut self) {
        let open = self.links.len();
        let done = |search: &Search| search.required == 0 && open >= search.target;
        if self.search.as_ref().is_some_and(done) {
            self.search = None;
        }
    }

    fn connect(&mut self, connection: SwarmConnection) {
        let stream = connection.peer.stream.get_ref().handle();
        let refused = !connection.is_initiator && !self.incoming.allows();
        if self.joined.is_none() || self.joined != self.wanted || refused {
            stream.destroy();
            return;
        }
        let key = Key(connection.peer.remote_public_key);
        let known = self.links.iter().find(|(_, link)| link.key == key);
        if let Some(number) = known.map(|(number, _)| *number) {
            self.close(number);
        }
        if self.links.len() >= MOST_LINKS {
            stream.destroy();
            return;
        }
        self.last_link += 1;
        let number = self.last_link;
        let handshake = Box::new(*connection.peer.stream.handshake_hash());
        let (outgoing, waiting) = mpsc::channel(WAITING_FRAMES);
        tokio::spawn(converse(
            number,
            connection,
            waiting,
            self.grants.clone(),
            self.happened.clone(),
        ));
        self.links.insert(
            number,
            Link {
                key,
                stream,
                outgoing,
                retained: false,
                unproven_since: Instant::now(),
                unheard: None,
                silence: Silence::default(),
            },
        );
        self.say(&Event::Connected {
            link: number,
            key,
            handshake,
        });
        self.end_search();
    }

    fn close(&mut self, number: u64) {
        let Some(link) = self.links.remove(&number) else {
            return;
        };
        link.stream.destroy();
        let now = Instant::now();
        if let Some(candidate) = self.candidates.get_mut(&link.key) {
            candidate.since = now;
        }
        self.say(&Event::Disconnected { link: number });
        if self.joined.is_some() {
            let search = self.search.take();
            let target = search.as_ref().map_or(0, |search| search.target);
            self.search = Some(Search {
                required: search.as_ref().map_or(0, |search| search.required),
                remaining: RECOVERY_LOOKUPS,
                until: now + RECOVERY,
                target: target.max(self.links.len() + 1),
                next: search.map_or(now + LOOKUP_EVERY, |search| search.next),
            });
        }
    }

    async fn happen(&mut self, happening: Happened) {
        match happening {
            Happened::Frame(link, body) => {
                if let Some(known) = self.links.get_mut(&link) {
                    known.unheard = None;
                    known.silence.heard(self.clock.now(), &body);
                    self.say(&Event::Frame { link, body });
                }
            }
            Happened::Sent(link, grant) => {
                if let Some(known) = self.links.get_mut(&link) {
                    known.unheard = grant.or(known.unheard);
                    self.say(&Event::Sent { link });
                }
            }
            Happened::Closed(link) => self.close(link),
            Happened::Found(topic, found) => self.found(topic, found).await,
            Happened::Started(_) | Happened::Reachable(_) => {}
        }
    }
}

async fn converse(
    link: u64,
    connection: SwarmConnection,
    mut waiting: Receiver<Outgoing>,
    grants: PathBuf,
    happened: UnboundedSender<Happened>,
) {
    let (mut reader, mut writer) = connection.peer.stream.into_split();
    let mut frames = Rate::new(FRAMES_PER_SECOND);
    let heard = async {
        while let Ok(Some(body)) = reader.read().await {
            let sound = (1..=LONGEST_FRAME).contains(&body.len()) && frames.allows();
            if !sound || happened.send(Happened::Frame(link, body)).is_err() {
                return;
            }
        }
    };
    let said = async {
        while let Some(Outgoing { grant, body }) = waiting.recv().await {
            let granted = grant.is_none_or(|grant| grants::file(&grants, grant).exists());
            if !granted || writer.write(&body).await.is_err() {
                return;
            }
            let _ = happened.send(Happened::Sent(link, grant));
        }
    };
    tokio::select! {
        () = heard => {}
        () = said => {}
    }
    let _ = happened.send(Happened::Closed(link));
}
