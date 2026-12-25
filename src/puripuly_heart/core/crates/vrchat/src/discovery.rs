use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use mdns_sd::{Receiver, ResolvedService, ScopedIp, ServiceDaemon, ServiceEvent, ServiceInfo};
use puripuly_base::{Clock, Failure, FailureCategory, Time};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::{sleep_until, timeout};

use crate::query::{QueryError, QueryServer, SERVICE_NAME, ask};
use crate::status::Observation;

const RECORD_SECONDS: u32 = 120;
const COALESCE_MS: u64 = 50;
const HEALTHY_PROBE_MS: u64 = 60_000;
const RETRY_MS: [u64; 4] = [2_000, 5_000, 15_000, 30_000];
const MAX_CAUSES: usize = 8;
const GOODBYE_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug)]
pub struct ServiceTypes {
    pub query: &'static str,
    pub osc: &'static str,
    pub name: &'static str,
    pub port: u16,
}

pub const VRCHAT_SERVICES: ServiceTypes = ServiceTypes {
    query: "_oscjson._tcp.local.",
    osc: "_osc._udp.local.",
    name: "vrchat",
    port: 9_000,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Service {
    pub id: String,
    pub host: IpAddr,
    pub query_port: Option<u16>,
    pub send_port: Option<u16>,
    is_wanted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Announced {
    host: Option<IpAddr>,
    port: Option<u16>,
    name: Option<String>,
    osc_port: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Query,
    Osc,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Pair {
    query: Option<Announced>,
    osc: Option<Announced>,
}

#[derive(Debug)]
struct Services {
    name: &'static str,
    found: BTreeMap<String, Pair>,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Schedule {
    changed: Option<Time>,
    probe: Option<Time>,
    step: usize,
    warned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Retry,
    Avatar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    Start,
    Timer,
    Asked(Request),
}

#[derive(Debug)]
pub enum Found {
    Target {
        service: Option<Service>,
        observation: Observation,
        failure: Option<Failure>,
        changed: bool,
        announce: bool,
    },
    Avatar {
        observation: Observation,
        failure: Option<Failure>,
    },
    Ready,
    Answered(Request),
    Trouble {
        failure: Failure,
        recovered: bool,
    },
    Stopped(Failure),
}

pub struct Discovery {
    pub found: mpsc::UnboundedReceiver<Found>,
    requests: mpsc::UnboundedSender<Request>,
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

struct Seeker {
    clock: Clock,
    services: Services,
    schedule: Schedule,
    current: Option<Service>,
    found: mpsc::UnboundedSender<Found>,
}

struct Discovered {
    service: Option<Service>,
    observation: Observation,
    failure: Option<Failure>,
}

impl Announced {
    fn read(service: &ResolvedService) -> Self {
        let text = |name| service.txt_properties.get_property_val_str(name);
        let port = |name| {
            text(name)
                .and_then(|port| port.trim().parse().ok())
                .filter(|port| *port > 0)
        };
        let addresses = || service.addresses.iter().map(ScopedIp::to_ip_addr);
        Self {
            host: addresses()
                .filter(IpAddr::is_ipv4)
                .min_by_key(|address| (!address.is_loopback(), *address))
                .or_else(|| addresses().min()),
            port: Some(service.port).filter(|port| *port > 0),
            name: text("NAME").map(str::to_owned),
            osc_port: port("OSC_PORT").or_else(|| port("OSC_SEND_PORT")),
        }
    }
}

impl Pair {
    fn service(&self, id: &str, name: &str) -> Option<Service> {
        let preferred = self.query.as_ref().or(self.osc.as_ref())?;
        let osc = self.osc.as_ref();
        let is_wanted = |text: &str| text.to_lowercase().contains(name);
        Some(Service {
            id: id.to_owned(),
            host: preferred
                .host
                .or_else(|| osc.and_then(|osc| osc.host))
                .unwrap_or(Ipv4Addr::LOCALHOST.into()),
            query_port: self.query.as_ref().and_then(|query| query.port),
            send_port: osc
                .and_then(|osc| osc.osc_port.or(osc.port))
                .or_else(|| self.query.as_ref().and_then(|query| query.osc_port)),
            is_wanted: is_wanted(id) || preferred.name.as_deref().is_some_and(is_wanted),
        })
    }

    fn slot(&mut self, kind: Kind) -> &mut Option<Announced> {
        match kind {
            Kind::Query => &mut self.query,
            Kind::Osc => &mut self.osc,
        }
    }
}

impl Services {
    fn update(&mut self, kind: Kind, id: &str, announced: Option<Announced>) -> bool {
        let pair = self.found.entry(id.to_owned()).or_default();
        let before = pair.clone();
        *pair.slot(kind) = announced;
        let changed = *pair != before
            && [&before, &*pair].iter().any(|pair| {
                pair.service(id, self.name)
                    .is_some_and(|service| service.is_wanted)
            });
        if *pair == Pair::default() {
            self.found.remove(id);
        }
        changed
    }

    fn wanted(&self, preferred: Option<&str>) -> Vec<Service> {
        let mut services: Vec<Service> = self
            .found
            .iter()
            .filter_map(|(id, pair)| pair.service(id, self.name))
            .filter(|service| service.is_wanted)
            .collect();
        services.sort_by_cached_key(|service| {
            (
                Some(service.id.as_str()) != preferred,
                service.id.to_lowercase(),
            )
        });
        services
    }
}

impl Schedule {
    fn notice(&mut self, now: Time) {
        self.changed.get_or_insert(now.after(COALESCE_MS));
    }

    fn next(&self) -> Option<Time> {
        self.changed.or(self.probe)
    }

    fn settle(&mut self, now: Time, usable: bool, troubled: bool) {
        if usable {
            self.probe = Some(now.after(HEALTHY_PROBE_MS));
        } else if troubled {
            self.probe = Some(now.after(RETRY_MS[self.step.min(RETRY_MS.len() - 1)]));
            self.step = (self.step + 1).min(RETRY_MS.len());
            return;
        } else {
            self.probe = None;
        }
        self.step = 0;
        self.warned = false;
    }
}

fn unavailable(operation: &str) -> Failure {
    Failure::new(
        "osc_control",
        operation,
        "oscquery_unavailable",
        FailureCategory::Connectivity,
    )
}

pub fn unreachable() -> Failure {
    unavailable("discovery").with("remote_delivery", "unacknowledged")
}

fn query_failure(operation: &str, error: &QueryError) -> Failure {
    let mut failure = unavailable(operation)
        .with("observation_succeeded", false)
        .with("timed_out", matches!(error, QueryError::Timeout));
    if let QueryError::Status(status) = error {
        failure.status = Some(status.as_u16());
    }
    failure
}

fn port(answer: &Map<String, Value>, name: &str) -> Option<u16> {
    let value = answer.get(name)?;
    let port = value
        .as_u64()
        .or_else(|| value.as_str()?.trim().parse().ok())?;
    u16::try_from(port).ok().filter(|port| *port > 0)
}

impl Seeker {
    async fn resolve(&self, mut service: Service) -> Result<Service, QueryError> {
        if let Some(query_port) = service.query_port {
            let server = SocketAddr::new(service.host, query_port);
            let answer = ask(server, "/?HOST_INFO").await?;
            if let Some(host) = answer
                .get("OSC_IP")
                .and_then(Value::as_str)
                .and_then(|host| host.trim().parse().ok())
            {
                service.host = host;
            }
            service.send_port = port(&answer, "OSC_PORT").or(service.send_port);
        }
        Ok(service)
    }

    async fn discover(&self, preferred: Option<&str>) -> Discovered {
        let mut service: Option<Service> = None;
        let mut failures = Vec::new();
        for candidate in self.services.wanted(preferred) {
            match self.resolve(candidate).await {
                Ok(resolved) if resolved.send_port.is_some() => {
                    service = Some(resolved);
                    break;
                }
                Ok(resolved) => service = service.or(Some(resolved)),
                Err(error) if failures.len() < MAX_CAUSES => {
                    failures.push(query_failure("host_info", &error));
                }
                Err(_) => {}
            }
        }
        let usable = service
            .as_ref()
            .is_some_and(|service| service.send_port.is_some());
        let observation = if !failures.is_empty() && !usable {
            Observation::Unavailable
        } else if service.is_some() {
            Observation::Available
        } else {
            Observation::Absent
        };
        let failure = failures
            .into_iter()
            .reduce(|first, next| first.because(next));
        Discovered {
            service,
            observation,
            failure,
        }
    }

    async fn refresh(&mut self, cause: Cause) {
        let preferred = (self.schedule.changed.is_none() && self.schedule.step == 0)
            .then_some(self.current.as_ref())
            .flatten()
            .map(|service| service.id.clone());
        self.schedule.changed = None;
        let Discovered {
            service,
            observation,
            failure,
        } = self.discover(preferred.as_deref()).await;
        let usable = service
            .as_ref()
            .is_some_and(|service| service.send_port.is_some());
        let unavailable = observation == Observation::Unavailable;
        if let Some(failure) = &failure
            && (cause == Cause::Asked(Request::Retry) || unavailable && !self.schedule.warned)
        {
            let _ = self.found.send(Found::Trouble {
                failure: failure.clone(),
                recovered: usable,
            });
            self.schedule.warned |= unavailable;
        }
        self.schedule
            .settle(self.clock.now(), usable, unavailable || service.is_some());
        let changed = service != self.current;
        self.current = service;
        let _ = self.found.send(Found::Target {
            service: self.current.clone(),
            observation,
            failure,
            changed: changed || cause != Cause::Timer,
            announce: changed && cause == Cause::Timer && self.current.is_some(),
        });
        if (changed || cause != Cause::Timer)
            && let Some(service) = &self.current
        {
            let avatar = self.avatar(service).await;
            let _ = self.found.send(avatar);
        }
        if let Cause::Asked(request) = cause {
            let _ = self.found.send(Found::Answered(request));
        }
    }

    async fn avatar(&self, service: &Service) -> Found {
        let Some(query_port) = service.query_port else {
            return Found::Avatar {
                observation: Observation::Unsupported,
                failure: None,
            };
        };
        match ask(SocketAddr::new(service.host, query_port), "/avatar").await {
            Ok(_) => Found::Avatar {
                observation: Observation::Available,
                failure: None,
            },
            Err(error) => Found::Avatar {
                observation: Observation::Unavailable,
                failure: Some(query_failure("avatar_query", &error)),
            },
        }
    }

    fn hear(&mut self, kind: Kind, service_type: &str, event: ServiceEvent) {
        let id = |name: &str| {
            name.strip_suffix(service_type)
                .and_then(|name| name.strip_suffix('.'))
                .unwrap_or(name)
                .to_owned()
        };
        let changed = match event {
            ServiceEvent::ServiceResolved(service) => self.services.update(
                kind,
                &id(&service.fullname),
                Some(Announced::read(&service)),
            ),
            ServiceEvent::ServiceRemoved(_, name) => self.services.update(kind, &id(&name), None),
            _ => false,
        };
        if changed {
            self.schedule.notice(self.clock.now());
        }
    }
}

fn announcements(
    types: ServiceTypes,
    query_port: u16,
    receive_port: u16,
) -> mdns_sd::Result<[ServiceInfo; 2]> {
    let instance = format!("{}-{}", SERVICE_NAME.replace(' ', "-"), std::process::id());
    let properties = [
        ("txtvers", "1".to_owned()),
        ("NAME", SERVICE_NAME.to_owned()),
        ("OSC_IP", Ipv4Addr::LOCALHOST.to_string()),
        ("OSC_PORT", receive_port.to_string()),
        ("EXTENSIONS", String::new()),
    ];
    let announcement = |service_type, port| {
        let mut service = ServiceInfo::new(
            service_type,
            &instance,
            &format!("{instance}.local."),
            IpAddr::from(Ipv4Addr::LOCALHOST),
            port,
            &properties[..],
        )?;
        service.set_host_ttl(RECORD_SECONDS)?;
        service.set_other_ttl(RECORD_SECONDS)?;
        Ok(service)
    };
    Ok([
        announcement(types.query, query_port)?,
        announcement(types.osc, receive_port)?,
    ])
}

fn register(
    daemon: &ServiceDaemon,
    types: ServiceTypes,
    query_port: u16,
    receive_port: u16,
) -> mdns_sd::Result<()> {
    for service in announcements(types, query_port, receive_port)? {
        daemon.register(service)?;
    }
    Ok(())
}

struct Network {
    daemon: ServiceDaemon,
    query: Receiver<ServiceEvent>,
    osc: Receiver<ServiceEvent>,
    server: QueryServer,
}

impl Network {
    async fn open(types: ServiceTypes, receive_port: u16) -> Result<Self, Failure> {
        let failed = |_| unreachable();
        let server = QueryServer::bind(receive_port)
            .await
            .map_err(|error| unreachable().with("reason", error.kind().to_string()))?;
        let daemon = ServiceDaemon::new().map_err(failed)?;
        Ok(Self {
            query: daemon.browse(types.query).map_err(failed)?,
            osc: daemon.browse(types.osc).map_err(failed)?,
            daemon,
            server,
        })
    }

    async fn close(self) {
        if let Ok(done) = self.daemon.shutdown() {
            let _ = timeout(GOODBYE_TIMEOUT, done.recv_async()).await;
        }
    }
}

async fn run(
    types: ServiceTypes,
    receive_port: Option<u16>,
    clock: Clock,
    found: &mpsc::UnboundedSender<Found>,
    requests: &mut mpsc::UnboundedReceiver<Request>,
    mut stop: oneshot::Receiver<()>,
) -> Result<(), Failure> {
    let mut network = Network::open(types, receive_port.unwrap_or_default()).await?;
    let mut seeker = Seeker {
        clock,
        services: Services {
            name: types.name,
            found: BTreeMap::new(),
        },
        schedule: Schedule::default(),
        current: None,
        found: found.clone(),
    };
    seeker.refresh(Cause::Start).await;
    if let Some(receive_port) = receive_port
        && register(&network.daemon, types, network.server.port, receive_port).is_err()
    {
        network.close().await;
        return Err(unreachable());
    }
    let _ = found.send(Found::Ready);
    let seek = async {
        loop {
            let due = seeker.schedule.next().map(|due| clock.instant(due));
            tokio::select! {
                Ok(event) = network.query.recv_async() => {
                    seeker.hear(Kind::Query, types.query, event);
                }
                Ok(event) = network.osc.recv_async() => {
                    seeker.hear(Kind::Osc, types.osc, event);
                }
                Some(request) = requests.recv() => seeker.refresh(Cause::Asked(request)).await,
                () = async { sleep_until(due.unwrap_or_else(std::time::Instant::now).into()).await },
                    if due.is_some() => seeker.refresh(Cause::Timer).await,
            }
        }
    };
    tokio::select! {
        () = seek => {}
        () = network.server.serve() => {}
        _ = &mut stop => {}
    }
    network.close().await;
    Ok(())
}

impl Discovery {
    pub fn start(
        types: ServiceTypes,
        receive_port: Option<u16>,
        clock: Clock,
        previous: Option<JoinHandle<()>>,
    ) -> Self {
        let (found_sender, found) = mpsc::unbounded_channel();
        let (requests, mut request_receiver) = mpsc::unbounded_channel();
        let (stop, stopped) = oneshot::channel();
        let task = tokio::spawn(async move {
            if let Some(previous) = previous {
                let _ = previous.await;
            }
            if let Err(failure) = run(
                types,
                receive_port,
                clock,
                &found_sender,
                &mut request_receiver,
                stopped,
            )
            .await
            {
                let _ = found_sender.send(Found::Stopped(failure));
            }
        });
        Self {
            found,
            requests,
            stop,
            task,
        }
    }

    pub fn ask(&self, request: Request) -> bool {
        self.requests.send(request).is_ok()
    }

    pub fn stop(self) -> JoinHandle<()> {
        let _ = self.stop.send(());
        self.task
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub const TEST_SERVICES: ServiceTypes = ServiceTypes {
        query: "_ppojq._tcp.local.",
        osc: "_ppojo._udp.local.",
        name: "pretend-game",
        port: 0,
    };

    fn seeker() -> (Seeker, mpsc::UnboundedReceiver<Found>) {
        let (sender, found) = mpsc::unbounded_channel();
        let seeker = Seeker {
            clock: Clock::default(),
            services: Services {
                name: TEST_SERVICES.name,
                found: BTreeMap::new(),
            },
            schedule: Schedule::default(),
            current: None,
            found: sender,
        };
        (seeker, found)
    }

    fn announced(port: u16) -> Announced {
        Announced {
            host: Some(Ipv4Addr::LOCALHOST.into()),
            port: Some(port),
            name: None,
            osc_port: None,
        }
    }

    fn heard(found: &mut mpsc::UnboundedReceiver<Found>) -> Vec<Found> {
        std::iter::from_fn(|| found.try_recv().ok()).collect()
    }

    pub struct Scout {
        seeker: Seeker,
        found: mpsc::UnboundedReceiver<Found>,
    }

    impl Scout {
        pub fn new() -> Self {
            let (seeker, found) = seeker();
            Self { seeker, found }
        }

        pub fn announce(&mut self, id: &str, port: u16) {
            self.seeker
                .services
                .update(Kind::Query, id, Some(announced(port)));
        }

        pub async fn begin(&mut self) -> Vec<Found> {
            self.refresh(Cause::Start).await
        }

        pub async fn look(&mut self, request: Option<Request>) -> Vec<Found> {
            self.refresh(request.map_or(Cause::Timer, Cause::Asked))
                .await
        }

        async fn refresh(&mut self, cause: Cause) -> Vec<Found> {
            self.seeker.refresh(cause).await;
            heard(&mut self.found)
        }
    }

    #[tokio::test]
    async fn follows_the_announced_game_and_backs_off_when_it_is_silent() {
        let (mut seeker, mut found) = seeker();
        let mut server = QueryServer::bind(4_321).await.unwrap();
        let port = server.port;
        assert!(
            !seeker
                .services
                .update(Kind::Query, "other-1", Some(announced(port)))
        );
        assert!(
            seeker
                .services
                .update(Kind::Query, "Pretend-Game-1", Some(announced(port)))
        );
        assert!(
            !seeker
                .services
                .update(Kind::Query, "Pretend-Game-1", Some(announced(port)))
        );

        let serving = tokio::spawn(async move { server.serve().await });
        seeker.refresh(Cause::Start).await;
        let answers = heard(&mut found);
        assert!(
            matches!(
                answers.as_slice(),
                [
                    Found::Target {
                        service: Some(Service {
                            send_port: Some(4_321),
                            ..
                        }),
                        observation: Observation::Available,
                        failure: None,
                        changed: true,
                        announce: false,
                    },
                    Found::Avatar {
                        observation: Observation::Available,
                        failure: None
                    },
                ]
            ),
            "{answers:?}"
        );
        serving.abort();
        let _ = serving.await;
        let closing = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port))
            .await
            .unwrap();
        tokio::spawn(async move { while closing.accept().await.is_ok() {} });

        let mut warnings = 0;
        for expected in [2, 5, 15, 30, 30] {
            seeker.refresh(Cause::Timer).await;
            let probe = seeker.schedule.next().unwrap().since(seeker.clock.now());
            assert!(
                (expected * 1_000 - 500..=expected * 1_000).contains(&probe),
                "{probe}"
            );
            for answer in heard(&mut found) {
                match answer {
                    Found::Trouble { .. } => warnings += 1,
                    Found::Target { observation, .. } => {
                        assert_eq!(observation, Observation::Unavailable);
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
        assert_eq!(warnings, 1);

        assert!(seeker.services.update(Kind::Query, "Pretend-Game-1", None));
        seeker.refresh(Cause::Timer).await;
        assert_eq!(seeker.schedule, Schedule::default());
    }

    #[test]
    fn vrchat_is_told_where_we_receive_for_two_minutes() {
        let instance = format!("PuriPuly-Heart-{}", std::process::id());
        let announced = announcements(VRCHAT_SERVICES, 5_678, 4_321).unwrap();
        for (service, (service_type, port)) in announced
            .iter()
            .zip([("_oscjson._tcp.local.", 5_678), ("_osc._udp.local.", 4_321)])
        {
            assert_eq!(service.get_fullname(), format!("{instance}.{service_type}"));
            assert_eq!(service.get_port(), port);
            assert_eq!(
                (service.get_host_ttl(), service.get_other_ttl()),
                (120, 120)
            );
            for (name, value) in [
                ("txtvers", "1"),
                ("NAME", "PuriPuly Heart"),
                ("OSC_IP", "127.0.0.1"),
                ("OSC_PORT", "4321"),
            ] {
                assert_eq!(service.get_property_val_str(name), Some(value), "{name}");
            }
        }
    }

    #[test]
    fn announced_osc_port_beats_the_query_text() {
        let mut services = Services {
            name: TEST_SERVICES.name,
            found: BTreeMap::new(),
        };
        let query = Announced {
            osc_port: Some(1),
            ..announced(8_080)
        };
        services.update(Kind::Query, "Pretend-Game-1", Some(query));
        assert_eq!(services.wanted(None)[0].send_port, Some(1));
        services.update(Kind::Osc, "Pretend-Game-1", Some(announced(9_000)));
        services.update(Kind::Osc, "a-pretend-game", Some(announced(9_001)));
        let order = |preferred| {
            let services = services.wanted(preferred);
            services
                .iter()
                .map(|service| service.send_port)
                .collect::<Vec<_>>()
        };
        assert_eq!(order(None), [Some(9_001), Some(9_000)]);
        assert_eq!(order(Some("Pretend-Game-1")), [Some(9_000), Some(9_001)]);
    }

    #[tokio::test]
    #[ignore = "sends multicast packets; run by hand"]
    async fn finds_and_is_found_over_multicast() {
        let game = ServiceDaemon::new().unwrap();
        let instance = "Pretend-Game-7";
        let service = ServiceInfo::new(
            TEST_SERVICES.osc,
            instance,
            "Pretend-Game-7.local.",
            IpAddr::from(Ipv4Addr::LOCALHOST),
            4_322,
            &[("txtvers", "1")][..],
        );
        game.register(service.unwrap()).unwrap();
        let ours = game.browse(TEST_SERVICES.query).unwrap();
        let mut discovery = Discovery::start(TEST_SERVICES, Some(4_321), Clock::default(), None);
        let target = async {
            loop {
                if let Some(Found::Target {
                    service: Some(service),
                    ..
                }) = discovery.found.recv().await
                {
                    return service;
                }
            }
        };
        let service = timeout(Duration::from_secs(10), target).await.unwrap();
        assert_eq!(
            (service.id.as_str(), service.send_port),
            (instance, Some(4_322))
        );
        let advertised = async {
            loop {
                if let Ok(ServiceEvent::ServiceResolved(service)) = ours.recv_async().await {
                    return service;
                }
            }
        };
        let advertised = timeout(Duration::from_secs(10), advertised).await.unwrap();
        assert_eq!(
            advertised.txt_properties.get_property_val_str("OSC_PORT"),
            Some("4321")
        );
        discovery.stop().await.unwrap();
        let _ = game.shutdown();
    }
}
