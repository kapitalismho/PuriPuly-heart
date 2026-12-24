use std::io::{BufRead, BufReader, Write};
use std::net::UdpSocket;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use peeroxide::{SwarmConfig, SwarmHandle};
use puripuly_base::speech::{
    Boundary, Outcome, Recognized, Recognizer, SegmentId, SourceLanguage, SpeechId, Transcript,
};
use puripuly_base::{Channel, Clock, Room, Time};
use puripuly_link::{
    Addresses, Link, Listening, Original, Program, Report, Route, Setup, addresses, start,
};
use serde_json::Value;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::time::{Instant, timeout};

use crate::router::{NODES, Router};

pub const PATIENCE: Duration = Duration::from_secs(40);

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

pub struct Network {
    pub port: u16,
    _nodes: Vec<SwarmHandle>,
    node: Option<Child>,
}

impl Drop for Network {
    fn drop(&mut self) {
        if let Some(node) = &mut self.node {
            let _ = node.kill();
            let _ = node.wait();
        }
    }
}

impl Network {
    pub async fn ours() -> Self {
        let free = UdpSocket::bind("127.0.0.1:0").expect("a free port");
        let port = free.local_addr().expect("a bound port").port();
        drop(free);
        let mut nodes = Vec::new();
        for index in 0..3 {
            let mut config = SwarmConfig::default();
            config.dht.dht.host = "127.0.0.1".to_owned();
            config.dht.dht.firewalled = false;
            config.dht.dht.ephemeral = Some(false);
            config.dht.dht.public_host = Some("127.0.0.1".to_owned());
            if index == 0 {
                config.dht.dht.port = port;
            } else {
                config.dht.dht.bootstrap = vec![format!("127.0.0.1:{port}")];
            }
            let (_, node, _) = peeroxide::spawn(config).await.expect("a private node");
            nodes.push(node);
        }
        Self {
            port,
            _nodes: nodes,
            node: None,
        }
    }

    pub async fn behind(router: &Router) -> Self {
        let mut ports = Vec::new();
        let mut nodes = Vec::new();
        for _ in 0..4 {
            let port = router.add_node().await;
            let mut config = SwarmConfig::default();
            config.dht.dht.host = NODES.to_string();
            config.dht.dht.port = port;
            config.dht.dht.firewalled = false;
            config.dht.dht.ephemeral = Some(false);
            config.dht.dht.public_host = Some("127.0.0.1".to_owned());
            config.dht.dht.bootstrap = ports
                .first()
                .map(|first| format!("127.0.0.1:{first}"))
                .into_iter()
                .collect();
            let (_, node, _) = peeroxide::spawn(config).await.expect("a private node");
            nodes.push(node);
            ports.push(port);
        }
        Self {
            port: ports[0],
            _nodes: nodes,
            node: None,
        }
    }

    pub fn ours_program(&self) -> Program {
        self.program(env!("CARGO_BIN_EXE_carry-direct-link").to_owned())
    }

    fn program(&self, path: String) -> Program {
        let bootstrap = format!("127.0.0.1:{}", self.port);
        Program::Other(vec![path, "--bootstrap".to_owned(), bootstrap])
    }

    pub fn of_node() -> Self {
        let mut words = node_words("bootstrap", 0);
        let mut node = Command::new(words.remove(0))
            .args(words)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("node");
        let mut line = String::new();
        BufReader::new(node.stdout.take().expect("piped"))
            .read_line(&mut line)
            .expect("the port");
        Self {
            port: line.trim().parse().expect("the port"),
            _nodes: Vec::new(),
            node: Some(node),
        }
    }

    pub fn node_program(&self) -> Program {
        Program::Other(node_words("helper", self.port))
    }
}

#[cfg(windows)]
pub struct Copied(PathBuf);

#[cfg(windows)]
impl Copied {
    pub fn missing(what: &str) -> Self {
        let name = format!("carry-direct-link-{what}-{}.exe", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    pub fn put(&self) {
        std::fs::copy(env!("CARGO_BIN_EXE_carry-direct-link"), &self.0).expect("a copy");
    }

    pub fn program(&self, network: &Network) -> Program {
        network.program(self.0.to_string_lossy().into_owned())
    }

    pub fn kill(&self) {
        let name = self.0.file_name().expect("a name");
        let mut kill = Command::new("taskkill");
        let killed = kill.args(["/F", "/IM"]).arg(name).output();
        assert!(killed.expect("taskkill").status.success());
    }
}

#[cfg(windows)]
impl Drop for Copied {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn node_words(mode: &str, port: u16) -> Vec<String> {
    let root = repository().canonicalize().expect("the repository");
    let path = |name: &str| {
        let path = root.join(name).to_string_lossy().into_owned();
        path.trim_start_matches(r"\\?\").to_owned()
    };
    let node = std::env::var("PURIPULY_NODE").expect("PURIPULY_NODE names node.exe");
    let audit = std::env::temp_dir().join("puripuly-link-audit");
    vec![
        node,
        path("tests/integration/private_p2p.cjs"),
        mode.to_owned(),
        path("native/p2p"),
        path("native/p2p/helper.cjs"),
        audit.to_string_lossy().into_owned(),
        port.to_string(),
    ]
}

pub struct Person {
    pub name: Arc<str>,
    pub link: Link,
    pub clock: Clock,
    pub reports: UnboundedReceiver<Report>,
    segments: u64,
}

pub fn room(instance: &str, own: &str, members: &[&str]) -> Arc<Room> {
    Arc::new(Room {
        instance: instance.into(),
        members: members.iter().map(|name| Arc::from(*name)).collect(),
        own: Some(own.into()),
        eligible: true,
        names: members
            .iter()
            .map(|name| (Arc::from(*name), Arc::from(&name[4..])))
            .collect(),
    })
}

impl Person {
    pub async fn new(name: &str, program: Program) -> Self {
        Self::at(name, program, addresses).await
    }

    pub async fn at(name: &str, program: Program, addresses: fn() -> Option<Addresses>) -> Self {
        let clock = Clock::default();
        let (link, reports) = start(Setup {
            clock,
            program,
            addresses,
        });
        link.talk(Some("deepgram".into()));
        link.listening(Listening {
            wanted: true,
            running: true,
            ..Listening::default()
        });
        Self {
            name: name.into(),
            link,
            clock,
            reports,
            segments: 0,
        }
    }

    pub fn enters(&self, instance: &str, members: &[&str]) {
        self.link
            .room(Some(room(instance, &self.name, members)), true);
    }

    pub async fn until(&self, what: &str, holds: impl Fn(&puripuly_link::Status) -> bool) {
        let mut status = self.link.watch();
        let held = timeout(PATIENCE, status.wait_for(|status| holds(status))).await;
        let shown = held.map(|held| held.map(|_| ()));
        assert!(
            matches!(shown, Ok(Ok(()))),
            "{}: {what}: {:?}",
            self.name,
            self.link.status()
        );
    }

    pub async fn direct(&self) {
        self.until("shares directly", |status| {
            status.route == Route::Direct && status.outgoing_ready
        })
        .await;
    }

    pub fn says(&mut self, text: &str) {
        self.segments += 1;
        let segment = SegmentId {
            channel: Channel::Own,
            number: self.segments,
        };
        let recognizer = Arc::new(Recognizer {
            provider: "deepgram".into(),
            revision: 1,
            source: SourceLanguage::Fixed("en".into()),
        });
        let now = self.clock.now();
        let at = Time(now.0 + 1);
        self.link.recognized(Recognized::Began {
            segment,
            heard_from: now,
            at: now,
            onset: true,
            recognizer: recognizer.clone(),
        });
        self.link.recognized(Recognized::Ended {
            segment,
            at,
            boundary: Boundary::Silence,
            silence_ms: 0,
            unfinished: false,
            length_ms: 1,
        });
        self.link.recognized(Recognized::Closed {
            speech: SpeechId::Segment(segment),
            recognizer,
            outcome: Outcome::Final(Transcript {
                text: text.into(),
                ..Transcript::default()
            }),
            joined: Vec::new(),
            voiced_to: Some(at),
            at,
        });
    }

    pub async fn hears(&mut self, within: Duration) -> Option<Arc<Original>> {
        let until = Instant::now() + within;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            match timeout(left, self.reports.recv()).await {
                Ok(Some(Report::Original(original))) => return Some(original),
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => return None,
            }
        }
    }
}

pub struct Python {
    child: Child,
    said: std::process::ChildStdin,
    lines: UnboundedReceiver<Value>,
    pub direct: bool,
}

impl Drop for Python {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Python {
    pub fn new(own: &str, network: &Network) -> Self {
        let root = repository();
        let python = std::env::var("PURIPULY_PYTHON").expect("PURIPULY_PYTHON names python.exe");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/real/python_member.py");
        let helper = serde_json::to_string(&node_words("helper", network.port)).expect("words");
        let mut child = Command::new(python)
            .arg(script)
            .args([own, &helper])
            .env("PYTHONPATH", root.join("src"))
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("python");
        let said = child.stdin.take().expect("piped");
        let output = BufReader::new(child.stdout.take().expect("piped"));
        let (sender, lines) = unbounded_channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                let _ = sender.send(serde_json::from_str(&line).expect("JSON"));
            }
        });
        Self {
            child,
            said,
            lines,
            direct: false,
        }
    }

    pub fn tell(&mut self, words: &Value) {
        writeln!(self.said, "{words}").expect("python listens");
    }

    async fn next(&mut self, within: Duration) -> Option<Value> {
        let line = timeout(within, self.lines.recv()).await.ok().flatten()?;
        if line[0] == "direct" {
            self.direct = line[1] == true;
        }
        Some(line)
    }

    pub async fn until_direct(&mut self, direct: bool) {
        while self.direct != direct {
            self.next(PATIENCE).await.expect("the route changes");
        }
    }

    pub async fn hears(&mut self, within: Duration) -> Option<String> {
        loop {
            let line = self.next(within).await?;
            if line[0] == "heard" {
                return line[1].as_str().map(str::to_owned);
            }
        }
    }
}
