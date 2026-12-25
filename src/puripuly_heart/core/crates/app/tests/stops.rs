use std::net::UdpSocket;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use puripuly_settings::{OscMode, OverlayTarget, Settings, SttProvider};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const SOON: Duration = Duration::from_secs(3);

struct Core {
    child: Child,
    pipe: String,
    asked: u32,
    vrchat: UdpSocket,
    _folder: tempfile::TempDir,
}

impl Drop for Core {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Order(String);

impl Core {
    async fn with_a_stuck_microphone() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let settings_path = folder.path().join("settings.json");
        let mut settings = Settings::default();
        settings.intent.stt.provider = SttProvider::CustomOffline;
        settings.intent.peer_stt.provider = SttProvider::CustomOffline;
        settings.intent.stt.custom.endpoint = "http://127.0.0.1:9/v1".to_owned();
        settings.intent.stt.custom.model = "stand-in".to_owned();
        settings.intent.overlay.target = OverlayTarget::Desktop;
        let [vrchat, ours] = [(); 2].map(|()| UdpSocket::bind("127.0.0.1:0").unwrap());
        let [vrchat_port, our_port] =
            [&vrchat, &ours].map(|socket| socket.local_addr().unwrap().port());
        drop(ours);
        settings.intent.osc.connection_mode = OscMode::Manual;
        settings.intent.osc.port = vrchat_port;
        settings.intent.osc.send_port = vrchat_port;
        settings.intent.osc.receive_port = our_port;
        puripuly_settings::save(&settings_path, &settings).unwrap();
        let keys = std::env::vars().map(|(name, _)| name);
        let sound = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../../protocol/values/speech/sentence-en.wav");
        let mut command = Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartCore"));
        for key in keys.filter(|name| name.ends_with("_API_KEY")) {
            command.env_remove(key);
        }
        let child = command
            .arg("run-headless")
            .arg("--config")
            .arg(&settings_path)
            .env("LOCALAPPDATA", folder.path())
            .env("APPDATA", folder.path())
            .env("USERPROFILE", folder.path())
            .env("PURIPULY_STAND_IN_MICROPHONE", &sound)
            .env("PURIPULY_STAND_IN_MICROPHONE_SCRIPT", "0-60 stuck")
            .env("PURIPULY_STAND_IN_LOOPBACK", &sound)
            .env("PURIPULY_STAND_IN_RENDERER", "[]")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let began = Instant::now();
        let pipe = loop {
            if let Ok(Some(found)) = puripuly_host::discover(&settings_path).await {
                break found.pipe;
            }
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "the core never came"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        Self {
            child,
            pipe,
            asked: 0,
            vrchat,
            _folder: folder,
        }
    }

    async fn ask(&self, method: &str, arguments: Value) -> Value {
        let mut pipe = loop {
            match puripuly_host::open(&self.pipe) {
                Ok(pipe) => break BufReader::new(pipe),
                Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        };
        let request =
            json!({ "protocol": 1, "request_id": "r", "method": method, "arguments": arguments });
        let line = format!("{request}\n");
        pipe.get_mut().write_all(line.as_bytes()).await.unwrap();
        let mut answer = String::new();
        pipe.read_line(&mut answer).await.unwrap();
        serde_json::from_str::<Value>(&answer).unwrap()["result"].clone()
    }

    async fn order(&mut self, name: &str, values: Value) -> Order {
        self.asked += 1;
        let id = format!("order-{}", self.asked);
        let asked = json!({ "name": name, "values": values, "request_id": id });
        let accepted = self.ask("submit", asked).await;
        let operation = accepted["operation_id"].as_str();
        Order(operation.expect("the order was refused").to_owned())
    }

    async fn switch(&mut self, channel: &str, on: bool) -> Order {
        let mut values = json!({ "channel": channel, "enabled": on });
        if channel == "peer" && on {
            values["accept_terms"] = true.into();
        }
        self.order("capture.set", values).await
    }

    async fn soon(&self, order: &Order, what: &str) -> Value {
        let wait = json!({ "operation_id": order.0, "timeout": 60 });
        let ended = tokio::time::timeout(SOON, self.ask("wait", wait)).await;
        let ended = ended.unwrap_or_else(|_| panic!("{what} waits for a microphone nobody wants"));
        ended["status"].clone()
    }

    fn vrchat_hears(&self, address: &str) {
        self.vrchat.set_read_timeout(Some(SOON)).unwrap();
        let mut packet = [0; 2048];
        loop {
            let length = self.vrchat.recv(&mut packet).expect("VRChat heard nothing");
            if packet[..length].starts_with(address.as_bytes()) {
                return;
            }
        }
    }

    async fn state(&self, channel: &str) -> Value {
        let asked = json!({ "name": "capture.channels", "values": {} });
        let channels = self.ask("query", asked).await;
        channels["channels"][channel]["capture"]["state"].clone()
    }

    async fn until(&self, channel: &str, state: &str) {
        let began = Instant::now();
        while self.state(channel).await != state {
            assert!(began.elapsed() < SOON, "{channel} never was {state}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn talk_stops_while_a_change_of_settings_is_under_way() {
    let mut core = Core::with_a_stuck_microphone().await;
    let on = core.switch("self", true).await;
    core.until("self", "starting").await;
    let changes = json!({ "changes": { "stt.custom.model": "another" } });
    let change = core.order("settings.apply", changes).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let off = core.switch("self", false).await;
    assert_eq!(core.soon(&off, "the stop").await, "applied");
    assert_eq!(core.soon(&on, "the start").await, "cancelled");
    assert_eq!(core.soon(&change, "the change").await, "applied");
    assert_eq!(core.state("self").await, "stopped");
}

#[tokio::test(flavor = "multi_thread")]
async fn talk_stops_while_listen_starts() {
    let mut core = Core::with_a_stuck_microphone().await;
    let on = core.switch("self", true).await;
    core.until("self", "starting").await;
    let listen = core.switch("peer", true).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let off = core.switch("self", false).await;
    assert_eq!(core.soon(&off, "the stop").await, "applied");
    assert_eq!(core.soon(&on, "the start").await, "cancelled");
    assert_eq!(core.soon(&listen, "listen").await, "applied");
    assert_eq!(core.state("self").await, "stopped");
    assert_eq!(core.state("peer").await, "running");
    core.vrchat_hears("/chatbox/input");
}
