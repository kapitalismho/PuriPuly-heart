use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_base::{Failure, FailureCategory};
use puripuly_host::{
    Client, Follow, Handler, Host, HostConfig, HostEvent, Launch, Refusal, Reply, State,
};
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{
    Accepted, ChoicesState, Finished, LiveState, Map, NavigationState, Operation, OperationStatus,
    RefusalCode, Refused,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowExW, GetWindowThreadProcessId, PostMessageW, WM_CLOSE,
};
use windows::core::w;

const ROLE: &str = "PURIPULY_HOST_TRIAL";
const SOON: Duration = Duration::from_secs(10);

unsafe extern "C" {
    fn _write(descriptor: i32, bytes: *const u8, count: u32) -> i32;
}

struct Trial {
    events: mpsc::UnboundedSender<HostEvent>,
}

impl Handler for Trial {
    fn notify(&self, event: HostEvent) {
        let _ = self.events.send(event);
    }

    fn request(&self, method: Method) -> Reply {
        if matches!(&method, Method::Submit { name, .. } if name == "app.stop") {
            let reason = puripuly_host::StopReason::AskedToEnd;
            let _ = self.events.send(HostEvent::StopCore(reason));
        }
        let result = match method {
            Method::Query { name, .. } if name == "large" => Ok(Map::from_iter([(
                "text".to_owned(),
                "x".repeat(1 << 20).into(),
            )])),
            Method::Operation { .. } => Err(RequestError::new("unknown_or_expired_operation", "")),
            _ => Ok(Map::from_iter([("name".to_owned(), method.name().into())])),
        };
        Box::pin(std::future::ready(result))
    }

    fn follow(&self, wanted: Subscription) -> Follow {
        let (sender, receiver) = mpsc::channel(4);
        tokio::spawn(async move {
            let topic = wanted.topics[0].clone();
            let event = Map::from_iter([("topic".to_owned(), topic.into())]);
            let _ = sender.send(event.clone()).await;
            tokio::time::sleep(Duration::from_millis(800)).await;
            let _ = sender.send(event).await;
            sender.closed().await;
        });
        Box::pin(std::future::ready(Ok(receiver)))
    }
}

fn choices() -> ChoicesState {
    let mut fields = BTreeMap::new();
    for number in 0..80 {
        let options: Vec<_> = (0..10)
            .map(|option| {
                json!({
                    "value": format!("option_{option}"),
                    "name": "n".repeat(35),
                    "selectable": true,
                    "available": true,
                })
            })
            .collect();
        fields.insert(
            format!("field_{number}"),
            json!({ "applies": true, "options": options }),
        );
    }
    let state = json!({
        "checked": false,
        "fields": fields,
        "calibration": {
            "anchors": [], "distance": { "minimum": 0.0, "maximum": 1.0 },
            "offset_step": 0.1, "text_scales": [],
        },
        "gpu_discovered": false,
        "recent_languages": ["ko"],
    });
    serde_json::from_value(state).expect("choices as the protocol has them")
}

fn operation(id: String, status: OperationStatus) -> Operation {
    Operation {
        id,
        command: "trial".into(),
        status,
        progress_percent: None,
        code: None,
        message: None,
        field: None,
        needs: None,
        diagnostic_id: None,
    }
}

fn act(state: &State, client: &Client, id: String, name: &str) {
    match name {
        "change" => {
            let mut next = (*state.section::<ChoicesState>().unwrap()).clone();
            next.checked = true;
            let other = next.fields["field_1"].clone();
            let mut changed = json!(other);
            changed["options"][0]["name"] = "new".into();
            next.fields
                .insert("field_7".into(), serde_json::from_value(changed).unwrap());
            state.set(next);
        }
        "noise" => {
            println!("rust noise");
            let noise = b"c noise\n";
            unsafe { _write(1, noise.as_ptr(), noise.len() as u32) };
        }
        "stuff" | "flood" => {
            let (count, size) = if name == "stuff" {
                (40, 20_000)
            } else {
                (600, 10)
            };
            for _ in 0..count {
                client.post(Accepted {
                    id: "x".repeat(size),
                });
            }
        }
        _ => {}
    }
    let operation = operation(id.clone(), OperationStatus::Applied);
    state.put(operation.clone());
    client.post(Finished {
        id,
        operation,
        result: None,
    });
}

async fn drain(
    state: &State,
    heard: &mut mpsc::UnboundedReceiver<HostEvent>,
    unfinished: Vec<(Client, String)>,
    lasts: Duration,
) {
    let refuse = async {
        while let Some(event) = heard.recv().await {
            if let HostEvent::Command { client, command } = event {
                client.post(Refused::new(command.id, RefusalCode::Stopping, None));
            }
        }
    };
    let _ = tokio::time::timeout(lasts, refuse).await;
    for (client, id) in unfinished {
        act(state, &client, id, "");
    }
}

async fn core() -> u8 {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).cloned()
    };
    let config = HostConfig {
        settings: value("--config").map(PathBuf::from),
        attended: arguments.iter().any(|argument| argument == "--attended"),
        attach_only: arguments.iter().any(|argument| argument == "--attach-only"),
        ready_file: value("--ready-file").map(PathBuf::from),
        retained_failures: None,
    };
    let claim = match Host::claim(config).await.unwrap() {
        Launch::Owner(claim) => claim,
        Launch::Relay(relay) => {
            relay.run().await;
            return 0;
        }
        Launch::Refused(Refusal::AlreadyRunning) => return 3,
        Launch::Refused(_) => return 1,
    };
    if arguments.iter().any(|argument| argument == "--unreadable") {
        let failure = Failure::new(
            "settings",
            "load",
            "read_failed",
            FailureCategory::Persistence,
        );
        claim.fail("settings_unreadable", &failure).await;
        return 1;
    }
    let mut helper = Command::new(std::env::current_exe().unwrap())
        .env(ROLE, "sleep")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let state = claim.state();
    let log = claim.log();
    state.set(choices());
    state.set(LiveState {
        own: None,
        peer: None,
        latest: None,
        direct_link: Vec::new(),
        voice_command: None,
    });
    state.set(NavigationState {
        sequence: helper.id().into(),
        section: None,
        provider: None,
    });
    let (events, mut heard) = mpsc::unbounded_channel();
    let host = claim.serve(Arc::new(Trial { events })).await.unwrap();
    let mut unfinished = Vec::new();
    while let Some(event) = heard.recv().await {
        match event {
            HostEvent::StopCore(reason) => {
                log::info!(target: "puripuly_trial", "[Lifecycle] trial_stop reason={reason:?}");
                break;
            }
            HostEvent::StopListening => {
                log::warn!(target: "puripuly_trial", "[Lifecycle] trial_listening_off")
            }
            HostEvent::Left(_) => log::warn!(target: "puripuly_trial", "[Lifecycle] trial_left"),
            HostEvent::Command { client, command } if command.name == "slow" => {
                client.post(Accepted {
                    id: command.id.clone(),
                });
                unfinished.push((client, command.id));
            }
            HostEvent::Command { client, command } => {
                act(&state, &client, command.id, &command.name);
            }
            HostEvent::Joined(_) | HostEvent::FeedsChanged | HostEvent::Cancel { .. } => {}
        }
        log.flush();
    }
    let lasts = value("--closes-for").map_or(0, |lasts| lasts.parse().unwrap());
    host.stop_accepting();
    drain(&state, &mut heard, unfinished, Duration::from_millis(lasts)).await;
    host.finish().await;
    let _ = helper.kill();
    let _ = helper.wait();
    0
}

struct Folder(tempfile::TempDir);

impl Folder {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    fn settings(&self) -> PathBuf {
        self.0.path().join("settings.json")
    }

    fn log(&self) -> String {
        ["", "puripuly-heart"]
            .iter()
            .filter_map(|directory| {
                let path = self.0.path().join(directory).join("puripuly_heart.log");
                std::fs::read_to_string(path).ok()
            })
            .collect()
    }

    fn start(&self, arguments: &[&str]) -> Core {
        let mut process = Command::new(std::env::current_exe().unwrap())
            .args(["--config", self.settings().to_str().unwrap()])
            .args(arguments)
            .env(ROLE, "core")
            .env("LOCALAPPDATA", self.0.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let input = process.stdin.take();
        let output = BufReader::new(process.stdout.take().unwrap());
        Core {
            process,
            input,
            output,
        }
    }

    fn attended(&self) -> Core {
        let mut core = self.start(&["--attended"]);
        assert_eq!(core.read()["state"], "ready");
        core
    }

    fn headless(&self, more: &[&str]) -> Core {
        let ready = self.0.path().join("ready.json");
        let _ = std::fs::remove_file(&ready);
        let core = self.start(&[&["--ready-file", ready.to_str().unwrap()], more].concat());
        until("the ready file", || ready.exists());
        let status: Value = serde_json::from_slice(&std::fs::read(ready).unwrap()).unwrap();
        assert_eq!(status["state"], "ready");
        core
    }

    fn pipe(&self) -> Wire {
        let found = runtime()
            .block_on(puripuly_host::discover(&self.settings()))
            .unwrap();
        Wire::open(&found.expect("a serving core").pipe)
    }
}

struct Core {
    process: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Core {
    fn say(&mut self, message: &Value) {
        writeln!(self.input.as_mut().unwrap(), "{message}").unwrap();
    }

    fn read(&mut self) -> Value {
        read(&mut self.output).expect("a line")
    }

    fn hello(&mut self) -> (Value, Value) {
        self.say(&hello(true));
        (self.read(), self.read())
    }

    fn ends_within(&mut self, patience: Duration) -> i32 {
        let deadline = Instant::now() + patience;
        loop {
            if let Some(status) = self.process.try_wait().unwrap() {
                return status.code().unwrap_or(-1);
            }
            assert!(Instant::now() < deadline, "the core still runs");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn runs(&mut self) -> bool {
        self.process.try_wait().unwrap().is_none()
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

struct Wire(BufReader<std::fs::File>);

impl Wire {
    fn open(pipe: &str) -> Self {
        let mut wire = None;
        until("the pipe", || {
            wire = OpenOptions::new().read(true).write(true).open(pipe).ok();
            wire.is_some()
        });
        Self(BufReader::new(wire.unwrap()))
    }

    fn say(&mut self, message: &Value) {
        writeln!(self.0.get_mut(), "{message}").unwrap();
    }

    fn say_with_a_pause(&mut self, message: &Value) {
        let line = format!("{message}\n");
        let (most, end) = line.split_at(line.len() - 2);
        self.0.get_mut().write_all(most.as_bytes()).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        self.0.get_mut().write_all(end.as_bytes()).unwrap();
    }

    fn read(&mut self) -> Value {
        read(&mut self.0).expect("a line")
    }

    fn ask(&mut self, message: &Value) -> Value {
        self.say(message);
        self.read()
    }

    fn ended(&mut self) -> bool {
        !matches!(self.0.read(&mut [0; 1]), Ok(1..))
    }
}

fn read(lines: &mut impl BufRead) -> Option<Value> {
    let mut line = String::new();
    lines.read_line(&mut line).ok().filter(|count| *count > 0)?;
    Some(serde_json::from_str(&line).unwrap_or_else(|_| panic!("not a message: {line}")))
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + SOON;
    while !done() {
        assert!(Instant::now() < deadline, "no {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn gone(process: &Value) -> bool {
    let id = process.as_u64().unwrap() as u32;
    unsafe {
        let Ok(handle) = OpenProcess(PROCESS_SYNCHRONIZE, false, id) else {
            return true;
        };
        let handle = windows::core::Owned::new(handle);
        WaitForSingleObject(*handle, 0).0 == 0
    }
}

fn hello(attend: bool) -> Value {
    json!({
        "type": "hello", "protocol": 2, "attend": attend,
        "client": { "name": "trial", "version": "1" },
    })
}

fn command(name: &str) -> Value {
    json!({ "type": "command", "id": format!("0123456789abcdef-{name}"), "name": name, "arguments": {} })
}

fn request(method: &str, arguments: Value) -> Value {
    json!({ "protocol": 1, "request_id": "r", "method": method, "arguments": arguments })
}

fn helper(state: &Value) -> Value {
    state["sections"]["navigation"]["sequence"].clone()
}

fn the_window_talks_over_standard_io_and_ends_the_core_by_leaving() {
    let folder = Folder::new();
    let mut core = folder.attended();
    let (welcome, state) = core.hello();
    assert_eq!(
        (&welcome["type"], &state["previous"]),
        (&json!("welcome"), &Value::Null)
    );
    core.say(&command("noise"));
    assert_eq!(
        core.read()["collections"]["operations"]["put"][0]["status"],
        "applied"
    );
    assert_eq!(core.read()["type"], "finished");
    assert!(!gone(&helper(&state)));
    drop(core.input.take());
    let started = Instant::now();
    assert_eq!(core.ends_within(Duration::from_secs(3)), 0);
    println!(
        "    ended {:?} after standard input closed",
        started.elapsed()
    );
    until("end of the helper", || gone(&helper(&state)));
    assert!(folder.log().contains("trial_stop reason=WindowLost"));
}

fn the_dashboard_never_starts_or_outlives_an_attended_session() {
    let folder = Folder::new();
    let args = ["--attended", "--attach-only"];
    let mut missing = folder.start(&args);
    assert_eq!(missing.read()["state"], "failed");
    assert_ne!(missing.ends_within(SOON), 0);

    let mut desktop = folder.attended();
    let (welcome, _) = desktop.hello();
    let mut panel = folder.start(&args);
    assert_eq!(panel.read()["state"], "running");
    panel.say(&hello(false));
    assert_eq!(panel.read()["instance_id"], welcome["instance_id"]);
    assert_eq!(panel.read()["type"], "state");
    let mut lease = folder.start(&args);
    assert_eq!(lease.read()["state"], "running");
    assert_eq!(lease.hello().0["instance_id"], welcome["instance_id"]);
    drop(desktop.input.take());
    panel.say(&json!({"type": "sync"}));
    assert_eq!(panel.read()["type"], "state");
    lease.say(&json!({"type": "bye"}));
    assert_eq!(desktop.ends_within(SOON), 0);
    assert_eq!(panel.ends_within(SOON), 0);
}

fn a_small_change_of_choices_sends_only_the_part() {
    let folder = Folder::new();
    let mut core = folder.attended();
    let (_, full) = core.hello();
    let full_size = full.to_string().len();
    core.say(&command("change"));
    let part = core.read();
    let fields: Vec<_> = part["parts"]["choices"]["fields"]
        .as_object()
        .unwrap()
        .keys()
        .collect();
    assert_eq!(fields, ["field_7"]);
    assert_eq!(part["parts"]["choices"].as_object().unwrap().len(), 2);
    assert!(part["sections"].get("choices").is_none());
    println!(
        "    full {full_size} bytes, then {} bytes",
        part.to_string().len()
    );
    assert!(full_size > 70_000 && part.to_string().len() < 2_000);
    assert_eq!(core.read()["type"], "finished");
    core.say(&json!({ "type": "sync" }));
    let again = core.read();
    assert_eq!(again["previous"], Value::Null);
    assert_eq!(again["sections"]["choices"]["checked"], true);
    assert!(again.get("parts").is_none());
}

fn a_killed_core_takes_its_helper_and_frees_its_settings() {
    let folder = Folder::new();
    let mut core = folder.attended();
    let (_, state) = core.hello();
    let mut held = folder.pipe();
    held.say(&hello(false));
    assert_eq!(held.read()["type"], "welcome");
    core.process.kill().unwrap();
    core.process.wait().unwrap();
    until("end of the helper", || gone(&helper(&state)));
    let next = folder.attended();
    drop((next, held));
}

fn a_second_window_uses_the_running_core() {
    let folder = Folder::new();
    let mut owner = folder.headless(&[]);
    let mut relay = folder.start(&["--attended"]);
    let report = relay.read();
    assert_eq!(report["state"], "running");
    let (welcome, state) = relay.hello();
    assert_eq!(welcome["instance_id"], report["instance_id"]);
    assert!(state["sections"]["choices"].is_object());
    drop(relay.input.take());
    assert_eq!(relay.ends_within(Duration::from_secs(2)), 0);
    until("listening off", || {
        folder.log().contains("trial_listening_off")
    });
    assert!(owner.runs());

    let mut relay = folder.start(&["--attended"]);
    relay.read();
    relay.hello();
    owner.process.kill().unwrap();
    assert_eq!(relay.ends_within(Duration::from_secs(2)), 0);
    assert!(read(&mut relay.output).is_none());
}

fn a_second_core_is_told_who_owns_the_settings() {
    let folder = Folder::new();
    let mut owner = folder.headless(&["--closes-for", "2500"]);
    let mut second = folder.start(&[]);
    assert_eq!(second.ends_within(SOON), 3);
    let mut client = folder.pipe();
    client.say(&hello(false));
    let instance = client.read()["instance_id"].clone();
    client.read();
    assert_eq!(client.ask(&command("slow"))["type"], "accepted");
    let mut newcomers = [folder.pipe(), folder.pipe()];
    let mut follower = folder.pipe();
    follower.ask(&request("subscribe", json!({ "topics": ["logs"] })));
    assert_eq!(follower.read()["event"]["topic"], "logs");

    let answer = folder.pipe().ask(&request(
        "submit",
        json!({ "name": "app.stop", "request_id": "x" }),
    ));
    assert_eq!(answer["result"]["name"], "submit");
    let asked = Instant::now();
    until("end of accepting", || {
        runtime()
            .block_on(puripuly_host::discover(&folder.settings()))
            .unwrap()
            .is_none()
    });
    assert!(
        asked.elapsed() < Duration::from_secs(2),
        "newcomers were accepted during the drain"
    );
    let mut second = folder.start(&["--attended"]);
    assert_eq!(second.read()["reason"], "busy");
    assert_eq!(second.ends_within(SOON), 1);
    assert_eq!(newcomers[0].ask(&hello(true))["code"], "stopping");
    let late = newcomers[1].ask(&request("capabilities", json!({})));
    assert_eq!(late["error"]["code"], "shutting_down");
    let refused = client.ask(&command("change"));
    assert_eq!(
        (&refused["type"], &refused["error"]["code"]),
        (&json!("refused"), &json!("stopping"))
    );
    assert_eq!(refused["id"], command("change")["id"]);
    assert_eq!(follower.read()["event"]["topic"], "logs");
    assert!(owner.runs());
    assert_eq!(client.read()["type"], "state");
    let finished = client.read();
    assert_eq!(
        (&finished["type"], &finished["id"]),
        (&json!("finished"), &command("slow")["id"])
    );
    assert_eq!(
        client.read(),
        json!({ "type": "closing", "reason": "stopping" })
    );
    assert!(client.ended());
    assert_eq!(owner.ends_within(SOON), 0);
    let mut next = folder.attended();
    assert_ne!(next.hello().0["instance_id"], instance);
}

fn instances_are_listed_and_unreadable_settings_reported() {
    let (one, two) = (Folder::new(), Folder::new());
    let cores = [one.headless(&[]), two.headless(&[])];
    let listed = runtime().block_on(puripuly_host::instances()).unwrap();
    let mine: Vec<_> = listed
        .iter()
        .filter(|it| cores.iter().any(|core| core.process.id() == it.pid))
        .collect();
    assert_eq!(mine.len(), 2);
    drop(cores);
    let mut broken = one.start(&["--attended", "--unreadable"]);
    let report = broken.read();
    assert_eq!(
        (&report["state"], &report["reason"]),
        (&json!("failed"), &json!("settings_unreadable"))
    );
    assert_eq!(broken.ends_within(SOON), 1);
    assert!(
        one.log()
            .contains(report["diagnostic_id"].as_str().unwrap())
    );
}

fn requests_and_limits_answer_as_before() {
    let folder = Folder::new();
    let core = folder.headless(&[]);
    let code = |answer: Value| {
        answer["error"]["code"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };
    assert_eq!(
        code(folder.pipe().ask(&json!({ "protocol": 9 }))),
        "unsupported_protocol"
    );
    assert_eq!(code(folder.pipe().ask(&json!([]))), "malformed_request");
    let stale = json!({ "protocol": 1, "instance_id": "x", "method": "capabilities" });
    assert_eq!(code(folder.pipe().ask(&stale)), "stale_instance");
    let lost = request("operation", json!({ "operation_id": "x" }));
    assert_eq!(
        code(folder.pipe().ask(&lost)),
        "unknown_or_expired_operation"
    );
    let large = request("query", json!({ "name": "large" }));
    assert_eq!(code(folder.pipe().ask(&large)), "response_too_large");
    let long = request("query", json!({ "name": "x".repeat(65 * 1024) }));
    assert_eq!(code(folder.pipe().ask(&long)), "request_too_large");
    let mut slow = folder.pipe();
    slow.say_with_a_pause(&long);
    assert_eq!(code(slow.read()), "request_too_large");
    let mut follower = folder.pipe();
    let topics = follower.ask(&request("subscribe", json!({ "topics": ["logs"] })));
    assert_eq!(topics["result"], json!({ "subscribed": ["logs"] }));
    assert_eq!(follower.read()["event"]["topic"], "logs");

    let mut old = hello(false);
    old["protocol"] = 1.into();
    let answer = folder.pipe().ask(&old);
    assert_eq!(
        (&answer["code"], &answer["values"]["supported"]),
        (&json!("incompatible_protocol"), &json!([2]))
    );
    let mut client = folder.pipe();
    client.say(&hello(false));
    client.read();
    client.read();
    assert_eq!(
        client.ask(&json!({ "type": "nonsense" }))["code"],
        "invalid_message"
    );
    let id = "0123456789abcdef";
    let wrong = client.ask(&json!({ "type": "cancel", "id": id, "more": 1 }));
    assert_eq!(
        (&wrong["type"], &wrong["id"]),
        (&json!("refused"), &json!(id))
    );
    client.say_with_a_pause(&json!({ "type": "x".repeat(1024 * 1024) }));
    assert_eq!(client.read()["code"], "message_too_large");
    assert_eq!(client.read()["reason"], "protocol_error");
    drop(core);
}

fn private_feeds_need_a_wish_and_slow_clients_are_cut_off() {
    let folder = Folder::new();
    let mut core = folder.headless(&[]);
    let live = |state: &Value| state["sections"].get("live").is_some();
    let mut client = folder.pipe();
    client.say(&hello(false));
    client.read();
    assert!(!live(&client.read()));
    assert!(live(
        &client.ask(&json!({ "type": "watch", "feeds": ["conversation"] }))
    ));
    client.say(&json!({ "type": "watch", "feeds": [] }));
    assert!(!live(&client.ask(&json!({ "type": "sync" }))));
    client.say(&json!({ "type": "bye" }));
    until("goodbye", || folder.log().contains("trial_left"));

    let left = || folder.log().matches("trial_left").count();
    let stuck = |commands: &[&str], gone: usize| {
        let mut slow = folder.pipe();
        slow.say(&hello(true));
        slow.read();
        slow.read();
        let started = Instant::now();
        for name in commands {
            slow.say(&command(name));
            std::thread::sleep(Duration::from_millis(200));
        }
        until("cut", || left() == gone);
        started.elapsed()
    };
    let waited = stuck(&["stuff"], 2);
    let overflowed = stuck(&["stuff", "flood"], 3);
    println!("    cut after {waited:?} without reading, after {overflowed:?} with 600 waiting");
    assert!(waited >= Duration::from_secs(4) && overflowed < Duration::from_secs(3));
    until("listening off", || {
        folder.log().contains("trial_listening_off")
    });
    assert!(core.runs());
}

fn window_of(process: u32) -> Option<HWND> {
    let mut last = None;
    loop {
        let class = w!("PuriPulyHeartCore");
        let found = unsafe { FindWindowExW(None, last, class, None) }.ok()?;
        let mut owner = 0;
        unsafe { GetWindowThreadProcessId(found, Some(&mut owner)) };
        if owner == process {
            return Some(found);
        }
        last = Some(found);
    }
}

fn windows_asks_through_the_hidden_window() {
    let folder = Folder::new();
    let close = |core: &Core| {
        let mut window = None;
        until("a hidden window", || {
            window = window_of(core.process.id());
            window.is_some()
        });
        unsafe { PostMessageW(window, WM_CLOSE, WPARAM(0), LPARAM(0)) }.unwrap();
    };
    let mut core = folder.headless(&[]);
    let mut client = folder.pipe();
    client.say(&hello(false));
    client.read();
    client.read();
    close(&core);
    assert_eq!(
        client.read(),
        json!({ "type": "closing", "reason": "stopping" })
    );
    assert!(client.ended());
    assert_eq!(core.ends_within(SOON), 0);

    let mut core = folder.attended();
    core.hello();
    close(&core);
    std::thread::sleep(Duration::from_millis(300));
    assert!(core.runs());
    core.say(&json!({ "type": "bye" }));
    assert_eq!(core.ends_within(SOON), 0);
}

fn main() -> ExitCode {
    match std::env::var(ROLE).as_deref() {
        Ok("core") => {
            let code = runtime().block_on(core());
            std::process::exit(code.into());
        }
        Ok(_) => {
            std::thread::sleep(Duration::from_secs(120));
            return ExitCode::SUCCESS;
        }
        Err(_) => {}
    }
    let wanted = std::env::args()
        .skip(1)
        .find(|argument| !argument.starts_with('-'));
    let tests: [(&str, fn()); 10] = [
        (
            "dashboard",
            the_dashboard_never_starts_or_outlives_an_attended_session,
        ),
        (
            "standard_io",
            the_window_talks_over_standard_io_and_ends_the_core_by_leaving,
        ),
        ("parts", a_small_change_of_choices_sends_only_the_part),
        (
            "killed_core",
            a_killed_core_takes_its_helper_and_frees_its_settings,
        ),
        ("relay", a_second_window_uses_the_running_core),
        ("second_core", a_second_core_is_told_who_owns_the_settings),
        (
            "instances",
            instances_are_listed_and_unreadable_settings_reported,
        ),
        ("limits", requests_and_limits_answer_as_before),
        (
            "slow_client",
            private_feeds_need_a_wish_and_slow_clients_are_cut_off,
        ),
        ("hidden_window", windows_asks_through_the_hidden_window),
    ];
    let (mut passed, mut failed) = (0, 0);
    for (name, test) in tests {
        if wanted
            .as_ref()
            .is_some_and(|wanted| !name.contains(wanted.as_str()))
        {
            continue;
        }
        let ok = std::panic::catch_unwind(test).is_ok();
        println!("test {name} ... {}", if ok { "ok" } else { "FAILED" });
        passed += usize::from(ok);
        failed += usize::from(!ok);
    }
    let result = if failed == 0 { "ok" } else { "FAILED" };
    println!("test result: {result}. {passed} passed; {failed} failed");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
