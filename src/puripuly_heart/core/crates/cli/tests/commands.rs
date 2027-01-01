use std::ffi::OsString;
use std::io::Write;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{env, fs, io, thread};

use puripuly_cli::{Environment, Instance, Running};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::{
    ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions,
};
use uuid::Uuid;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Globalization::GetACP;
use windows::Win32::System::Console::{
    CTRL_C_EVENT, GenerateConsoleCtrlEvent, INPUT_RECORD, INPUT_RECORD_0, KEY_EVENT,
    KEY_EVENT_RECORD, KEY_EVENT_RECORD_0, STD_INPUT_HANDLE, SetConsoleCtrlHandler, SetStdHandle,
    WriteConsoleInputW,
};

const VALUES: &str = include_str!("../../../../../../protocol/values/cli/commands.json");
const KEYS: &str = "PURIPULY_STAND_IN_KEYS";
const INTERRUPT: &str = "PURIPULY_STAND_IN_INTERRUPT";
const FROM_CORE: &str = "core";
const OWN_CONSOLE: u32 = 0x0800_0000;
const CORE_EXIT: i32 = -1_073_740_791;

fn main() -> ExitCode {
    let mut arguments = env::args_os().skip(1);
    match arguments.next().as_ref().and_then(|first| first.to_str()) {
        Some("cli") => {
            simulate_keyboard();
            std::process::exit(puripuly_cli::run(arguments, StandIn));
        }
        Some("run-headless") => stand_in_core(&arguments.collect::<Vec<_>>()),
        _ => return all(),
    }
    ExitCode::SUCCESS
}

fn all() -> ExitCode {
    let tests: [(&str, fn()); 6] = [
        ("same_as_python", same_as_python),
        ("system_code_page", system_code_page),
        ("background_core", background_core),
        ("foreground_core", foreground_core),
        ("failed_starts", failed_starts),
        ("keyboard", keyboard),
    ];
    let mut failed = 0;
    for (name, test) in tests {
        let passed = std::panic::catch_unwind(test).is_ok();
        println!("test {name} ... {}", if passed { "ok" } else { "FAILED" });
        failed += usize::from(!passed);
    }
    let passed = tests.len() - failed;
    let result = if failed == 0 { "ok" } else { "FAILED" };
    println!("test result: {result}. {passed} passed; {failed} failed");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

struct StandIn;

fn instance_file(settings: &Path) -> PathBuf {
    settings.with_extension("instance")
}

fn publish(settings: &Path, pipe: &str, instance_id: &str) {
    let text = json!({ "pipe": pipe, "instance_id": instance_id }).to_string();
    fs::write(instance_file(settings), text).unwrap();
}

impl Environment for StandIn {
    async fn discover(&self, settings: &Path) -> io::Result<Option<Instance>> {
        let Ok(text) = fs::read_to_string(instance_file(settings)) else {
            return Ok(None);
        };
        let value: Value = serde_json::from_str(&text)?;
        let text = |name: &str| value[name].as_str().unwrap().to_owned();
        Ok(Some(Instance {
            pipe: text("pipe"),
            instance_id: text("instance_id"),
        }))
    }

    async fn list(&self) -> io::Result<Vec<Running>> {
        let values: Value = serde_json::from_str(VALUES)?;
        Ok(vec![Running {
            settings_path: "c:\\설정\\settings.json".to_owned(),
            instance_id: values["instance_id"].as_str().unwrap().to_owned(),
        }])
    }

    fn connect(&self, pipe: &str) -> io::Result<NamedPipeClient> {
        ClientOptions::new().open(pipe)
    }

    fn core_program(&self) -> PathBuf {
        env::current_exe().unwrap()
    }

    fn end_children_with_this_process(&self) -> io::Result<()> {
        Ok(())
    }

    fn pass_close_requests_to(self, _: u32) -> io::Result<impl Sized> {
        Ok(())
    }
}

fn command(settings: &Path, arguments: &[String]) -> Command {
    let mut command = Command::new(env::current_exe().unwrap());
    command
        .args(["cli", "--config"])
        .arg(settings)
        .args(arguments)
        .stdin(Stdio::null());
    command
}

fn words(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_owned).collect()
}

fn lines(bytes: &[u8]) -> Vec<String> {
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn same_as_python() {
    let values: Value = serde_json::from_str(VALUES).unwrap();
    let cases = values["cases"].as_array().unwrap();
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                while let Some(case) = cases.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let differences = compare(case, &values);
                    if !differences.is_empty() {
                        let args = &case["args"];
                        failures
                            .lock()
                            .unwrap()
                            .push(format!("{args}\n  {}", differences.join("\n  ")));
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().unwrap();
    assert!(cases.len() > 200);
    assert!(
        failures.is_empty(),
        "{} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!("    {} command lines", cases.len());
}

fn compare(case: &Value, values: &Value) -> Vec<String> {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().canonicalize().unwrap();
    let root = root
        .to_str()
        .unwrap()
        .trim_start_matches(r"\\?\")
        .to_owned();
    let settings = Path::new(&root).join("settings.json");
    for (name, text) in values["files"].as_object().unwrap() {
        fs::write(Path::new(&root).join(name), text.as_str().unwrap()).unwrap();
    }
    let own_id = std::process::id();
    let concrete = |value: &Value| {
        let text = value.to_string().replace("\"{pid}\"", &own_id.to_string());
        serde_json::from_str::<Value>(&text).unwrap()
    };
    let replies = case["replies"]
        .as_array()
        .unwrap()
        .iter()
        .map(concrete)
        .collect();
    let instance_id = values["instance_id"].as_str().unwrap();
    let host = ScriptedHost::start(instance_id, replies);
    if case.get("instance") != Some(&json!(false)) {
        publish(&settings, &host.pipe, instance_id);
    }
    let arguments: Vec<String> = case["args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|argument| argument.as_str().unwrap().replace("{dir}", &root))
        .collect();
    let stdin = case
        .get("stdin")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let output = run_with_input(command(&settings, &arguments), stdin.as_bytes());
    let requests = host.finish();

    let mut differences = Vec::new();
    let mut expect = |what: &str, actual: Value, expected: Value| {
        if actual != expected {
            differences.push(format!("{what}: {actual}\n    Python: {expected}"));
        }
    };
    expect("exit", json!(output.status.code()), case["exit"].clone());
    if let Some(shows) = case.get("shows") {
        let shown = match (output.stdout.is_empty(), output.stderr.is_empty()) {
            (false, true) => "help",
            (true, false) => "usage",
            _ => "neither",
        };
        expect("shows", json!(shown), shows.clone());
        expect("requests", json!(requests), json!([]));
        return differences;
    }
    let escaped = Value::from(root.as_str()).to_string();
    let neutral = |text: String| {
        let text = text.replace(escaped.trim_matches('"'), "{dir}").replace(
            &format!("\"host_pid\": {own_id}"),
            "\"host_pid\": \"{pid}\"",
        );
        without_request_ids(&text)
    };
    let actual: Vec<Value> = requests
        .iter()
        .map(|request| comparable(serde_json::from_str(&neutral(request.to_string())).unwrap()))
        .collect();
    let expected: Vec<Value> = case["requests"]
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .map(comparable)
        .collect();
    expect("requests", json!(actual), json!(expected));
    let stdout: Vec<String> = lines(&output.stdout).into_iter().map(neutral).collect();
    expect("stdout", json!(stdout), case["stdout"].clone());
    let stderr: Vec<String> = lines(&output.stderr);
    let merged = |line: &str| {
        line.replace(
            "Invalid control response version",
            "Invalid control response",
        )
        .replace(
            "Control result must be an object",
            "Invalid control response",
        )
        .replace(
            "Control instance changed; rediscover it",
            "Control instance changed",
        )
    };
    let python: Vec<String> = case["stderr"]
        .as_array()
        .unwrap()
        .iter()
        .map(|line| merged(line.as_str().unwrap()))
        .collect();
    expect(
        "stderr",
        json!(stderr.iter().map(|line| merged(line)).collect::<Vec<_>>()),
        json!(python),
    );
    differences
}

fn comparable(mut request: Value) -> Value {
    if let Some(arguments) = request["arguments"].as_object_mut() {
        arguments.retain(|name, value| {
            !value.is_null() && (*value != json!(false) || !name.starts_with("include_"))
        });
        if let Some(timeout) = arguments.get_mut("timeout") {
            *timeout = json!(timeout.as_f64());
        }
    }
    request
}

fn without_request_ids(text: &str) -> String {
    let mut output = String::new();
    let mut word = String::new();
    let settle = |word: &mut String, output: &mut String| {
        let id = word.len() == 32 && word.bytes().all(|byte| byte.is_ascii_hexdigit());
        output.push_str(if id { "{request}" } else { word });
        word.clear();
    };
    for character in text.chars() {
        if character.is_alphanumeric() {
            word.push(character);
        } else {
            settle(&mut word, &mut output);
            output.push(character);
        }
    }
    settle(&mut word, &mut output);
    output
}

fn run_with_input(mut command: Command, input: &[u8]) -> Output {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(input);
    child.wait_with_output().unwrap()
}

struct ScriptedHost {
    pipe: String,
    requests: Arc<Mutex<Vec<Value>>>,
    remaining: Arc<Mutex<Vec<Value>>>,
    runtime: tokio::runtime::Runtime,
}

impl ScriptedHost {
    fn start(instance_id: &str, mut replies: Vec<Value>) -> Self {
        replies.reverse();
        let pipe = format!(r"\\.\pipe\puripuly-cli-test-{}", Uuid::new_v4());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let remaining = Arc::new(Mutex::new(replies));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let _entered = runtime.enter();
        let mut server = ServerOptions::new()
            .first_pipe_instance(true)
            .create(&pipe)
            .unwrap();
        let (name, seen, left) = (pipe.clone(), requests.clone(), remaining.clone());
        let instance_id = instance_id.to_owned();
        runtime.spawn(async move {
            loop {
                server.connect().await.unwrap();
                let connected = server;
                server = ServerOptions::new().create(&name).unwrap();
                let _ = answer(connected, &instance_id, &seen, &left).await;
            }
        });
        drop(_entered);
        Self {
            pipe,
            requests,
            remaining,
            runtime,
        }
    }

    fn finish(self) -> Vec<Value> {
        self.runtime.shutdown_background();
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

async fn answer(
    pipe: NamedPipeServer,
    instance_id: &str,
    requests: &Mutex<Vec<Value>>,
    replies: &Mutex<Vec<Value>>,
) -> io::Result<()> {
    let mut pipe = BufReader::new(pipe);
    let mut line = String::new();
    if pipe.read_line(&mut line).await? == 0 {
        return Ok(());
    }
    let request: Value = serde_json::from_str(&line)?;
    assert_eq!(request["protocol"], 1);
    assert_eq!(request["instance_id"], instance_id);
    requests
        .lock()
        .unwrap()
        .push(json!({ "method": request["method"], "arguments": request["arguments"] }));
    let Some(Value::Object(mut reply)) = replies.lock().unwrap().pop() else {
        return Ok(());
    };
    if let Some(raw) = reply.get("raw") {
        return pipe.write_all(raw.as_str().unwrap().as_bytes()).await;
    }
    let mut envelope = Map::new();
    for (name, value) in [
        ("protocol", json!(1)),
        ("instance_id", json!(instance_id)),
        ("request_id", request["request_id"].clone()),
    ] {
        envelope.insert(name.to_owned(), reply.remove(name).unwrap_or(value));
    }
    let then = reply.remove("then");
    let events = reply.remove("events");
    let events = events.iter().flat_map(|events| events.as_array().unwrap());
    let bodies = events
        .map(|event| ("event".to_owned(), event.clone()))
        .chain(reply);
    for (name, value) in bodies {
        let mut message = envelope.clone();
        message.insert(name, value);
        pipe.write_all(format!("{}\n", Value::Object(message)).as_bytes())
            .await?;
    }
    if then == Some(json!("silence")) {
        let _ = pipe.read_u8().await;
    }
    Ok(())
}

fn stand_in_core(arguments: &[OsString]) {
    if arguments[0] == "--attach-console" {
        stand_in_foreground_core(&arguments[1..]);
    }
    assert_eq!(
        (&*arguments[0], &*arguments[2]),
        ("--config".as_ref(), "--ready-file".as_ref())
    );
    let settings = PathBuf::from(&arguments[1]);
    let report = |status: Value| {
        let pending = PathBuf::from(&arguments[3]).with_extension("tmp");
        fs::write(&pending, status.to_string()).unwrap();
        fs::rename(&pending, &arguments[3]).unwrap();
    };
    match fs::read_to_string(&settings).unwrap().as_str() {
        "exits" => std::process::exit(9),
        "fails" => return report(json!({ "state": "failed", "reason": "SettingsDamaged" })),
        "hangs" => return thread::sleep(Duration::from_secs(2)),
        "lies" => return report(json!({ "state": "ready", "instance_id": "another" })),
        _ => {}
    }
    let instance_id = Uuid::new_v4().to_string();
    let status = json!({ "result": { "host_pid": std::process::id() } });
    let stopping = json!({ "result": {
        "status": "accepted", "terminal": false, "operation_id": "stop",
    } });
    let host = ScriptedHost::start(&instance_id, vec![status.clone(), status, stopping]);
    publish(&settings, &host.pipe, &instance_id);
    report(json!({ "state": "ready", "instance_id": instance_id }));
    let deadline = Instant::now() + Duration::from_secs(20);
    while !host.remaining.lock().unwrap().is_empty() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    fs::remove_file(instance_file(&settings)).unwrap();
    thread::sleep(Duration::from_millis(300));
}

fn stand_in_foreground_core(arguments: &[OsString]) -> ! {
    assert_eq!(arguments[0], "--config");
    println!("core says 말");
    eprintln!("core complains");
    if fs::read_to_string(&arguments[1]).unwrap() == "waits" {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let mut interrupts = tokio::signal::windows::ctrl_c().unwrap();
            unsafe {
                SetConsoleCtrlHandler(None, false).unwrap();
                GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0).unwrap();
            }
            interrupts.recv().await.unwrap();
        });
        thread::sleep(Duration::from_millis(300));
        println!("core cleaned up");
    }
    std::process::exit(CORE_EXIT)
}

fn foreground_core() {
    let directory = tempfile::Builder::new()
        .prefix("설정 with space ")
        .tempdir()
        .unwrap();
    let settings = directory.path().join("settings.json");
    for (behavior, line, said) in [
        ("ends", "app start", "core says 말\n"),
        ("ends", "app start --foreground", "core says 말\n"),
        ("waits", "app start", "core says 말\ncore cleaned up\n"),
    ] {
        fs::write(&settings, behavior).unwrap();
        let output = command(&settings, &words(line))
            .env(INTERRUPT, FROM_CORE)
            .creation_flags(OWN_CONSOLE)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(CORE_EXIT), "{line}: {output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), said);
        assert_eq!(output.stderr, b"core complains\n");
    }
}

fn receipt(output: &Output) -> Value {
    let bytes = if output.stdout.is_empty() {
        &output.stderr
    } else {
        &output.stdout
    };
    serde_json::from_slice(bytes).unwrap()
}

fn background_core() {
    let directory = tempfile::Builder::new()
        .prefix("설정 with space ")
        .tempdir()
        .unwrap();
    let settings = directory.path().join("settings.json");
    fs::write(&settings, "works").unwrap();
    let run = |line: &str| command(&settings, &words(line)).output().unwrap();

    let started = run("app start --background");
    assert_eq!(started.status.code(), Some(0), "{started:?}");
    let first = receipt(&started);
    assert_eq!(first["status"], "ready");

    let again = run("app start --background");
    assert_eq!(again.status.code(), Some(3));
    assert_eq!(receipt(&again)["error"]["code"], "instance_already_running");

    let status = receipt(&run("app status"));
    assert_eq!(status["host_pid"], first["pid"]);
    assert_eq!(status["instance_id"], first["instance_id"]);

    let restarted = run("app restart --background");
    assert_eq!(restarted.status.code(), Some(0), "{restarted:?}");
    let printed = lines(&restarted.stdout);
    let stopped: Value = serde_json::from_str(&printed[0]).unwrap();
    let second: Value = serde_json::from_str(&printed[1]).unwrap();
    assert_eq!(
        stopped,
        json!({
            "output_version": 1, "status": "stopped", "terminal": true,
            "instance_id": first["instance_id"], "operation_id": "stop",
            "cleanup_outcome": "unobserved",
        })
    );
    assert_ne!(second["pid"], first["pid"]);

    assert_eq!(receipt(&run("app status"))["host_pid"], second["pid"]);
    let begun = Instant::now();
    let ended = run("app stop");
    assert_eq!(ended.status.code(), Some(0), "{ended:?}");
    assert_eq!(receipt(&ended)["status"], "stopped");
    assert!(
        begun.elapsed() >= Duration::from_millis(300),
        "did not wait for the process"
    );

    assert_eq!(
        receipt(&run("app stop"))["error"]["code"],
        "instance_not_found"
    );
}

fn failed_starts() {
    let directory = tempfile::tempdir().unwrap();
    let settings = directory.path().join("settings.json");
    for (behavior, exit, code) in [
        ("exits", 3, "startup_failed"),
        ("fails", 3, "startup_failed"),
        ("lies", 3, "startup_failed"),
        ("hangs", 7, "startup_unknown"),
    ] {
        fs::write(&settings, behavior).unwrap();
        let output = command(&settings, &words("app start --background --timeout 1"))
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(exit), "{behavior}: {output:?}");
        assert_eq!(receipt(&output)["error"]["code"], code, "{behavior}");
    }
}

fn system_code_page() {
    let decoded = match unsafe { GetACP() } {
        932 => "ｰ｡",
        936 => "啊",
        949 => "가",
        1252 => "°¡",
        page => return println!("    piped text in code page {page}: not covered"),
    };
    let applied = json!({ "result": { "status": "applied", "terminal": true } });
    for (line, name, expected) in [
        ("text submit --stdin", "text", format!("{decoded}\n")),
        ("secrets set name --stdin", "value", decoded.to_owned()),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let settings = directory.path().join("settings.json");
        let host = ScriptedHost::start("piped", vec![applied.clone()]);
        publish(&settings, &host.pipe, "piped");
        let output = run_with_input(command(&settings, &words(line)), b"\xb0\xa1\r\n");
        assert_eq!(output.status.code(), Some(0), "{line}: {output:?}");
        assert_eq!(host.finish()[0]["arguments"]["values"][name], expected);
    }
}

fn keyboard() {
    let applied = json!({ "result": { "status": "applied", "terminal": true } });
    let silence = json!({ "then": "silence" });
    for (line, variable, value, exit, reply, secret) in [
        (
            "secrets set name",
            KEYS,
            "kex\u{8}y 값\r",
            0,
            &applied,
            Some("key 값"),
        ),
        ("secrets set name", KEYS, "ke\u{3}", 130, &applied, None),
        ("events follow", INTERRUPT, "1", 130, &silence, None),
        ("translation set on", INTERRUPT, "1", 130, &silence, None),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let settings = directory.path().join("settings.json");
        let host = ScriptedHost::start("typed", vec![reply.clone()]);
        publish(&settings, &host.pipe, "typed");
        let output = command(&settings, &words(line))
            .env(variable, value)
            .creation_flags(OWN_CONSOLE)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(exit), "{line}: {output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        let requests = host.requests.lock().unwrap().clone();
        let sent = requests
            .first()
            .map(|request| &request["arguments"]["values"]["value"]);
        if variable == KEYS {
            assert_eq!(sent, secret.map(Value::from).as_ref());
        }
        host.runtime.shutdown_background();
    }
}

fn simulate_keyboard() {
    if let Some(source) = env::var_os(INTERRUPT) {
        unsafe { SetConsoleCtrlHandler(None, false).unwrap() };
        if source != FROM_CORE {
            thread::spawn(|| {
                thread::sleep(Duration::from_millis(500));
                unsafe { GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0).unwrap() };
            });
        }
    }
    let Ok(keys) = env::var(KEYS) else {
        return;
    };
    let console = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONIN$")
        .unwrap();
    let handle = HANDLE(console.as_raw_handle());
    let records: Vec<INPUT_RECORD> = keys
        .encode_utf16()
        .map(|unit| INPUT_RECORD {
            EventType: KEY_EVENT as u16,
            Event: INPUT_RECORD_0 {
                KeyEvent: KEY_EVENT_RECORD {
                    bKeyDown: true.into(),
                    wRepeatCount: 1,
                    uChar: KEY_EVENT_RECORD_0 { UnicodeChar: unit },
                    ..Default::default()
                },
            },
        })
        .collect();
    let mut written = 0;
    unsafe {
        SetStdHandle(STD_INPUT_HANDLE, handle).unwrap();
        WriteConsoleInputW(handle, &records, &mut written).unwrap();
    }
    std::mem::forget(console);
}
