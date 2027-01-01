use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const VERSION: &str = "version: 0.0.9774 (build 12774, commit 171527522)";
const LAG: Duration = Duration::from_millis(120);
const VULKAN: &str = "ggml-vulkan.dll";

pub fn is_asked_for() -> bool {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let asked = ["--version", "--list-devices", "--offline"];
    let asked = arguments
        .first()
        .is_some_and(|first| asked.contains(&first.as_str()));
    if asked {
        run(&arguments);
    }
    asked
}

pub fn program(folder: &Path, name: &str) -> PathBuf {
    let path = folder.join(name).join("llama-server.exe");
    if name != "missing" && !path.is_file() {
        fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
        let this = std::env::current_exe().expect("a path");
        fs::copy(this, &path).expect("a program");
    }
    path
}

#[derive(Default)]
struct Slot {
    busy: bool,
    task: i64,
    holds: String,
}

struct Llama {
    folder: PathBuf,
    slots: Mutex<([Slot; 3], i64)>,
    ready_at: Instant,
}

fn run(arguments: &[String]) {
    let program = std::env::current_exe().expect("a path");
    let kind = program.parent().and_then(Path::file_name).expect("a kind");
    let kind = kind.to_string_lossy().into_owned();
    match arguments[0].as_str() {
        "--version" if kind == "wrong" || kind == "cuda-wrong" => {
            return println!("version: 0.0.1 (build 1, commit 1)");
        }
        "--version" => return println!("{VERSION}"),
        "--list-devices" if kind == "cuda" || kind == "cuda-wrong" => {
            return println!("  CUDA1: Stand-in GPU (1024 MiB)");
        }
        "--list-devices" if kind == "cuda-exit" => std::process::exit(3),
        "--list-devices" => return println!("  Vulkan0: Stand-in GPU (1024 MiB)"),
        _ => {}
    }
    let after = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name);
        arguments[at.expect("an argument") + 1].clone()
    };
    let folder = PathBuf::from(after("--slot-save-path"));
    let alone = alone(&folder);
    note(
        &folder,
        if alone.is_some() {
            "start"
        } else {
            "second server"
        },
    );
    let started_in = std::env::current_dir().expect("a folder");
    let searched = [program.parent().expect("a folder"), &started_in];
    if searched.iter().any(|folder| folder.join(VULKAN).exists()) {
        note(&folder, "finds vulkan");
    }
    let names: Vec<_> = std::env::vars().map(|(name, _)| name).collect();
    fs::write(folder.join("environment"), names.join("\n")).expect("noted");
    if kind == "crashing" {
        std::process::exit(3);
    }
    let wait = if kind == "slow" { 800 } else { 0 };
    let llama = Arc::new(Llama {
        folder,
        slots: Mutex::default(),
        ready_at: Instant::now() + Duration::from_millis(wait),
    });
    let port: u16 = after("--port").parse().expect("a port");
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("a free port");
    for stream in listener.incoming() {
        let (llama, stream) = (llama.clone(), stream.expect("a client"));
        std::thread::spawn(move || llama.serve(stream));
    }
}

impl Llama {
    fn serve(&self, mut stream: TcpStream) {
        let Some((path, body)) = request(&mut stream) else {
            return;
        };
        let (status, answer) = match path.as_str() {
            "/health" if Instant::now() < self.ready_at => (503, json!({})),
            "/health" => (200, json!({"status": "ok"})),
            "/slots" => (200, self.view()),
            "/apply-template" => {
                let text = |at: usize| body["messages"][at]["content"].as_str().expect("text");
                (200, json!({"prompt": format!("{}|{}", text(0), text(1))}))
            }
            "/completion" => {
                let streaming = body["stream"] == true;
                let progress = body["return_progress"] == true;
                if progress {
                    note(&self.folder, "progress");
                }
                let prompt = body["prompt"].as_str().unwrap();
                if streaming {
                    if prompt.ends_with("|refuse") {
                        let _ = write!(stream, "HTTP/1.1 500 Error\r\ncontent-length: 0\r\n\r\n");
                        return;
                    }
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n"
                    );
                    if progress {
                        chunk(
                            &mut stream,
                            json!({"content": "", "stop": false, "prompt_progress": {"processed": 128}}),
                        );
                    }
                    chunk(&mut stream, json!({"content": "[", "stop": false}));
                }
                match self.complete(&stream, &body) {
                    Some((status, answer)) if streaming => {
                        if status != 200 {
                            chunk(&mut stream, json!({"error": {"code": status}}));
                        } else if !prompt.ends_with("|incomplete") {
                            let content = answer["content"].as_str().unwrap();
                            chunk(
                                &mut stream,
                                json!({"content": &content[1..], "stop": false}),
                            );
                            chunk(
                                &mut stream,
                                json!({"content": "", "stop": true, "timings": answer["timings"]}),
                            );
                        }
                        let _ = write!(stream, "0\r\n\r\n");
                        return;
                    }
                    Some(answer) => answer,
                    None => return,
                }
            }
            path => self.keep(path, &body),
        };
        let answer = answer.to_string();
        let _ = write!(
            stream,
            "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{answer}",
            answer.len()
        );
    }

    fn view(&self) -> Value {
        let slots = self.slots.lock().expect("slots");
        let view = |(id, slot): (usize, &Slot)| json!({"id": id, "is_processing": slot.busy, "id_task": slot.task});
        slots.0.iter().enumerate().map(view).collect()
    }

    fn keep(&self, path: &str, body: &Value) -> (u16, Value) {
        let slot: usize = path[7..8].parse().expect("a slot");
        let file = self.folder.join(body["filename"].as_str().expect("a name"));
        let mut slots = self.slots.lock().expect("slots");
        let slot = &mut slots.0[slot];
        if path.ends_with("save") {
            fs::write(file, &slot.holds).expect("saved");
            note(&self.folder, "save");
        } else {
            slot.holds = fs::read_to_string(file).expect("a saved prefix");
            note(&self.folder, "restore");
        }
        (200, json!({}))
    }

    fn complete(&self, stream: &TcpStream, body: &Value) -> Option<(u16, Value)> {
        let prompt = body["prompt"].as_str().expect("a prompt");
        let (system, user) = prompt.split_once('|').expect("both parts");
        let slot = usize::try_from(body["id_slot"].as_u64().expect("a slot")).expect("small");
        let word = |name: &str| {
            let mut words = user.split_whitespace();
            let found = words.find_map(|word| word.strip_prefix(name));
            found.map(|value| value.parse::<u64>().expect("a number"))
        };
        if let Some(delay) = word("late:") {
            note(&self.folder, "delayed");
            std::thread::sleep(Duration::from_millis(delay));
        }
        let cached = {
            let mut slots = self.slots.lock().expect("slots");
            slots.1 += 1;
            let task = slots.1;
            let slot = &mut slots.0[slot];
            if std::mem::replace(&mut slot.busy, true) {
                note(&self.folder, "overlap");
            }
            slot.task = task;
            std::mem::replace(&mut slot.holds, system.to_owned()) == system
        };
        let kind = if body["n_predict"] == 1 {
            "prime"
        } else {
            "complete"
        };
        note(&self.folder, kind);
        if user.contains("die") {
            std::process::exit(9);
        }
        let end = Instant::now() + Duration::from_millis(word("work:").unwrap_or(5));
        let mut left = false;
        while Instant::now() < end && !left {
            std::thread::sleep(Duration::from_millis(5));
            left = !user.contains("deaf") && is_gone(stream);
        }
        if left {
            std::thread::sleep(LAG);
            note(&self.folder, "cancelled");
        }
        self.slots.lock().expect("slots").0[slot].busy = false;
        if left || user.contains("drop") {
            return None;
        }
        if user.contains("late:") {
            note(&self.folder, "late answer");
        }
        let status = word("status:").unwrap_or(200) as u16;
        let timings = json!({"cache_n": if cached { 10 } else { 0 }, "predicted_n": 2});
        Some((
            status,
            json!({"content": format!("[{user}]"), "timings": timings}),
        ))
    }
}

fn chunk(stream: &mut TcpStream, value: Value) {
    let data = format!("data: {value}\n\n");
    let _ = write!(stream, "{:x}\r\n{data}\r\n", data.len());
}

fn is_gone(stream: &TcpStream) -> bool {
    stream.set_nonblocking(true).expect("a socket");
    let gone =
        !matches!(stream.peek(&mut [0]), Err(error) if error.kind() == ErrorKind::WouldBlock);
    stream.set_nonblocking(false).expect("a socket");
    gone
}

fn request(stream: &mut TcpStream) -> Option<(String, Value)> {
    let mut seen = Vec::new();
    let mut part = [0; 4096];
    loop {
        let count = stream.read(&mut part).ok().filter(|count| *count > 0)?;
        seen.extend_from_slice(&part[..count]);
        let text = String::from_utf8_lossy(&seen);
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            continue;
        };
        let head = head.to_lowercase();
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .map_or(0, |length| length.parse().expect("a length"));
        if body.len() >= length {
            let path = head.split(' ').nth(1).expect("a path").to_owned();
            return Some((path, serde_json::from_str(body).unwrap_or_default()));
        }
    }
}

pub fn alone(folder: &Path) -> Option<File> {
    let mut options = OpenOptions::new();
    options
        .create(true)
        .truncate(false)
        .write(true)
        .share_mode(0);
    options.open(folder.join("alive")).ok()
}

fn note(folder: &Path, line: &str) {
    static WRITER: Mutex<()> = Mutex::new(());
    let _guard = WRITER.lock().expect("notes");
    let path = folder.join("seen");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("notes");
    writeln!(file, "{line}").expect("noted");
}
