use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use puripuly_base::{Clock, Failure};
use puripuly_gemma::{
    Files, Found, Gemma, GemmaHandle, Model, Prefix, Programs, Reason, Reply, Route, Selection,
    Setup, Stage, Trouble, Waiting,
};
use puripuly_models::Package;
use puripuly_network::HttpClients;
use serde_json::{Value, json};
use tempfile::TempDir;

const VERSION: &str = "version: 0.0.9774 (build 12774, commit 171527522)";
const LAG: Duration = Duration::from_millis(120);

mod stand_in {
    use super::*;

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

    pub fn run(arguments: &[String]) {
        let program = std::env::current_exe().expect("a path");
        let kind = program.parent().and_then(Path::file_name).expect("a kind");
        let kind = kind.to_string_lossy().into_owned();
        match arguments[0].as_str() {
            "--version" if kind == "wrong" => {
                return println!("version: 0.0.1 (build 1, commit 1)");
            }
            "--version" => return println!("{VERSION}"),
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
                "/completion" => match self.complete(&stream, &body) {
                    Some(answer) => answer,
                    None => return,
                },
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
            std::thread::sleep(Duration::from_millis(word("late:").unwrap_or(0)));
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
            let status = word("status:").unwrap_or(200) as u16;
            let timings = json!({"cache_n": if cached { 10 } else { 0 }, "predicted_n": 2});
            Some((
                status,
                json!({"content": format!("[{user}]"), "timings": timings}),
            ))
        }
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
}

fn alone(folder: &Path) -> Option<File> {
    let mut options = OpenOptions::new();
    options
        .create(true)
        .truncate(false)
        .write(true)
        .share_mode(0);
    options.open(folder.join("alive")).ok()
}

fn note(folder: &Path, line: &str) {
    let path = folder.join("seen");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("notes");
    writeln!(file, "{line}").expect("noted");
}

struct Installed(PathBuf);

impl Files for Installed {
    fn model(&self, _: Model, _: bool) -> Waiting<Result<PathBuf, Trouble>> {
        let folder = self.0.clone();
        Box::pin(async move { Ok(folder) })
    }

    fn cuda(&self, _: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
        Box::pin(async { Ok(None) })
    }

    fn stop(&self, _: Package, _: bool) {}

    fn progress(&self, _: Package) -> Option<Found> {
        None
    }

    fn changed(&self) -> Waiting<()> {
        Box::pin(std::future::pending())
    }
}

struct Room {
    folder: TempDir,
    handle: GemmaHandle,
}

impl Room {
    fn new(cpu: &str, vulkan: &str) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        fs::create_dir(folder.path().join("gemma-prefix-cache")).expect("a folder");
        let handle = start(folder.path(), cpu, vulkan);
        Self { folder, handle }
    }

    fn seen(&self) -> Vec<String> {
        let text = fs::read_to_string(self.cache().join("seen")).unwrap_or_default();
        text.lines().map(str::to_owned).collect()
    }

    fn count(&self, what: &str) -> usize {
        self.seen().iter().filter(|line| *line == what).count()
    }

    fn cache(&self) -> PathBuf {
        self.folder.path().join("gemma-prefix-cache")
    }

    async fn until(&self, what: &str, times: usize) {
        within(5_000, || self.count(what) >= times, what).await;
    }

    async fn is_empty(&self) {
        within(
            3_000,
            || alone(&self.cache()).is_some(),
            "the server to end",
        )
        .await;
    }

    fn check(&self) {
        assert_eq!(self.count("overlap"), 0, "{:?}", self.seen());
        assert_eq!(self.count("second server"), 0, "{:?}", self.seen());
    }
}

async fn within(milliseconds: u64, is_true: impl Fn() -> bool, what: &str) {
    let end = Instant::now() + Duration::from_millis(milliseconds);
    while !is_true() {
        assert!(Instant::now() < end, "waited in vain for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn start(folder: &Path, cpu: &str, vulkan: &str) -> GemmaHandle {
    let program = |name: &str| {
        let path = folder.join(name).join("llama-server.exe");
        if name != "missing" && !path.is_file() {
            fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
            let this = std::env::current_exe().expect("a path");
            fs::hard_link(this, &path).expect("a program");
        }
        path
    };
    puripuly_gemma::start(Setup {
        files: Arc::new(Installed(folder.to_owned())),
        programs: Programs {
            cpu: program(cpu),
            vulkan: program(vulkan),
        },
        data: folder.to_owned(),
        clients: HttpClients::new(),
        clock: Clock::default(),
    })
}

fn prefix(name: &str) -> Arc<Prefix> {
    Arc::new(Prefix {
        source: "ko".into(),
        target: "en".into(),
        system: name.into(),
    })
}

fn gpu() -> Selection {
    Selection::gpu(Model::E4b, "auto")
}

async fn ask(gemma: &Gemma, text: &str) -> Result<Arc<Reply>, Failure> {
    gemma.translate(prefix("a"), text.to_owned(), false).await
}

async fn abandon(gemma: &Gemma, text: &str, after: Duration) {
    let waited = tokio::time::timeout(after, ask(gemma, text)).await;
    assert!(waited.is_err(), "answered too early");
}

async fn a_prefix_is_warmed_once_and_restored_after_a_restart() {
    let room = Room::new("cpu", "vulkan");
    room.handle
        .prepare(gpu(), prefix("a"), true)
        .await
        .expect("ready");
    let gemma = room.handle.with(gpu());
    assert!(gemma.serves());
    let answers = tokio::join!(ask(&gemma, "one"), ask(&gemma, "two"), ask(&gemma, "three"));
    for (answer, text) in [(answers.0, "one"), (answers.1, "two"), (answers.2, "three")] {
        assert_eq!(answer.expect("an answer").text, format!("[{text}]"));
    }
    let status = room.handle.status();
    assert_eq!(
        (status.stage, status.route),
        (Stage::Ready, Some(Route::Vulkan))
    );
    assert_eq!(status.device_id.as_deref(), Some("Vulkan0"));
    let primed = room.count("prime");
    room.handle.close().await;
    room.is_empty().await;
    let again = start(room.folder.path(), "cpu", "vulkan");
    let reply = ask(&again.with(gpu()), "four").await.expect("an answer");
    assert_eq!(reply.cached_tokens, Some(10));
    assert_eq!(room.count("prime"), primed);
    assert!(room.count("restore") >= 1);
    again.close().await;
    room.check();
}

async fn a_crash_at_start_falls_back_and_a_second_one_is_told() {
    let room = Room::new("cpu", "crashing");
    let ready = room.handle.prepare(gpu(), prefix("a"), true).await;
    assert_eq!(ready, Ok(()));
    let status = room.handle.status();
    assert_eq!(status.route, Some(Route::Cpu));
    assert_eq!(status.reason, Some(Reason::StartFailed(Route::Vulkan)));
    room.handle.close().await;
    room.check();

    let room = Room::new("crashing", "crashing");
    let failure = room
        .handle
        .prepare(gpu(), prefix("a"), true)
        .await
        .expect_err("no server starts");
    assert_eq!(failure.code, "model_assets.process_exited");
    let status = room.handle.status();
    assert_eq!(
        (status.stage, status.blames_program_files),
        (Stage::Failed, false)
    );
    assert!(ask(&room.handle.with(gpu()), "one").await.is_err());
    assert!(room.handle.vacate(Package::GemmaE4b).await);
    assert_eq!(room.handle.status().stage, Stage::Failed);
    room.check();
}

async fn wrong_and_missing_programs_are_not_started() {
    for (kind, code) in [
        ("wrong", "model_assets.runtime_incompatible"),
        ("missing", "model_assets.runtime_missing"),
    ] {
        let room = Room::new(kind, "vulkan");
        let failed = room
            .handle
            .prepare(Selection::cpu(), prefix("a"), true)
            .await;
        assert_eq!(failed.expect_err("not started").code, code);
        assert!(room.handle.status().blames_program_files);
        assert_eq!(room.count("start"), 0);
    }
}

async fn a_slow_start_is_waited_for_and_can_be_given_up() {
    let room = Room::new("slow", "vulkan");
    let gemma = room.handle.with(Selection::cpu());
    let preparing = room.handle.prepare(Selection::cpu(), prefix("a"), true);
    let (ready, answer) = tokio::join!(preparing, ask(&gemma, "one"));
    assert_eq!((ready, answer.is_ok()), (Ok(()), true));
    room.handle.release(false);
    room.is_empty().await;

    let preparing = room.handle.prepare(Selection::cpu(), prefix("a"), true);
    let cancel = async {
        room.until("start", 2).await;
        room.handle.cancel().await
    };
    let (failed, cancelled) = tokio::join!(preparing, cancel);
    assert!(failed.is_err() && cancelled);
    assert_eq!(room.handle.status().stage, Stage::Cancelled);
    room.is_empty().await;
    assert!(!room.handle.cancel().await);

    let starting = tokio::time::timeout(Duration::from_millis(400), ask(&gemma, "two"));
    assert!(starting.await.is_err());
    room.is_empty().await;
    room.check();
}

async fn a_cancelled_request_frees_its_slot_first() {
    let room = Room::new("cpu", "vulkan");
    let gemma = room.handle.with(Selection::cpu());
    ask(&gemma, "warm").await.expect("an answer");
    for (text, after) in [
        ("work:4000", 100),
        ("work:4000", 1),
        ("late:120 work:4000", 60),
        ("work:60", 40),
    ] {
        abandon(&gemma, text, Duration::from_millis(after)).await;
        let asked = Instant::now();
        let answer = ask(&gemma, "next").await.expect("an answer");
        assert_eq!(
            (answer.text.as_str(), answer.cached_tokens),
            ("[next]", Some(10))
        );
        assert!(asked.elapsed() < Duration::from_secs(2), "{text}");
    }
    assert_eq!(room.count("start"), 1);
    assert_eq!(room.count("prime"), 1);
    assert!(room.count("cancelled") >= 2, "{:?}", room.seen());

    abandon(&gemma, "deaf work:6000", Duration::from_millis(100)).await;
    let asked = Instant::now();
    ask(&gemma, "next").await.expect("an answer");
    assert!(asked.elapsed() < Duration::from_secs(5));
    assert_eq!(room.count("start"), 2);
    room.handle.close().await;
    room.is_empty().await;
    room.check();
}

async fn a_broken_answer_is_told_and_the_next_request_works() {
    let room = Room::new("cpu", "vulkan");
    let gemma = room.handle.with(gpu());
    for (text, code, starts) in [
        ("status:500", "provider.service_unavailable", 1),
        ("status:400", "provider.invalid_response", 1),
        ("drop", "provider.network", 2),
        ("die", "", 3),
    ] {
        let failure = ask(&gemma, text).await.expect_err("a failure");
        assert!(
            code.is_empty() || failure.code == code,
            "{text}: {}",
            failure.code
        );
        ask(&gemma, "next").await.expect("an answer");
        assert_eq!(room.count("start"), starts, "{text}");
    }
    let (dying, other) = tokio::join!(ask(&gemma, "die"), ask(&gemma, "work:2000"));
    assert!(dying.is_err() && other.is_err());
    room.handle.close().await;
    room.check();
}

async fn the_server_ends_with_its_owner_and_leaves_for_the_models() {
    let room = Room::new("cpu", "vulkan");
    room.handle
        .prepare(gpu(), prefix("a"), true)
        .await
        .expect("ready");
    assert!(!room.handle.vacate(Package::GemmaE4b).await);
    assert!(room.handle.vacate(Package::Gemma26b).await);
    assert!(alone(&room.cache()).is_none());
    room.handle.release(true);
    assert!(room.handle.vacate(Package::GemmaE4b).await);
    assert!(alone(&room.cache()).is_some());

    ask(&room.handle.with(gpu()), "one")
        .await
        .expect("an answer");
    let Room { folder, handle } = room;
    drop(handle);
    let cache = folder.path().join("gemma-prefix-cache");
    within(3_000, || alone(&cache).is_some(), "the server to end").await;
}

#[tokio::main]
async fn run() {
    a_prefix_is_warmed_once_and_restored_after_a_restart().await;
    a_crash_at_start_falls_back_and_a_second_one_is_told().await;
    wrong_and_missing_programs_are_not_started().await;
    a_slow_start_is_waited_for_and_can_be_given_up().await;
    a_cancelled_request_frees_its_slot_first().await;
    a_broken_answer_is_told_and_the_next_request_works().await;
    the_server_ends_with_its_owner_and_leaves_for_the_models().await;
    println!("test result: ok. 7 passed");
}

fn main() {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let stand_in = ["--version", "--list-devices", "--offline"];
    if arguments
        .first()
        .is_some_and(|first| stand_in.contains(&first.as_str()))
    {
        stand_in::run(&arguments);
    } else {
        run();
    }
}
