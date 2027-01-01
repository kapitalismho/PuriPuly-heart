use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use puripuly_base::Failure;
use puripuly_models::{
    Archive, Asset, Catalog, Hubs, Item, Kind, Model, ModelsHandle, Package, Release, Runtime,
    Setup, Source, Status, Unpack, start,
};
use puripuly_network::HttpClients;
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

const TRANSLATION: Package = Package::GemmaE4b;
const SPEECH: Package = Package::Kanaria;
const RUNTIME: Package = Package::SpeechCuda;
const MAIN: usize = 3_000_000;
const HALF: usize = 2_000_000;
const RECEIPT: &str = "installed-manifest.json";
const LOCK: &str = ".local-asr-provisioning.lock";
const CHILD: &str = "PURIPULY_MODELS_CHILD";

#[derive(Clone, Debug)]
enum Answer {
    Good,
    BreakAfter(usize),
    HangAfter(usize),
    WrongBytes,
    TooMuch,
    WithoutRanges,
    WrongRange,
    WrongLength,
    Status(u16),
    Redirect(String),
}

#[derive(Default)]
struct Script {
    answers: BTreeMap<String, VecDeque<Answer>>,
    asked: Vec<(String, usize)>,
}

#[derive(Clone)]
struct Hub {
    address: String,
    script: Arc<Mutex<Script>>,
}

impl Hub {
    async fn open(files: Vec<(String, Vec<u8>)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = Self {
            address: format!("http://{}", listener.local_addr().unwrap()),
            script: Arc::default(),
        };
        let (script, files) = (hub.script.clone(), Arc::new(files));
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(serve(stream, script.clone(), files.clone()));
            }
        });
        hub
    }

    fn will(&self, place: &str, answers: impl IntoIterator<Item = Answer>) {
        let mut script = self.script.lock().unwrap();
        script
            .answers
            .insert(place.to_owned(), answers.into_iter().collect());
    }

    fn asked(&self) -> Vec<(String, usize)> {
        std::mem::take(&mut self.script.lock().unwrap().asked)
    }
}

async fn serve(
    stream: TcpStream,
    script: Arc<Mutex<Script>>,
    files: Arc<Vec<(String, Vec<u8>)>>,
) -> Option<()> {
    let mut stream = BufReader::new(stream);
    loop {
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            if stream.read_line(&mut head).await.ok()? == 0 {
                return None;
            }
        }
        let path = head.split(' ').nth(1)?.to_owned();
        let from: usize = head
            .to_lowercase()
            .split_once("range: bytes=")?
            .1
            .split('-')
            .next()?
            .parse()
            .ok()?;
        let place = path.split('/').nth(1)?.to_owned();
        let (name, content) = files.iter().find(|(name, _)| path.ends_with(name))?;
        let answer = {
            let mut script = script.lock().unwrap();
            script.asked.push((format!("{place} {name}"), from));
            let answers = script.answers.get_mut(&place);
            answers
                .and_then(VecDeque::pop_front)
                .unwrap_or(Answer::Good)
        };
        let total = content.len();
        let mut body = content[from..].to_vec();
        let mut first = "206 Partial Content".to_owned();
        let mut more = format!("Content-Range: bytes {from}-{}/{total}\r\n", total - 1);
        let mut length = body.len();
        match &answer {
            Answer::Good | Answer::BreakAfter(_) | Answer::HangAfter(_) => {}
            Answer::WrongBytes => body[0] ^= 1,
            Answer::TooMuch => {
                first = "200 OK".to_owned();
                more = "Transfer-Encoding: chunked\r\n".to_owned();
                body = content.clone();
                body.push(0);
            }
            Answer::WithoutRanges => {
                first = "200 OK".to_owned();
                more.clear();
                body.clone_from(content);
                length = total;
            }
            Answer::WrongRange => more = format!("Content-Range: bytes 0-{}/{total}\r\n", total),
            Answer::WrongLength => {
                first = "200 OK".to_owned();
                more.clear();
                body = content[..total - 1].to_vec();
                length = total - 1;
            }
            Answer::Status(status) => {
                first = format!("{status} No");
                more.clear();
                body.clear();
                length = 0;
            }
            Answer::Redirect(to) => {
                first = "302 Found".to_owned();
                more = format!("Location: {to}\r\n");
                body.clear();
                length = 0;
            }
        }
        if !matches!(answer, Answer::TooMuch) {
            more += &format!("Content-Length: {length}\r\n");
        }
        let head = format!("HTTP/1.1 {first}\r\n{more}\r\n");
        stream.write_all(head.as_bytes()).await.ok()?;
        match answer {
            Answer::BreakAfter(count) => {
                stream
                    .write_all(&body[..count.min(body.len())])
                    .await
                    .ok()?;
                stream.flush().await.ok()?;
                sleep(Duration::from_millis(50)).await;
                return None;
            }
            Answer::HangAfter(count) => {
                stream
                    .write_all(&body[..count.min(body.len())])
                    .await
                    .ok()?;
                stream.flush().await.ok()?;
                let mut nothing = [0];
                let _ = stream.read(&mut nothing).await;
                return None;
            }
            Answer::TooMuch => {
                let size = format!("{:x}\r\n", body.len());
                stream.write_all(size.as_bytes()).await.ok()?;
                stream.write_all(&body).await.ok()?;
                stream.write_all(b"\r\n0\r\n\r\n").await.ok()?;
            }
            _ => stream.write_all(&body).await.ok()?,
        }
        stream.flush().await.ok()?;
    }
}

fn noise(length: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    let next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    std::iter::repeat_with(next).take(length).collect()
}

fn sha256(content: &[u8]) -> &'static str {
    let digest = Sha256::digest(content);
    let text: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    text.leak()
}

fn packed(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut archive = ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, content) in members {
        archive
            .start_file(*name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(content).unwrap();
    }
    archive.finish().unwrap().into_inner()
}

fn contents() -> Vec<(String, Vec<u8>)> {
    vec![
        ("main.gguf".to_owned(), noise(MAIN, 1)),
        ("draft.gguf".to_owned(), noise(5_000, 2)),
        ("tokens.txt".to_owned(), noise(4_000, 3)),
        (
            "first.whl".to_owned(),
            packed(&[
                ("lib/plugin.dll", &noise(50_000, 4)),
                ("other.txt", b"other"),
            ]),
        ),
        (
            "second.whl".to_owned(),
            packed(&[("lib/helper.dll", &noise(60_000, 5))]),
        ),
    ]
}

fn catalog(address: &str) -> Catalog {
    let contents = contents();
    let asset = |name: &'static str| {
        let (_, content) = contents.iter().find(|(known, _)| known == name).unwrap();
        Asset {
            path: name,
            remote: name,
            bytes: content.len() as u64,
            sha256: sha256(content),
        }
    };
    let translation = Model {
        id: TRANSLATION.id(),
        kind: Kind::Translation { upstream: "up" },
        repo: "them/translation",
        revision: "1",
        modelscope: Some("2"),
        files: vec![asset("main.gguf"), asset("draft.gguf")].leak(),
    };
    let speech = Model {
        id: SPEECH.id(),
        kind: Kind::Speech { engine: "engine" },
        repo: "them/speech",
        revision: "1",
        modelscope: None,
        files: vec![asset("tokens.txt")].leak(),
    };
    let archive = |name, members| {
        let asset = asset(name);
        Archive {
            url: format!("{address}/files/{name}").leak(),
            bytes: asset.bytes,
            sha256: asset.sha256,
            unpack: Unpack::Named(members),
        }
    };
    let tree = format!(
        "{}  helper.dll\n{}  plugin.dll\n",
        sha256(&noise(60_000, 5)),
        sha256(&noise(50_000, 4))
    );
    let runtime = Runtime {
        folder: "runtime-1",
        version: "1.0",
        entrypoint: "plugin.dll",
        archives: vec![
            archive("first.whl", &[("lib/plugin.dll", "plugin.dll")]),
            archive("second.whl", &[("lib/helper.dll", "helper.dll")]),
        ]
        .leak(),
        tree_sha256: sha256(tree.as_bytes()),
    };
    Catalog {
        hubs: Hubs {
            hugging_face: format!("{address}/hub"),
            mirror: format!("{address}/mirror"),
            modelscope: format!("{address}/scope"),
        },
        items: BTreeMap::from([
            (TRANSLATION, Item::Model(translation)),
            (SPEECH, Item::Model(speech)),
            (RUNTIME, Item::Runtime(runtime)),
        ]),
    }
}

struct Room {
    data: TempDir,
    hub: Hub,
}

struct App {
    models: ModelsHandle,
    releases: UnboundedReceiver<Release>,
}

impl Room {
    async fn new() -> Self {
        Self {
            data: tempfile::tempdir().unwrap(),
            hub: Hub::open(contents()).await,
        }
    }

    fn app(&self) -> App {
        self.app_in("en")
    }

    fn app_in(&self, locale: &str) -> App {
        app(self.data.path(), &self.hub.address, locale)
    }

    fn models(&self) -> PathBuf {
        self.data.path().join("models")
    }

    fn folder(&self, package: Package) -> PathBuf {
        self.models().join(package.id())
    }

    fn staging(&self) -> Option<PathBuf> {
        let mut found = fs::read_dir(self.models())
            .ok()?
            .map(|entry| entry.unwrap().path());
        found.find(|path| path.to_string_lossy().contains(".staging-"))
    }

    fn names(&self) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(self.models())
            .into_iter()
            .flatten()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != LOCK)
            .collect();
        names.sort();
        names
    }

    fn holds(&self, package: Package) {
        for (name, content) in contents() {
            let path = self.folder(package).join(&name);
            if path.exists() {
                assert!(fs::read(path).unwrap() == content, "{name} is damaged");
            }
        }
        assert!(self.folder(package).join(RECEIPT).is_file());
    }
}

fn app(data: &Path, address: &str, locale: &str) -> App {
    let (models, releases) = start(Setup {
        data: data.to_owned(),
        clients: HttpClients::new(),
        locale: locale.to_owned(),
        catalog: catalog(address),
    });
    App { models, releases }
}

impl App {
    async fn until(&self, package: Package, wanted: impl Fn(Status) -> bool) {
        let mut watch = self.models.watch();
        let found = watch.wait_for(|snapshot| wanted(snapshot.of(package).status));
        timeout(Duration::from_secs(20), found)
            .await
            .expect("the status never came")
            .unwrap();
    }

    fn status(&self, package: Package) -> Status {
        self.models.snapshot().of(package).status
    }

    fn obtaining(&self, package: Package) -> JoinHandle<Result<(), Failure>> {
        let models = self.models.clone();
        tokio::spawn(async move { models.obtain(package).await.map(drop) })
    }

    fn answer_releases(&mut self, answer: bool) -> JoinHandle<Vec<Package>> {
        let mut releases = std::mem::replace(&mut self.releases, unbounded_channel().1);
        tokio::spawn(async move {
            let mut asked = Vec::new();
            while let Some(release) = releases.recv().await {
                asked.push(release.package);
                release.answer.send(answer).unwrap();
            }
            asked
        })
    }
}

fn code(result: Result<(), Failure>) -> String {
    result.expect_err("it should have failed").code.to_string()
}

fn downloading(percent: std::ops::Range<u8>) -> impl Fn(Status) -> bool {
    move |status| matches!(status, Status::Downloading { percent: now } if percent.contains(&now))
}

fn asked(place: &str, name: &str, from: usize) -> (String, usize) {
    (format!("{place} {name}"), from)
}

#[tokio::test]
async fn a_model_is_downloaded_once_for_everyone() {
    let room = Room::new().await;
    let app = room.app();
    app.until(TRANSLATION, |status| status == Status::Missing)
        .await;
    assert!(app.models.installed(TRANSLATION).await.is_none());
    let waiting = [app.obtaining(TRANSLATION), app.obtaining(TRANSLATION)];
    for result in waiting {
        result.await.unwrap().unwrap();
    }
    assert_eq!(app.status(TRANSLATION), Status::Installed);
    let installed = app.models.installed(TRANSLATION).await.unwrap();
    assert_eq!(installed.folder, room.folder(TRANSLATION));
    assert_eq!(installed.files[0], installed.folder.join("main.gguf"));
    room.holds(TRANSLATION);
    app.models.obtain(TRANSLATION).await.unwrap();
    app.models.download(TRANSLATION, None).await.unwrap();
    let once = [asked("hub", "main.gguf", 0), asked("hub", "draft.gguf", 0)];
    assert_eq!(room.hub.asked(), once);
    assert_eq!(room.names(), [TRANSLATION.id()]);
}

#[tokio::test]
async fn a_broken_download_goes_on_where_it_stopped() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::BreakAfter(HALF)]);
    room.app().models.obtain(TRANSLATION).await.unwrap();
    let requests = room.hub.asked();
    assert_eq!(requests[1], asked("hub", "main.gguf", HALF));
    assert_eq!(requests.len(), 3);
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn a_hub_without_ranges_starts_over() {
    let room = Room::new().await;
    room.hub
        .will("hub", [Answer::BreakAfter(HALF), Answer::WithoutRanges]);
    room.app().models.obtain(TRANSLATION).await.unwrap();
    assert_eq!(room.hub.asked().len(), 3);
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn bad_sources_are_left_for_the_next_one() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::WrongBytes]);
    room.hub.will("scope", [Answer::Status(404)]);
    room.app().models.obtain(TRANSLATION).await.unwrap();
    let requests = [
        asked("hub", "main.gguf", 0),
        asked("scope", "main.gguf", 0),
        asked("mirror", "main.gguf", 0),
        asked("mirror", "draft.gguf", 0),
    ];
    assert_eq!(room.hub.asked(), requests);
    room.holds(TRANSLATION);

    let china = Room::new().await;
    china.hub.will("scope", [Answer::WrongRange]);
    china.hub.will("mirror", [Answer::TooMuch]);
    china
        .app_in("zh-CN")
        .models
        .obtain(TRANSLATION)
        .await
        .unwrap();
    let requests = [
        asked("scope", "main.gguf", 0),
        asked("mirror", "main.gguf", 0),
        asked("hub", "main.gguf", 0),
        asked("hub", "draft.gguf", 0),
    ];
    assert_eq!(china.hub.asked(), requests);
    china.holds(TRANSLATION);
}

#[tokio::test]
async fn when_no_source_works_the_failure_names_each_reason() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::WrongLength]);
    room.hub.will("scope", [Answer::WrongRange]);
    room.hub.will("mirror", [Answer::Status(403)]);
    let app = room.app();
    let failure = app.models.obtain(TRANSLATION).await.unwrap_err();
    assert_eq!(failure.code, "mirror_unavailable");
    assert_eq!(failure.status, Some(403));
    let causes: Vec<_> = failure
        .causes
        .iter()
        .map(|cause| cause.code.to_string())
        .collect();
    assert_eq!(
        causes,
        ["file_size_mismatch", "range_invalid", "mirror_unavailable"]
    );
    let state = app.models.snapshot().of(TRANSLATION);
    assert_eq!(state.status, Status::Missing);
    assert_eq!(state.failure.as_deref(), Some(&failure));

    room.hub.will("hub", [Answer::WrongBytes]);
    let hub = Some(Source::HuggingFace);
    assert_eq!(
        code(app.models.download(TRANSLATION, hub).await),
        "checksum_failed"
    );
    let scope = Some(Source::ModelScope);
    assert_eq!(
        code(app.models.download(SPEECH, scope).await),
        "unsupported_source"
    );
    app.models.download(TRANSLATION, hub).await.unwrap();
    assert_eq!(app.models.snapshot().of(TRANSLATION).failure, None);
}

#[tokio::test]
async fn redirects_are_followed_but_not_forever() {
    let room = Room::new().await;
    let elsewhere = format!("{}/cdn/main.gguf", room.hub.address);
    room.hub.will("hub", [Answer::Redirect(elsewhere)]);
    let app = room.app();
    app.models.obtain(TRANSLATION).await.unwrap();
    assert_eq!(room.hub.asked()[1], asked("cdn", "main.gguf", 0));

    let circle = Answer::Redirect("/hub/tokens.txt".to_owned());
    room.hub.will("hub", vec![circle; 20]);
    let hub = Some(Source::HuggingFace);
    assert_eq!(
        code(app.models.download(SPEECH, hub).await),
        "mirror_unavailable"
    );
    assert_eq!(room.hub.asked().len(), 8);
}

#[tokio::test]
async fn the_user_can_stop_a_download_of_anyone() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::HangAfter(HALF)]);
    let app = room.app();
    let talk = app.obtaining(TRANSLATION);
    app.until(TRANSLATION, downloading(50..100)).await;
    assert!(room.staging().is_some());
    assert_eq!(code(app.models.download(SPEECH, None).await), "task_busy");
    assert_eq!(code(app.models.delete(TRANSLATION).await), "task_busy");
    let speech = app.obtaining(SPEECH);
    sleep(Duration::from_millis(100)).await;
    assert!(app.models.cancel(TRANSLATION).await);
    assert!(!app.models.cancel(TRANSLATION).await);
    assert_eq!(code(talk.await.unwrap()), "cancelled");
    speech.await.unwrap().unwrap();
    assert_eq!(app.status(TRANSLATION), Status::Missing);
    assert_eq!(room.names(), [SPEECH.id()]);
    app.models.obtain(TRANSLATION).await.unwrap();
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn closing_keeps_what_has_arrived() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::HangAfter(HALF)]);
    let first = room.app();
    let talk = first.obtaining(TRANSLATION);
    first.until(TRANSLATION, downloading(50..100)).await;
    timeout(Duration::from_secs(5), first.models.close())
        .await
        .unwrap();
    assert_eq!(code(talk.await.unwrap()), "cancelled");
    room.hub.asked();

    let second = room.app();
    second.models.obtain(TRANSLATION).await.unwrap();
    assert!(room.hub.asked()[0].1 > MAIN / 2);
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn a_damaged_part_is_downloaded_again_from_the_same_source() {
    let room = Room::new().await;
    room.hub.will("hub", [Answer::HangAfter(HALF)]);
    let first = room.app();
    first.obtaining(TRANSLATION);
    first.until(TRANSLATION, downloading(50..100)).await;
    first.models.close().await;
    let part = room.staging().unwrap().join("main.gguf.partial");
    let mut held = fs::read(&part).unwrap();
    held[10] ^= 1;
    fs::write(&part, &held).unwrap();
    room.hub.asked();

    room.app().models.obtain(TRANSLATION).await.unwrap();
    let requests = [
        asked("hub", "main.gguf", held.len()),
        asked("hub", "main.gguf", 0),
        asked("hub", "draft.gguf", 0),
    ];
    assert_eq!(room.hub.asked(), requests);
    room.holds(TRANSLATION);
}

struct Ended(Child);

impl Ended {
    fn end(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for Ended {
    fn drop(&mut self) {
        self.end();
    }
}

#[tokio::test]
async fn a_process_that_ends_leaves_a_download_to_continue() {
    if let Ok(room) = std::env::var(CHILD) {
        let (data, address) = room.split_once('|').unwrap();
        let app = app(Path::new(data), address, "en");
        app.models.obtain(TRANSLATION).await.unwrap();
        return;
    }
    let room = Room::new().await;
    room.hub.will("hub", [Answer::HangAfter(HALF)]);
    let mut child = Ended(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_process_that_ends_leaves_a_download_to_continue",
            ])
            .env(
                CHILD,
                format!("{}|{}", room.data.path().display(), room.hub.address),
            )
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let held = || {
        let part = room.staging()?.join("main.gguf.partial");
        Some(fs::metadata(part).ok()?.len() as usize)
    };
    for _ in 0..400 {
        if held() == Some(HALF) {
            break;
        }
        sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(held(), Some(HALF));
    let app = room.app();
    let waiting = app.obtaining(TRANSLATION);
    sleep(Duration::from_millis(300)).await;
    assert_eq!(room.hub.asked().len(), 1, "two processes wrote at once");
    assert!(app.models.installed(TRANSLATION).await.is_none());
    child.end();
    waiting.await.unwrap().unwrap();
    assert_eq!(room.hub.asked()[0], asked("hub", "main.gguf", HALF));
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn another_program_at_work_is_respected() {
    let room = Room::new().await;
    fs::create_dir(room.models()).unwrap();
    let lock = File::create(room.models().join(LOCK)).unwrap();
    lock.lock().unwrap();
    let mut app = room.app();
    app.answer_releases(true);
    let waiting = app.obtaining(TRANSLATION);
    app.until(TRANSLATION, downloading(0..1)).await;
    sleep(Duration::from_millis(200)).await;
    assert!(room.hub.asked().is_empty());
    assert!(app.models.cancel(TRANSLATION).await);
    assert_eq!(code(waiting.await.unwrap()), "cancelled");
    app.until(TRANSLATION, |status| status == Status::Missing)
        .await;
    assert_eq!(code(app.models.delete(TRANSLATION).await), "task_busy");
    let waiting = app.obtaining(TRANSLATION);
    sleep(Duration::from_millis(100)).await;
    drop(lock);
    waiting.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_model_is_deleted_only_when_its_user_lets_go() {
    let room = Room::new().await;
    let mut app = room.app();
    app.models.obtain(TRANSLATION).await.unwrap();
    app.answer_releases(false);
    assert_eq!(code(app.models.delete(TRANSLATION).await), "model_in_use");
    room.holds(TRANSLATION);
    app.models.close().await;

    let mut app = room.app();
    let asked = app.answer_releases(true);
    let open = File::open(room.folder(TRANSLATION).join("main.gguf")).unwrap();
    assert_eq!(code(app.models.delete(TRANSLATION).await), "model_in_use");
    room.holds(TRANSLATION);
    drop(open);
    app.models.delete(TRANSLATION).await.unwrap();
    assert_eq!(app.status(TRANSLATION), Status::Missing);
    assert!(room.names().is_empty());
    app.models.close().await;
    assert_eq!(asked.await.unwrap(), [TRANSLATION, TRANSLATION]);
}

#[tokio::test]
async fn files_of_the_user_become_a_model_only_when_they_are_right() {
    let room = Room::new().await;
    let own = tempfile::tempdir().unwrap();
    let app = room.app();
    let import = || app.models.import(TRANSLATION, own.path().to_owned());
    assert_eq!(code(import().await), "missing_file");
    let main = own.path().join("main.gguf");
    for (name, content) in contents() {
        fs::write(own.path().join(name), content).unwrap();
    }
    let good = fs::read(&main).unwrap();
    fs::write(&main, &good[1..]).unwrap();
    assert_eq!(code(import().await), "file_size_mismatch");
    let mut damaged = good.clone();
    damaged[100] ^= 1;
    fs::write(&main, damaged).unwrap();
    assert_eq!(code(import().await), "checksum_failed");
    assert!(room.names().is_empty());
    assert_eq!(app.status(TRANSLATION), Status::Missing);
    fs::write(&main, good).unwrap();
    import().await.unwrap();
    room.holds(TRANSLATION);
    assert_eq!(room.names(), [TRANSLATION.id()]);
    assert!(room.hub.asked().is_empty());
    let speech = app.models.import(SPEECH, own.path().to_owned()).await;
    assert_eq!(code(speech), "unsupported_source");
}

#[tokio::test]
async fn a_damaged_model_is_repaired() {
    let room = Room::new().await;
    let app = room.app();
    app.models.obtain(TRANSLATION).await.unwrap();
    room.hub.asked();
    app.models.damaged(TRANSLATION);
    app.until(TRANSLATION, |status| status == Status::Invalid)
        .await;
    assert!(app.models.installed(TRANSLATION).await.is_none());
    app.models.obtain(TRANSLATION).await.unwrap();
    assert_eq!(app.status(TRANSLATION), Status::Installed);
    assert!(room.hub.asked().is_empty());

    let main = room.folder(TRANSLATION).join("main.gguf");
    let mut content = fs::read(&main).unwrap();
    content[7] ^= 1;
    fs::write(&main, content).unwrap();
    app.models.damaged(TRANSLATION);
    app.models.obtain(TRANSLATION).await.unwrap();
    assert_eq!(room.hub.asked().len(), 2);
    room.holds(TRANSLATION);

    fs::write(main, "short").unwrap();
    app.models.refresh().await;
    assert_eq!(app.status(TRANSLATION), Status::Invalid);
    app.models.obtain(TRANSLATION).await.unwrap();
    room.holds(TRANSLATION);
    assert_eq!(room.names(), [TRANSLATION.id()]);
}

#[tokio::test]
async fn a_speech_folder_with_files_of_the_user_is_not_touched() {
    let room = Room::new().await;
    let folder = room.folder(SPEECH);
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("notes.txt"), "mine").unwrap();
    let mut app = room.app();
    app.answer_releases(true);
    let obtained = app.models.obtain(SPEECH).await.map(drop);
    assert_eq!(code(obtained), "install_failed");
    assert_eq!(code(app.models.delete(SPEECH).await), "install_failed");
    assert_eq!(fs::read(folder.join("notes.txt")).unwrap(), b"mine");
    assert_eq!(room.names(), [SPEECH.id()]);

    fs::remove_dir_all(&folder).unwrap();
    app.models.obtain(SPEECH).await.unwrap();
    fs::write(folder.join("notes.txt"), "mine").unwrap();
    assert_eq!(code(app.models.delete(SPEECH).await), "install_failed");
    assert_eq!(fs::read(folder.join("notes.txt")).unwrap(), b"mine");
    room.holds(SPEECH);

    fs::remove_file(folder.join("notes.txt")).unwrap();
    let another = r#"{"model_id":"another","engine":"engine","install_dirname":"another"}"#;
    fs::write(folder.join(RECEIPT), another).unwrap();
    let obtained = app.models.obtain(SPEECH).await.map(drop);
    assert_eq!(code(obtained), "install_failed");
    assert_eq!(code(app.models.delete(SPEECH).await), "install_failed");
    assert!(folder.join("tokens.txt").is_file());
}

#[tokio::test]
async fn a_disk_without_room_is_noticed_before_the_download() {
    let room = Room::new().await;
    let mut catalog = catalog(&room.hub.address);
    if let Some(Item::Model(model)) = catalog.items.get_mut(&TRANSLATION) {
        let mut files = model.files.to_vec();
        files[0].bytes = 1 << 60;
        model.files = files.leak();
    }
    let (models, _releases) = start(Setup {
        data: room.data.path().to_owned(),
        clients: HttpClients::new(),
        locale: String::new(),
        catalog,
    });
    assert_eq!(
        code(models.obtain(TRANSLATION).await.map(drop)),
        "disk_full"
    );
    assert!(room.hub.asked().is_empty());
    assert!(room.names().is_empty());
}

#[tokio::test]
async fn a_runtime_is_prepared_from_its_archives() {
    let room = Room::new().await;
    let root = room.data.path().join("runtime-1").join("cuda");
    let names = || {
        let found = fs::read_dir(&root).unwrap();
        let names = found.map(|entry| entry.unwrap().file_name().into_string().unwrap());
        names.filter(|name| name != LOCK).collect::<Vec<_>>()
    };
    let half = root.join(".staging/runtime");
    fs::create_dir_all(&half).unwrap();
    fs::write(half.join("plugin.dll"), "half").unwrap();
    room.hub.will("files", [Answer::BreakAfter(10_000)]);
    let app = room.app();
    app.until(RUNTIME, |status| status == Status::Missing).await;
    let installed = app.models.obtain(RUNTIME).await.unwrap();
    assert_eq!(installed.files, [root.join("1.0").join("plugin.dll")]);
    assert_eq!(names(), ["1.0"]);
    let requests = [
        asked("files", "first.whl", 0),
        asked("files", "first.whl", 10_000),
        asked("files", "second.whl", 0),
    ];
    assert_eq!(room.hub.asked(), requests);
    assert!(app.models.installed(RUNTIME).await.is_some());

    fs::write(root.join("1.0/extra.txt"), "extra").unwrap();
    assert!(app.models.installed(RUNTIME).await.is_none());
    app.models.obtain(RUNTIME).await.unwrap();
    assert_eq!(names(), ["1.0"]);
    assert!(app.models.installed(RUNTIME).await.is_some());
}

#[tokio::test]
async fn a_paused_runtime_goes_on_where_it_stopped() {
    let room = Room::new().await;
    room.hub.will("files", [Answer::HangAfter(10_000)]);
    let app = room.app();
    let talk = app.obtaining(RUNTIME);
    app.until(RUNTIME, downloading(1..100)).await;
    app.models.pause(RUNTIME);
    let again = app.obtaining(RUNTIME);
    assert_eq!(code(talk.await.unwrap()), "cancelled");
    again.await.unwrap().unwrap();
    let requests = room.hub.asked();
    assert_eq!(requests[0], asked("files", "first.whl", 0));
    assert_eq!(requests[1].0, "files first.whl");
    assert!(requests[1].1 > 0, "it began again");
}

#[tokio::test]
async fn a_folder_behind_a_junction_is_used_where_it_really_is() {
    let room = Room::new().await;
    let elsewhere = tempfile::tempdir().unwrap();
    let link = elsewhere.path().join("data");
    let made = std::process::Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .args([link.as_path(), room.data.path()])
        .output()
        .unwrap();
    assert!(made.status.success());
    let app = app(&link, &room.hub.address, "en");
    for package in [TRANSLATION, SPEECH, RUNTIME] {
        let installed = app.models.obtain(package).await.unwrap();
        assert!(installed.files.iter().all(|file| file.is_file()));
        assert!(!installed.folder.starts_with(&link));
    }
    room.holds(TRANSLATION);
    fs::remove_dir(&link).unwrap();
}

#[tokio::test]
async fn a_scanner_that_reads_new_files_only_delays_the_model() {
    let room = Room::new().await;
    room.hub
        .will("hub", [Answer::Good, Answer::BreakAfter(1_000)]);
    let app = room.app();
    let waiting = app.obtaining(TRANSLATION);
    app.until(TRANSLATION, downloading(99..100)).await;
    let main = room.staging().unwrap().join("main.gguf");
    let mut scanned = File::open(&main);
    for _ in 0..40 {
        if scanned.is_ok() {
            break;
        }
        sleep(Duration::from_millis(20)).await;
        scanned = File::open(&main);
    }
    let scanned = scanned.unwrap();
    sleep(Duration::from_millis(1_800)).await;
    assert!(!waiting.is_finished());
    drop(scanned);
    waiting.await.unwrap().unwrap();
    room.holds(TRANSLATION);
}

#[tokio::test]
async fn what_earlier_versions_left_is_cleared_away() {
    let room = Room::new().await;
    let app = room.app();
    app.models.obtain(TRANSLATION).await.unwrap();
    app.models.obtain(SPEECH).await.unwrap();
    app.models.close().await;
    let id = TRANSLATION.id();
    let speech = SPEECH.id();
    let token = "0123456789abcdef0123456789abcdef";
    let retired = "gemma-4-12b-it-qat-ud-q4-k-xl";
    let old_speech = "orukeet-q8-0-transcribe-cpu";
    let old_qwen = "qwen3-asr-0.6b-int8-sherpa";
    let half_gone = "parakeet-tdt-ctc-0.6b-ja-int8-sherpa";
    let old_tiny = "tinyasr-zh";
    let receipt = |id: &str, engine: &str| {
        format!(
            r#"{{"manifest_version":1,"model_id":"{id}","engine":"{engine}","install_dirname":"{id}"}}"#
        )
    };
    let make = |folder: &str, file: &str, content: &str| {
        fs::create_dir_all(room.models().join(folder)).unwrap();
        fs::write(room.models().join(folder).join(file), content).unwrap();
    };
    fs::rename(
        room.folder(TRANSLATION),
        room.models().join(format!("{id}.backup-{token}")),
    )
    .unwrap();
    make(&format!("{id}.staging-{token}"), "x", "");
    make(&format!("{id}.deleting-{token}"), "x", "");
    make(&format!("{id}.staging-is-ABCDE12345"), "x", "");
    make(&format!(".hf-xet-transfer-{token}"), "x", "");
    fs::write(
        room.models()
            .join(format!(".hf-xet-transfer-{token}.lease")),
        "",
    )
    .unwrap();
    make(retired, "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", "");
    let sherpa = receipt(old_qwen, "sherpa-onnx");
    let pending = receipt(half_gone, "sherpa-onnx");
    let old_speech_receipt = receipt(old_speech, "transcribe.cpp-cpu");
    make(old_speech, RECEIPT, &old_speech_receipt);
    let old_speech_staging = format!("{old_speech}.staging-{token}");
    make(&old_speech_staging, RECEIPT, &old_speech_receipt);
    make(half_gone, ".retirement-pending.json", &pending);
    make(old_tiny, RECEIPT, &receipt(old_tiny, "tinyasr-cpu"));
    make(old_tiny, "zh.tzf.gz", "x");
    make("tinyasr-ja", RECEIPT, &receipt("tinyasr-ja", "tinyasr-cpu"));
    make("tinyasr-ja", "recording.wav", "mine");
    make("tinyasr-ko", RECEIPT, &receipt("tinyasr-ko", "tinyasr-cpu"));
    make(
        &format!("{speech}.staging-{token}"),
        "tokens.txt.partial",
        "x",
    );
    make(
        &format!("{speech}.staging-{token}"),
        &format!(".hf-xet-request-{token}.json"),
        "{}",
    );
    let recorded = [
        old_qwen.to_owned(),
        format!("{old_qwen}.staging-{token}"),
        format!("{speech}.staging-is-ABCDE12345"),
        format!("{speech}.deleting-{token}"),
        format!("{speech}.backup"),
    ];
    for folder in &recorded {
        make(folder, "recording.wav", "mine");
    }
    make(&recorded[0], RECEIPT, &sherpa);
    make(&recorded[1], RECEIPT, &sherpa);
    make(&format!("{id}.staging-mine"), "x", "");
    make("parakeet-tdt-0.6b-v3-int8-sherpa", "mine.txt", "");
    make("someone-else", "x", "");

    let app = room.app();
    app.until(TRANSLATION, |status| status == Status::Installed)
        .await;
    let mut kept = vec![
        id.to_owned(),
        speech.to_owned(),
        format!("{id}.staging-mine"),
        "parakeet-tdt-0.6b-v3-int8-sherpa".to_owned(),
        "someone-else".to_owned(),
        "tinyasr-ja".to_owned(),
        "tinyasr-ko".to_owned(),
    ];
    kept.extend_from_slice(&recorded[..4]);
    kept.sort();
    let (backups, names): (Vec<_>, Vec<_>) = room
        .names()
        .into_iter()
        .partition(|name| name.starts_with(&format!("{speech}.kept-")));
    assert_eq!(names, kept);
    assert_eq!(backups.len(), 1);
    for folder in recorded[..4].iter().chain(&backups) {
        let recording = fs::read(room.models().join(folder).join("recording.wav"));
        assert_eq!(recording.unwrap(), b"mine");
    }
    room.holds(TRANSLATION);
}
