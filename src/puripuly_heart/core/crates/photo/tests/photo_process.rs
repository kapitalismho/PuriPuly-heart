use std::fs::{self, FileTimes, OpenOptions};
use std::io::{BufRead, Write};
use std::os::windows::fs::FileTimesExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use puripuly_base::Clock;
use puripuly_messages::photo::{
    FromPhoto, Photo, PhotoBackend, PhotoPhase, PrepareRequest, PreparedFiles, ToPhoto,
};
use puripuly_messages::to_line;
use puripuly_network::HttpClients;
use puripuly_photo::{
    AccessTokens, Calibration, NoToken, PhotoHandle, Places, Program, Settings, Setup, Token, start,
};
use puripuly_secrets::{Backend, SecretStore};
use puripuly_settings::{Keep, Keeper, PhotoRoute, PhotoState, State};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::{sleep, timeout};

const LOOKS_AGAIN_AFTER: Duration = Duration::from_millis(20);
const PATIENCE: Duration = Duration::from_secs(20);
const ANSWER: &str = r#"{"blocks":[{"bbox_2d":[63,146,275,225],"source":"NORTH","translation":"북쪽"},{"bbox_2d":[716,421,885,499],"source":"RIVER","translation":"강"}]}"#;

fn main() {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if let [_, folder] = &arguments[..]
        && arguments[0] == "stand-in"
    {
        return headset(Path::new(folder));
    }
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        a_photo_is_sent_only_once_it_is_pulled().await;
        a_new_photo_takes_the_place_of_the_old_one().await;
        a_server_is_measured_and_remembered().await;
        a_photo_named_by_the_log_is_the_same_photo().await;
        a_hung_process_is_replaced_in_time_for_the_next_photo().await;
        an_unreadable_key_keeps_the_route().await;
        a_folder_made_again_is_watched_again().await;
        the_numbers_belong_to_the_chosen_route().await;
        only_the_newest_photo_since_it_is_on_is_offered().await;
        a_new_key_takes_back_the_offer().await;
    });
    println!("10 photo process checks passed");
}

fn append(path: &Path, line: &str) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    writeln!(file, "{line}").unwrap();
}

fn headset(folder: &Path) {
    let (shown, acts) = (folder.join("shown"), folder.join("acts"));
    let say = |message: FromPhoto| println!("{}", to_line(&message));
    let mut lines = std::io::stdin().lock().lines();
    let start = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    assert!(matches!(start, ToPhoto::Start(_)));
    append(&shown, "started");
    say(FromPhoto::Ready);
    let photo: Arc<Mutex<Option<Photo>>> = Arc::default();
    let hung = Arc::new(AtomicBool::new(false));
    let hangs = Arc::clone(&hung);
    let current = Arc::clone(&photo);
    let done = fs::read_to_string(&acts)
        .unwrap_or_default()
        .lines()
        .count();
    let tells = shown.clone();
    std::thread::spawn(move || {
        let mut done = done;
        loop {
            std::thread::sleep(LOOKS_AGAIN_AFTER);
            let told = fs::read_to_string(&acts).unwrap_or_default();
            for act in told.lines().skip(done) {
                done += 1;
                match act {
                    "pull" => {
                        let photo = current.lock().unwrap();
                        let photo_id = photo.as_ref().unwrap().photo_id.clone();
                        let event_id = format!("act-{done}");
                        println!("{}", to_line(&FromPhoto::Pull { photo_id, event_id }));
                    }
                    "hang" => {
                        hangs.store(true, Ordering::Relaxed);
                        append(&tells, "hangs");
                    }
                    _ => std::process::exit(1),
                }
            }
        }
    });
    for line in lines.map_while(Result::ok) {
        while hung.load(Ordering::Relaxed) {
            std::thread::sleep(LOOKS_AGAIN_AFTER);
        }
        match serde_json::from_str(&line).unwrap() {
            ToPhoto::Snapshot {
                revision,
                photo: next,
            } => {
                append(&shown, &serde_json::to_string(&next).unwrap());
                let received = FromPhoto::StateReceived {
                    photo_id: next.as_ref().map(|photo| photo.photo_id.clone()),
                    attempt_id: next.as_ref().map_or(0, |photo| photo.attempt_id),
                    revision,
                    block_count: next.as_ref().map_or(0, |photo| photo.blocks.len()),
                };
                *photo.lock().unwrap() = next;
                say(received);
            }
            ToPhoto::Prepare(asked) => say(FromPhoto::Prepared(prepared(asked))),
            _ => {}
        }
    }
}

fn prepared(asked: PrepareRequest) -> PreparedFiles {
    let folder = PathBuf::from(asked.output_dir);
    let (source_path, jpeg_path) = (folder.join("photo.png"), folder.join("photo.jpg"));
    fs::copy(&asked.source_path, &source_path).unwrap();
    fs::write(&jpeg_path, b"\xff\xd8\xff\xd9").unwrap();
    PreparedFiles {
        photo_id: asked.photo_id,
        attempt_id: asked.attempt_id,
        source_path,
        jpeg_path,
        width: 2560,
        height: 1440,
        scale: 0.5,
        offset_x: 0,
        offset_y: 0,
        preparation_ms: 1.0,
        decode_ms: 0.0,
        resize_ms: 0.0,
        jpeg_ms: 0.0,
    }
}

struct SignedOut;

impl AccessTokens for SignedOut {
    fn access(&self) -> Token<'_> {
        Box::pin(async { Err(NoToken::SignInRequired) })
    }

    fn refused(&self, _: u64) {}
}

struct World {
    folder: tempfile::TempDir,
    settings: Settings,
    secrets: SecretStore,
    asked: Arc<Mutex<Vec<Value>>>,
    saved: Arc<Mutex<State>>,
    photos: PhotoHandle,
}

impl World {
    async fn new(model: &str) -> Self {
        let folder = tempfile::tempdir().unwrap();
        for part in ["pictures", "temporary", "headset"] {
            fs::create_dir(folder.path().join(part)).unwrap();
        }
        let asked: Arc<Mutex<Vec<Value>>> = Arc::default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(serve(listener, Arc::clone(&asked)));
        let (keeper, keeps) = Keeper::new();
        let saved: Arc<Mutex<State>> = Arc::default();
        tokio::spawn(keep(keeps, Arc::clone(&saved)));
        let mut settings = Settings {
            photo: puripuly_settings::Photo::default(),
            language: "ko".to_owned(),
            locale: "ko".to_owned(),
            chatgpt_signed_in: false,
        };
        settings.photo.route = PhotoRoute::Custom;
        settings.photo.base_url = format!("http://{address}/v1");
        settings.photo.model = model.to_owned();
        let secrets = SecretStore::with_backend(Backend::EncryptedFile {
            path: folder.path().join("secrets"),
            passphrase: "test-passphrase".to_owned().into(),
        });
        let program = Program::StandIn(vec![
            std::env::current_exe().unwrap().display().to_string(),
            "stand-in".to_owned(),
            folder.path().join("headset").display().to_string(),
        ]);
        let settings_file = folder.path().join("settings.json");
        let mut places = Places::new(settings_file, PathBuf::from("onnxruntime.dll"));
        places.pictures = folder.path().join("pictures/VRChat");
        places.temporary = folder.path().join("temporary");
        places.fonts = folder.path().join("no-fonts");
        fs::write(&places.fonts, "").unwrap();
        let photos = start(Setup {
            settings: settings.clone(),
            saved: PhotoState::default(),
            keeper,
            secrets: secrets.clone(),
            http: HttpClients::new(),
            managed: None,
            chatgpt: Arc::new(SignedOut),
            clock: Clock::default(),
            program,
            backend: PhotoBackend::Offscreen,
            places,
        });
        assert_eq!(photos.status(false).await.route, Some("custom"));
        Self {
            folder,
            settings,
            secrets,
            asked,
            saved,
            photos,
        }
    }

    fn take(&self, name: &str) -> PathBuf {
        let folder = self.folder.path().join("pictures/VRChat/2026-01");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(name);
        let part = folder.join(format!("{name}.part"));
        fs::write(&part, b"a photo").unwrap();
        fs::rename(part, &path).unwrap();
        path
    }

    fn act(&self, act: &str) {
        append(&self.folder.path().join("headset/acts"), act);
    }

    fn shown(&self) -> Vec<Option<Photo>> {
        let shown = fs::read_to_string(self.folder.path().join("headset/shown"));
        let shown = shown.unwrap_or_default();
        let shown = shown.lines().filter(|line| *line != "started");
        shown
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    fn starts(&self) -> usize {
        let shown = fs::read_to_string(self.folder.path().join("headset/shown"));
        let shown = shown.unwrap_or_default();
        shown.lines().filter(|line| *line == "started").count()
    }

    fn has_hung(&self) -> bool {
        let shown = fs::read_to_string(self.folder.path().join("headset/shown"));
        shown.unwrap_or_default().ends_with("hangs\n")
    }

    fn shown_after_restart(&self) -> Option<Photo> {
        let shown = fs::read_to_string(self.folder.path().join("headset/shown")).ok()?;
        let [_, _, again] = shown.split("started\n").collect::<Vec<_>>()[..] else {
            return None;
        };
        serde_json::from_str(again.lines().next()?).ok()?
    }

    fn uploads(&self) -> usize {
        let asked = self.asked.lock().unwrap();
        asked.iter().filter(|body| !is_measurement(body)).count()
    }

    async fn until(&self, name: &str, phase: PhotoPhase) -> Photo {
        self.when(|| {
            let photo = self.shown().pop()??;
            let is_it = photo.path.ends_with(name) && photo.phase == phase;
            is_it.then_some(photo)
        })
        .await
    }

    async fn when<T>(&self, reached: impl Fn() -> Option<T>) -> T {
        let looking = async {
            loop {
                if let Some(reached) = reached() {
                    return reached;
                }
                sleep(LOOKS_AGAIN_AFTER).await;
            }
        };
        match timeout(PATIENCE, looking).await {
            Ok(reached) => reached,
            Err(_) => panic!(
                "not reached; {} starts, shown: {:#?}",
                self.starts(),
                self.shown()
            ),
        }
    }

    fn temporary(&self) -> usize {
        let folder = self.folder.path().join("temporary");
        fs::read_dir(folder).unwrap().count()
    }

    async fn close(&self) {
        timeout(PATIENCE, self.photos.close()).await.unwrap();
        assert_eq!(self.temporary(), 0);
    }
}

async fn keep(mut keeps: UnboundedReceiver<Keep>, saved: Arc<Mutex<State>>) {
    while let Some(keep) = keeps.recv().await {
        (keep.edit)(&mut saved.lock().unwrap());
        let _ = keep.kept.send(Ok(Arc::default()));
    }
}

fn is_measurement(body: &Value) -> bool {
    let words = body["messages"][0]["content"].as_str().unwrap();
    words.starts_with("Locate all printed words")
}

async fn serve(listener: TcpListener, asked: Arc<Mutex<Vec<Value>>>) {
    while let Ok((stream, _)) = listener.accept().await {
        tokio::spawn(answer(stream, Arc::clone(&asked)));
    }
}

async fn answer(mut stream: TcpStream, asked: Arc<Mutex<Vec<Value>>>) {
    let mut request = Vec::new();
    let (authorization, body) = loop {
        if stream.read_buf(&mut request).await.unwrap() == 0 {
            return;
        }
        let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&request[..end]).to_lowercase();
        let length = head.split("content-length: ").nth(1).unwrap();
        let length: usize = length.lines().next().unwrap().parse().unwrap();
        if request.len() >= end + 4 + length {
            let key = head.split("authorization: ").nth(1);
            let key = key.and_then(|key| key.lines().next()).unwrap_or_default();
            break (key.to_owned(), request.split_off(end + 4));
        }
    };
    let mut body: Value = serde_json::from_slice(&body).unwrap();
    body["authorization"] = authorization.into();
    asked.lock().unwrap().push(body);
    let chunk = json!({"choices": [{"delta": {"content": ANSWER}, "finish_reason": "stop"}]});
    let answer = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {chunk}\n\ndata: [DONE]\n\n"
    );
    stream.write_all(answer.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

async fn a_photo_is_sent_only_once_it_is_pulled() {
    let world = World::new("qwen3-vl").await;
    world.take("one.png");
    let offer = world.until("one.png", PhotoPhase::Offer).await;
    assert!(offer.offer_open && !offer.visible && offer.blocks.is_empty());
    sleep(Duration::from_millis(300)).await;
    assert_eq!((world.uploads(), world.temporary()), (0, 0));

    world.act("pull");
    let done = world.until("one.png", PhotoPhase::Completed).await;
    let translations: Vec<_> = done
        .blocks
        .iter()
        .map(|block| block.translation.as_str())
        .collect();
    assert_eq!(translations, ["북쪽", "강"]);
    assert!(done.visible && done.attempt_id == 1);
    assert!(Path::new(&done.image.as_ref().unwrap().path).is_file());

    world.act("leave");
    let again = world.when(|| world.shown_after_restart()).await;
    assert_eq!(again, done);
    sleep(Duration::from_millis(300)).await;
    assert_eq!(world.uploads(), 1);
    world.close().await;
}

async fn a_new_photo_takes_the_place_of_the_old_one() {
    let world = World::new("qwen3-vl").await;
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    world.act("pull");
    world.until("one.png", PhotoPhase::Completed).await;
    assert_eq!(world.temporary(), 1);
    world.take("two.png");
    let two = world.until("two.png", PhotoPhase::Offer).await;
    assert!(two.blocks.is_empty() && two.image.is_none());
    world.when(|| (world.temporary() == 0).then_some(())).await;
    assert_eq!(world.uploads(), 1);
    world.close().await;
}

async fn a_server_is_measured_and_remembered() {
    let world = World::new("own-model").await;
    assert_eq!(world.photos.status(false).await.coordinates, None);
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    world.act("pull");
    world.until("one.png", PhotoPhase::Completed).await;
    let asked = world.asked.lock().unwrap().len();
    assert_eq!((asked, world.uploads()), (2, 1));
    let status = world.photos.status(false).await;
    assert_eq!(status.coordinates, Some("normalized_xyxy"));
    let tested = world.photos.test_coordinates().await;
    assert_eq!(tested, Ok("normalized_xyxy"));
    world.close().await;
    let saved = world.saved.lock().unwrap().photo.clone();
    assert_eq!(saved.coordinates.as_deref(), Some("normalized_xyxy"));
    assert!(saved.coordinates_identity.unwrap().starts_with("custom-"));

    let known = World::new("qwen3-vl").await;
    let tested = known.photos.test_coordinates().await;
    assert_eq!(tested, Err(Calibration::Unavailable));
    known.close().await;
}

async fn a_photo_named_by_the_log_is_the_same_photo() {
    let world = World::new("qwen3-vl").await;
    let folder = world.folder.path().join("pictures/VRChat/2026-01");
    let name = "VRChat_2026-01-02_03-04-05.678_1280x720.png";
    world.photos.took(folder.join(name));
    sleep(Duration::from_millis(100)).await;
    world.take(name);
    let first = world.until(name, PhotoPhase::Offer).await;
    world.photos.took(folder.join(name.to_uppercase()));
    sleep(Duration::from_millis(300)).await;
    let ids = world.shown().into_iter().flatten();
    assert!(
        ids.map(|photo| photo.photo_id)
            .all(|id| id == first.photo_id)
    );
    world.close().await;
}

async fn a_folder_made_again_is_watched_again() {
    let world = World::new("qwen3-vl").await;
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    let pictures = world.folder.path().join("pictures");
    fs::remove_dir_all(&pictures).unwrap();
    sleep(Duration::from_millis(100)).await;
    world.take("two.png");
    world.until("two.png", PhotoPhase::Offer).await;
    world.close().await;
}

async fn a_hung_process_is_replaced_in_time_for_the_next_photo() {
    let world = World::new("qwen3-vl").await;
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    world.act("hang");
    world.when(|| world.has_hung().then_some(())).await;
    world.take("two.png");
    world.until("two.png", PhotoPhase::Offer).await;
    assert_eq!(world.starts(), 2);
    world.act("pull");
    world.until("two.png", PhotoPhase::Completed).await;
    assert_eq!(world.uploads(), 1);
    world.close().await;
}

async fn the_numbers_belong_to_the_chosen_route() {
    let world = World::new("qwen3-vl").await;
    assert_eq!(world.photos.status(false).await.helium_remaining, None);
    fs::write(world.folder.path().join("secrets"), "not a key store").unwrap();
    world.photos.configure(Settings {
        photo: puripuly_settings::Photo {
            route: PhotoRoute::Gemini,
            ..puripuly_settings::Photo::default()
        },
        language: "ko".to_owned(),
        locale: "ko".to_owned(),
        chatgpt_signed_in: false,
    });
    let status = world.photos.status(false).await;
    assert_eq!(status.route, None);
    assert_eq!(status.helium_remaining, Some(20));
    world.close().await;
}

async fn an_unreadable_key_keeps_the_route() {
    let world = World::new("qwen3-vl").await;
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    fs::write(world.folder.path().join("secrets"), "not a key store").unwrap();
    world.photos.access_changed();
    assert_eq!(world.photos.status(false).await.route, Some("custom"));
    world.act("pull");
    world.until("one.png", PhotoPhase::Completed).await;
    world.close().await;
}

async fn only_the_newest_photo_since_it_is_on_is_offered() {
    let mut world = World::new("qwen3-vl").await;
    let configure = async |world: &mut World, enabled| {
        world.settings.photo.enabled = enabled;
        world.photos.configure(world.settings.clone());
        world.photos.status(false).await;
        sleep(Duration::from_millis(300)).await;
    };
    configure(&mut world, false).await;
    let off = world.take("off.png");
    let old = world.take("old.png");
    let hour_ago = SystemTime::now() - Duration::from_secs(3_600);
    let file = OpenOptions::new().write(true).open(&old).unwrap();
    file.set_times(FileTimes::new().set_created(hour_ago))
        .unwrap();
    drop(file);
    configure(&mut world, true).await;
    append(&off, "more");
    append(&old, "more");
    sleep(Duration::from_millis(300)).await;
    let one = world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    fs::copy(&one, one.with_file_name("copy.png")).unwrap();
    world.until("copy.png", PhotoPhase::Offer).await;
    fs::remove_file(one.with_file_name("copy.png")).unwrap();
    let first = world.until("copy.png", PhotoPhase::Offer).await;
    world.take("copy.png");
    world
        .when(|| {
            let photo = world.shown().pop()??;
            (photo.path == first.path && photo.photo_id != first.photo_id).then_some(())
        })
        .await;

    let batch = world.folder.path().join("batch");
    fs::create_dir(&batch).unwrap();
    for name in ["c.png", "b.png", "a.png"] {
        fs::write(batch.join(name), b"a photo").unwrap();
        sleep(Duration::from_millis(20)).await;
    }
    fs::rename(&batch, world.folder.path().join("pictures/VRChat/batch")).unwrap();
    world.until("a.png", PhotoPhase::Offer).await;
    sleep(Duration::from_millis(300)).await;
    let mut offered: Vec<_> = world
        .shown()
        .into_iter()
        .flatten()
        .map(|photo| photo.path.rsplit(['/', '\\']).next().unwrap().to_owned())
        .collect();
    offered.dedup();
    assert_eq!(offered, ["one.png", "copy.png", "a.png"]);
    world.close().await;
}

async fn a_new_key_takes_back_the_offer() {
    let world = World::new("qwen3-vl").await;
    let save = async |key: &str| {
        let key = key.to_owned().into();
        world.secrets.set("photo_api_key", key).await.unwrap();
        world.photos.access_changed();
    };
    save("first").await;
    world.photos.status(false).await;
    world.take("one.png");
    world.until("one.png", PhotoPhase::Offer).await;
    save("second").await;
    world
        .when(|| world.shown().pop()?.is_none().then_some(()))
        .await;
    world.take("two.png");
    world.until("two.png", PhotoPhase::Offer).await;
    world.act("pull");
    world.until("two.png", PhotoPhase::Completed).await;
    let key = |body: &Value| body["authorization"].clone();
    let keys: Vec<_> = world.asked.lock().unwrap().iter().map(key).collect();
    assert_eq!(keys, ["bearer second"]);
    world.close().await;
}
