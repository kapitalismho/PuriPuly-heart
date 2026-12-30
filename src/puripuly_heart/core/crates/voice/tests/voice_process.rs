use std::fs::{self, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use puripuly_accounts::Source;
use puripuly_audio::microphone::{
    self, Choice, Ending, Found, Listing, Microphone, Microphones, Purpose, STAND_IN, Stream, Way,
};
use puripuly_audio::{Format, Loss};
use puripuly_base::speech::{Arrival, Interruption, SoundSource};
use puripuly_base::{Channel, Clock};
use puripuly_listening::{EarFiles, Ears, FreeTiers, Hearer, Tools, ear, try_microphone};
use puripuly_local::{self as local, Programs};
use puripuly_messages::VoicePhase;
use puripuly_models as models;
use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::{Settings, SttProvider};
use puripuly_voice::{
    Control, Done, Goal, GoalReceipt, Happened, Program, Receipt, Report, Setup, Status,
    SwitchReceipt, TrialKeys, TrialKeysRead, Verdict, VoiceHandle, start,
};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::watch;
use tokio::time::{sleep, timeout};

const PATIENCE: Duration = Duration::from_secs(20);
const SOME_BLOCKS: usize = 10;
const SPOKEN: &str = "Hide the captions";
const UNCLEAR: &str = "Make it a little nicer for my new friend";

static LOGGED: Mutex<String> = Mutex::new(String::new());

struct Kept;

impl log::Log for Kept {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        let mut logged = LOGGED.lock().unwrap();
        *logged += &format!("{} {}\n", record.level(), record.args());
    }

    fn flush(&self) {}
}

fn sound(name: &str) -> PathBuf {
    let recordings = "../../../../../protocol/recordings/sound";
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join(recordings);
    folder.join(name).with_extension("wav")
}

fn main() {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let words: Vec<_> = arguments.iter().map(String::as_str).collect();
    match &words[..] {
        ["wrist", folder, "--session", session, ..] => wrist(Path::new(folder), session),
        ["checks"] => checks(),
        _ => {
            let again = Command::new(std::env::current_exe().unwrap())
                .arg("checks")
                .env(STAND_IN, sound("en-long"))
                .status();
            assert!(again.unwrap().success());
        }
    }
}

fn runtime() -> tokio::runtime::Runtime {
    log::set_logger(&Kept).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    tokio::runtime::Runtime::new().unwrap()
}

fn checks() {
    runtime().block_on(async {
        a_spoken_command_is_carried_out().await;
        talk_goes_on_after_a_command().await;
        talk_hears_nothing_of_a_button_that_stays_down().await;
        a_reserved_microphone_ends_the_command().await;
        a_gap_in_the_sound_fails_the_command().await;
        a_newer_command_stops_the_older_one().await;
        an_ended_program_is_started_again_when_asked().await;
        a_written_command_is_understood().await;
        a_newer_question_replaces_the_older_one().await;
        questions_end_with_voice_control().await;
    });
    let logged = LOGGED.lock().unwrap();
    assert!(logged.contains("[VoiceInput]"));
    assert!(!logged.to_lowercase().contains(&SPOKEN.to_lowercase()));
    println!("10 voice process checks passed");
}

fn append(path: &Path, line: &str) {
    let file = OpenOptions::new().create(true).append(true).open(path);
    writeln!(file.unwrap(), "{line}").unwrap();
}

fn counter_ms() -> i64 {
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let (mut count, mut frequency) = (0, 0);
    unsafe {
        QueryPerformanceCounter(&mut count).unwrap();
        QueryPerformanceFrequency(&mut frequency).unwrap();
    }
    i64::try_from(i128::from(count) * 1_000 / i128::from(frequency)).unwrap()
}

fn wrist(folder: &Path, session: &str) {
    let (taps, acts) = (folder.join("taps"), folder.join("acts"));
    let began = Instant::now();
    let (mut seq, mut epoch, mut turn) = (0, 0, 0);
    let mut tell = |epoch: u64, turn: u64, kind: &str, more: serde_json::Value| {
        seq += 1;
        let mut frame = json!({
            "v": 1, "session": session, "seq": seq, "ms": began.elapsed().as_millis() as u64,
            "epoch": epoch, "turn": turn, "kind": kind,
        });
        let more = more.as_object().cloned().unwrap_or_default();
        frame.as_object_mut().unwrap().extend(more);
        println!("{frame}");
    };
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            append(&taps, &line);
        }
        std::process::exit(0);
    });
    let read = || fs::read_to_string(&acts).unwrap_or_default();
    let mut done = read().lines().count();
    tell(0, 0, "started", json!({"clock_ms": counter_ms()}));
    epoch += 1;
    tell(epoch, turn, "rearmed", json!(null));
    loop {
        std::thread::sleep(Duration::from_millis(20));
        for act in read().lines().skip(done) {
            done += 1;
            match act {
                "hold" => {
                    turn += 1;
                    tell(epoch, turn, "candidate", json!(null));
                    std::thread::sleep(Duration::from_millis(100));
                    tell(epoch, turn, "admitted", json!(null));
                }
                "release" => {
                    tell(epoch, turn, "released", json!(null));
                    tell(epoch, turn, "rearmed", json!(null));
                }
                "limit" => tell(epoch, turn, "cancelled", json!({"reason": "limit"})),
                "free" => tell(epoch, turn, "rearmed", json!(null)),
                _ => std::process::exit(1),
            }
        }
    }
}

async fn within<T>(what: &str, waiting: impl Future<Output = T>) -> T {
    let Ok(came) = timeout(PATIENCE, waiting).await else {
        panic!("not within {PATIENCE:?}: {what}");
    };
    came
}

async fn reached(what: &str, reached: impl Fn() -> bool) {
    let looking = async {
        while !reached() {
            sleep(Duration::from_millis(5)).await;
        }
    };
    within(what, looking).await;
}

struct Counted {
    gap: Arc<AtomicBool>,
    inner: Arc<dyn Microphones>,
    open: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
    blocks: Arc<AtomicUsize>,
}

struct CountedStream {
    gap: Arc<AtomicBool>,
    inner: Box<dyn Stream>,
    open: Arc<AtomicUsize>,
    blocks: Arc<AtomicUsize>,
}

impl Microphones for Counted {
    fn list(&self) -> Result<Listing, u32> {
        self.inner.list()
    }

    fn open(&self, device: &Found, way: Way) -> Result<Box<dyn Stream>, Ending> {
        let inner = self.inner.open(device, way)?;
        let open = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(open, Ordering::SeqCst);
        Ok(Box::new(CountedStream {
            gap: self.gap.clone(),
            inner,
            open: self.open.clone(),
            blocks: self.blocks.clone(),
        }))
    }

    fn watch(&self, changed: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32> {
        self.inner.watch(changed)
    }
}

impl Stream for CountedStream {
    fn format(&self) -> Format {
        self.inner.format()
    }

    fn start(&mut self) -> Result<(), Ending> {
        self.inner.start()
    }

    fn read(&mut self, take: &mut dyn FnMut(Option<Loss>, &[f32])) -> Result<(), Ending> {
        if self.gap.swap(false, Ordering::SeqCst) {
            take(Some(Loss::Estimated(1_600)), &[]);
        }
        self.inner.read(&mut |lost, sound| {
            take(lost, sound);
            self.blocks.fetch_add(1, Ordering::SeqCst);
        })
    }
}

impl Drop for CountedStream {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::SeqCst);
    }
}

type Written = Arc<Mutex<Vec<(Option<String>, String)>>>;

struct Unanswered;

impl TrialKeys for Unanswered {
    fn read(&self, _: &Settings, _: Source) -> TrialKeysRead {
        Box::pin(std::future::pending())
    }
}

struct World {
    happened: Vec<Happened>,
    gap: Arc<AtomicBool>,
    folder: tempfile::TempDir,
    voice: VoiceHandle,
    reports: UnboundedReceiver<Report>,
    status: watch::Receiver<Status>,
    settings: watch::Sender<Arc<Settings>>,
    written: Written,
    tools: Tools,
    microphone: Microphone,
    open: Arc<AtomicUsize>,
    most: Arc<AtomicUsize>,
    blocks: Arc<AtomicUsize>,
    asked: Arc<AtomicUsize>,
}

async fn hears(listener: TcpListener, asked: Arc<AtomicUsize>) {
    loop {
        let (stream, _) = listener.accept().await.unwrap();
        tokio::spawn(answer(stream, asked.clone()));
    }
}

async fn answer(mut stream: TcpStream, asked: Arc<AtomicUsize>) {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let Ok(byte) = stream.read_u8().await else {
            return;
        };
        head.push(byte);
    }
    let head = String::from_utf8(head).unwrap().to_lowercase();
    let length = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "));
    let mut body = vec![0; length.map_or(0, |length| length.parse().unwrap())];
    stream.read_exact(&mut body).await.unwrap();
    asked.fetch_add(1, Ordering::SeqCst);
    let text = json!({"text": SPOKEN}).to_string();
    let answer = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    );
    let _ = stream.write_all(answer.as_bytes()).await;
}

impl World {
    async fn custom() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let asked: Arc<AtomicUsize> = Arc::default();
        tokio::spawn(hears(listener, asked.clone()));
        let folder = tempfile::tempdir().unwrap();
        let data = folder.path().join("data");
        let mut settings = Settings::default();
        settings.intent.stt.provider = SttProvider::CustomOffline;
        settings.intent.stt.custom.endpoint = format!("http://{address}/v1");
        settings.intent.stt.custom.model = "stand-in".to_owned();
        Self::new(folder, &data, settings, asked).await
    }

    async fn new(
        folder: tempfile::TempDir,
        data: &Path,
        mut settings: Settings,
        asked: Arc<AtomicUsize>,
    ) -> Self {
        let clock = Clock::default();
        let http = HttpClients::new();
        let actions = folder.path().join("actions.json");
        fs::write(&actions, "{}").unwrap();
        settings.intent.voice_input.enabled = true;
        settings.intent.voice_input.sound_muted = true;
        let (settings, watched) = watch::channel(Arc::new(settings));
        let mut setup = models::Setup::new(http.clone(), "en");
        setup.data = data.to_owned();
        let (models, _) = models::start(setup);
        let open: Arc<AtomicUsize> = Arc::default();
        let most: Arc<AtomicUsize> = Arc::default();
        let blocks: Arc<AtomicUsize> = Arc::default();
        let gap: Arc<AtomicBool> = Arc::default();
        let microphone = Microphone::start(microphone::Setup {
            choice: Choice::saved("", ""),
            clock,
            microphones: Arc::new(Counted {
                gap: gap.clone(),
                inner: microphone::from_environment(),
                open: open.clone(),
                most: most.clone(),
                blocks: blocks.clone(),
            }),
        });
        let programs = Programs::from_environment();
        let tools = Tools {
            clock,
            models: models.clone(),
            local: local::start(Arc::new(models), programs, clock),
            http,
            microphone: microphone.clone(),
            ears: Ears::new(EarFiles::from_environment(), clock),
            free_tiers: FreeTiers::default(),
        };
        let written = Written::default();
        let record = {
            let written = written.clone();
            move |heard: Option<&str>, facts: &str| {
                let heard = heard.map(str::to_owned);
                written.lock().unwrap().push((heard, facts.to_owned()));
            }
        };
        let itself = std::env::current_exe().unwrap();
        let words = [itself.as_path(), Path::new("wrist"), folder.path()];
        let command = words.map(|word| word.to_str().unwrap().to_owned());
        let (voice, reports) = start(Setup {
            settings: watched,
            tools: tools.clone(),
            secrets: SecretStore::with_backend(Backend::EncryptedFile {
                path: folder.path().join("secrets.json"),
                passphrase: Secret::from("test".to_owned()),
            }),
            trial_keys: Arc::new(Unanswered),
            record: Box::new(record),
            program: Program {
                command: command.to_vec(),
                actions,
            },
        });
        let mut world = Self {
            happened: Vec::new(),
            gap,
            folder,
            status: voice.watch(),
            voice,
            reports,
            settings,
            written,
            tools,
            microphone,
            open,
            most,
            blocks,
            asked,
        };
        world.until(|status| status.available).await;
        world
    }

    fn act(&self, act: &str) {
        append(&self.folder.path().join("acts"), act);
    }

    async fn until(&mut self, reached: impl Fn(&Status) -> bool) -> Status {
        let met = timeout(PATIENCE, self.status.wait_for(|status| reached(status))).await;
        match met {
            Ok(status) => status.unwrap().clone(),
            Err(_) => panic!(
                "{:?}\n{}",
                self.voice.watch().borrow(),
                LOGGED.lock().unwrap()
            ),
        }
    }

    async fn report(&mut self) -> Report {
        loop {
            let report = timeout(PATIENCE, self.reports.recv()).await;
            match report.expect("no report came").unwrap() {
                Report::Happened(happened) => self.happened.push(happened),
                report => return report,
            }
        }
    }

    async fn speak(&mut self, held: Duration) {
        self.act("hold");
        self.until(|status| status.phase == VoicePhase::Listening)
            .await;
        sleep(held).await;
        self.act("release");
    }

    fn taps(&self) -> Vec<String> {
        let taps = fs::read_to_string(self.folder.path().join("taps")).unwrap_or_default();
        let taps = taps.lines().map(|tap| {
            let tap: serde_json::Value = serde_json::from_str(tap).unwrap();
            assert_eq!(tap["type"], "haptic");
            tap["cue"].as_str().unwrap().to_owned()
        });
        taps.collect()
    }

    async fn close(self) {
        within("voice control closes", self.voice.close()).await;
        within("nobody listens any more", self.microphone.released()).await;
        reached("every device is closed", || {
            self.open.load(Ordering::SeqCst) == 0
        })
        .await;
        assert!(
            self.most.load(Ordering::SeqCst) <= 1,
            "two devices were open"
        );
    }
}

fn applied(goal: Goal) -> Receipt {
    Receipt {
        status: Done::Applied,
        reason: None,
        goals: vec![GoalReceipt {
            goal,
            status: Done::Applied,
            reason: None,
            switches: vec![SwitchReceipt {
                control: Control::Captions,
                on: false,
                status: Done::Applied,
                reason: None,
            }],
            observed: None,
        }],
    }
}

async fn a_spoken_command_is_carried_out() {
    let mut world = World::custom().await;
    world.speak(Duration::from_millis(1_500)).await;
    let Report::Began(turn) = world.report().await else {
        panic!("a command began otherwise");
    };
    let Report::Run(plan) = world.report().await else {
        panic!("nothing was understood");
    };
    let hide = Goal::Switch(Control::Captions, false);
    assert_eq!((plan.turn, &plan.wanted.goals[..]), (turn, &[hide][..]));
    let kinds: Vec<_> = world
        .happened
        .iter()
        .map(|happened| match happened {
            Happened::Command(last) => last.kind,
            Happened::Decision(last) => last.status,
        })
        .collect();
    let expected = [
        "capture_ready",
        "capture_ended",
        "transcript_ready",
        "accepted",
    ];
    assert_eq!(kinds, expected);
    world.voice.carried_out(turn, applied(hide));
    let status = world.until(|status| status.result.is_some()).await;
    let shown = status.result.unwrap();
    assert_eq!(shown.outcome.lines[0].kind, "applied");
    assert_eq!(&*shown.heard.unwrap().0, SPOKEN);
    reached("the wrist was tapped twice", || world.taps().len() >= 2).await;
    assert_eq!(world.taps(), ["ready", "applied"]);
    let written = world.written.lock().unwrap().clone();
    let [(heard, facts)] = &written[..] else {
        panic!("{written:?}");
    };
    assert_eq!(heard.as_deref(), Some(SPOKEN));
    let told = [
        "turn=1.1 result=applied decided_by=local goals=toggle_captions(false):applied speak_ms=",
        " recognize_ms=",
        " decide_ms=",
        " execute_ms=",
        " recognizer=custom_offline audio_ms=",
        " level_db=",
        " peak_db=",
    ];
    let places: Vec<_> = told.iter().map(|told| facts.find(told)).collect();
    assert!(
        places.iter().all(Option::is_some) && places.is_sorted(),
        "{facts}"
    );
    assert_eq!(world.asked.load(Ordering::SeqCst), 1);
    reached("the microphone closes after the command", || {
        world.open.load(Ordering::SeqCst) == 0
    })
    .await;
    world.close().await;
}

type Heard = Vec<(Instant, Option<Interruption>)>;

struct Talk {
    over: Arc<AtomicBool>,
    told: watch::Receiver<Heard>,
    talking: std::thread::JoinHandle<()>,
}

impl Talk {
    async fn on(microphone: &Microphone) -> Self {
        let mut talk = microphone.open(Purpose::Talk).await.unwrap();
        let over = Arc::new(AtomicBool::new(false));
        let ended = over.clone();
        let (tell, told) = watch::channel(Heard::new());
        let talking = std::thread::spawn(move || {
            while !ended.load(Ordering::SeqCst) {
                let why = match talk.next(Duration::from_millis(50)) {
                    Arrival::Sound(_) => None,
                    Arrival::Interrupted(why) => Some(why),
                    Arrival::Nothing => continue,
                    Arrival::Ended(failure) => panic!("talk ended: {failure:?}"),
                };
                tell.send_modify(|told| told.push((Instant::now(), why)));
            }
        });
        let mut talk = Self {
            over,
            told,
            talking,
        };
        talk.until("talk hears", |told| !told.is_empty()).await;
        talk
    }

    async fn until(&mut self, what: &str, reached: impl Fn(&Heard) -> bool) {
        let told = within(what, self.told.wait_for(|told| reached(told))).await;
        assert!(told.is_ok(), "talk ended before: {what}");
    }

    async fn heard_after_the_gap(mut self) -> Heard {
        self.until("talk hears again", |told| {
            let gap = told.iter().position(|(_, why)| why.is_some());
            gap.is_some_and(|gap| told.len() > gap + SOME_BLOCKS)
        })
        .await;
        self.over.store(true, Ordering::SeqCst);
        self.talking.join().unwrap();
        self.told.borrow().clone()
    }
}

async fn talk_goes_on_after_a_command() {
    let mut world = World::custom().await;
    let talk = Talk::on(&world.microphone).await;
    world.speak(Duration::from_millis(1_500)).await;
    let released = Instant::now();
    assert!(matches!(world.report().await, Report::Began(_)));
    assert!(matches!(world.report().await, Report::Run(_)));
    let told = talk.heard_after_the_gap().await;
    let gap = told.iter().position(|(_, why)| why.is_some()).unwrap();
    assert_eq!(told[gap].1, Some(Interruption::HandedOver));
    assert!(told[gap + 1..].iter().all(|(_, why)| why.is_none()));
    let back = told[gap + 1].0;
    let (lent, returned) = (back - told[gap].0, back - released);
    assert!(lent > Duration::from_millis(1_400), "{lent:?}");
    assert!(returned < Duration::from_millis(1_000), "{returned:?}");
    println!("talk hears again {} ms after release", returned.as_millis());
    world.close().await;
}

async fn talk_hears_nothing_of_a_button_that_stays_down() {
    let mut world = World::custom().await;
    let talk = Talk::on(&world.microphone).await;
    world.act("hold");
    world
        .until(|status| status.phase == VoicePhase::Listening)
        .await;
    world.act("limit");
    world.until(|status| status.state == "cancelled").await;
    let sounded = world.blocks.load(Ordering::SeqCst) + SOME_BLOCKS;
    reached("the microphone hears while the button is down", || {
        world.blocks.load(Ordering::SeqCst) >= sounded
    })
    .await;
    let before = Instant::now();
    world.act("free");
    world.until(|status| status.state == "rearmed").await;
    let told = talk.heard_after_the_gap().await;
    let gap = told.iter().position(|(_, why)| why.is_some()).unwrap();
    assert_eq!(told[gap].1, Some(Interruption::HandedOver));
    assert!(
        told[gap + 1..]
            .iter()
            .all(|(at, why)| *at > before && why.is_none())
    );
    world.close().await;
}

async fn a_reserved_microphone_ends_the_command() {
    let mut world = World::custom().await;
    world.act("hold");
    world
        .until(|status| status.phase == VoicePhase::Listening)
        .await;
    assert_eq!(world.open.load(Ordering::SeqCst), 1);
    world.voice.reserve_microphone(true).await;
    let settings = world.settings.borrow().clone();
    let ear = ear(
        &settings,
        Channel::Own,
        &Hearer::new(&settings, Channel::Own),
    );
    let choice = Choice::saved("", "");
    let limit = Duration::from_millis(500);
    let tried = try_microphone(&world.tools, choice, ear, limit).await;
    assert!(tried.opened);
    assert_eq!(world.open.load(Ordering::SeqCst), 0);
    let last = world.until(|status| status.last_command.is_some()).await;
    let last = last.last_command.unwrap();
    assert_eq!(last.kind, "failed");
    assert_eq!(last.reason.as_deref(), Some("microphone_failed"));
    world.act("release");
    world.until(|status| status.state == "rearmed").await;
    assert_eq!(world.asked.load(Ordering::SeqCst), 0);
    world.close().await;
}

async fn a_gap_in_the_sound_fails_the_command() {
    let mut world = World::custom().await;
    world.act("hold");
    world
        .until(|status| status.phase == VoicePhase::Listening)
        .await;
    sleep(Duration::from_millis(300)).await;
    world.gap.store(true, Ordering::SeqCst);
    let status = world.until(|status| status.result.is_some()).await;
    let last = status.last_command.unwrap();
    assert_eq!(last.kind, "failed");
    assert_eq!(last.reason.as_deref(), Some("microphone_interrupted"));
    world.act("release");
    world.until(|status| status.state == "rearmed").await;
    assert_eq!(world.asked.load(Ordering::SeqCst), 0);
    world.close().await;
}

async fn a_newer_command_stops_the_older_one() {
    let mut world = World::custom().await;
    world.speak(Duration::from_millis(700)).await;
    let Report::Began(first) = world.report().await else {
        panic!();
    };
    assert!(matches!(world.report().await, Report::Run(plan) if plan.turn == first));
    world.speak(Duration::from_millis(700)).await;
    let stop = Report::Stop {
        turn: first,
        reason: "superseded",
    };
    assert_eq!(world.report().await, stop);
    let Report::Began(second) = world.report().await else {
        panic!();
    };
    let hide = Goal::Switch(Control::Captions, false);
    world.voice.carried_out(first, applied(hide));
    assert!(matches!(world.report().await, Report::Run(plan) if plan.turn == second));
    assert!(world.status.borrow().result.is_none());
    world.voice.carried_out(second, applied(hide));
    let status = world.until(|status| status.result.is_some()).await;
    assert_eq!(status.result.unwrap().outcome.id, second.to_string());
    world.close().await;
}

async fn an_ended_program_is_started_again_when_asked() {
    let mut world = World::custom().await;
    world.act("fall over");
    let status = world.until(|status| status.state == "failed").await;
    assert_eq!(status.reason.as_deref(), Some("child_exited"));
    let status = timeout(PATIENCE, world.voice.apply()).await.unwrap();
    assert!(status.running, "{status:?}");
    let mut settings = world.settings.borrow().as_ref().clone();
    settings.intent.voice_input.enabled = false;
    world.settings.send_replace(Arc::new(settings));
    let status = timeout(PATIENCE, world.voice.apply()).await.unwrap();
    assert_eq!((status.enabled, status.state), (false, "disabled"));
    world.close().await;
}

async fn a_written_command_is_understood() {
    let world = World::custom().await;
    let decision = world.voice.interpret(SPOKEN.to_owned()).await;
    assert_eq!(
        decision.to_json(),
        json!({
            "status": "accepted", "route": "local", "reason": null,
            "settings": {
                "goals": [{"intent": "toggle_captions", "argument": false}], "omissions": [],
            },
        })
    );
    world.close().await;
}

async fn a_newer_question_replaces_the_older_one() {
    let world = World::custom().await;
    let ask = |transcript: &str| world.voice.interpret(transcript.to_owned());
    let (older, newer) = tokio::join!(ask(UNCLEAR), ask(SPOKEN));
    assert_eq!(older.verdict, Verdict::Cancelled("superseded".into()));
    assert!(matches!(newer.verdict, Verdict::Accepted(_)), "{newer:?}");
    world.close().await;
}

async fn questions_end_with_voice_control() {
    let world = World::custom().await;
    let (before, (), after) = tokio::join!(
        biased;
        world.voice.interpret(UNCLEAR.to_owned()),
        world.voice.close(),
        world.voice.interpret(SPOKEN.to_owned()),
    );
    for decision in [before, after] {
        let stopping = Verdict::Unavailable("host_stopping".into());
        assert_eq!(decision.verdict, stopping);
    }
    world.close().await;
}
