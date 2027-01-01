mod stand_in;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_base::{Clock, Failure};
use puripuly_gemma::{
    Completion, Files, Found, Gemma, GemmaHandle, Model, Prefix, Program, Programs, Reason, Reply,
    Route, Selection, Setup, Stage, Trouble, Waiting,
};
use puripuly_models::Package;
use puripuly_network::HttpClients;
use tempfile::TempDir;

use crate::stand_in::{alone, program};

const HOSTILE: [&str; 10] = [
    "LLAMA_ARG_CTX_SIZE",
    "CUDA_VISIBLE_DEVICES",
    "GGML_CUDA_NO_PINNED",
    "GGML_VK_VISIBLE_DEVICES",
    "HF_TOKEN",
    "GGML_BACKEND_PATH",
    "TRANSCRIBE_BACKENDS",
    "PURIPULY_ASR_CUDA_DIR",
    "APPDATA",
    "PROGRAMDATA",
];
const HARMLESS: &str = "PURIPULY_STAND_IN_KEPT";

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

    async fn vacate(&self, package: Package) -> bool {
        let answer = self.handle.vacate(package);
        let answer = tokio::time::timeout(Duration::from_secs(3), answer).await;
        answer.expect("an answer to the models")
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
    let [cpu, vulkan] =
        [cpu, vulkan].map(|name| Program::with_backends_beside(program(folder, name)));
    start_programs(folder, Programs { cpu, vulkan })
}

fn start_programs(folder: &Path, programs: Programs) -> GemmaHandle {
    puripuly_gemma::start(Setup {
        files: Arc::new(Installed(folder.to_owned())),
        programs,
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
    gemma
        .translate(prefix("a"), text.to_owned(), Completion::Final)
        .await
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
    let gemma = room.handle.with(gpu());
    let early = gemma.translate(prefix("a"), "deaf work:300".into(), Completion::Early);
    tokio::select! {
        _ = early => panic!("stale completion"),
        () = room.until("complete", 1) => {}
    }
    assert_eq!(
        ask(&gemma, "replacement").await.unwrap().text,
        "[replacement]"
    );
    let other = gemma
        .translate(prefix("b"), "other".into(), Completion::Preview)
        .await
        .unwrap();
    assert_eq!(other.text, "[other]");
    let delayed = gemma.translate(prefix("a"), "late:450".into(), Completion::Early);
    tokio::select! {
        _ = delayed => panic!("answered before withdrawal"),
        () = room.until("delayed", 1) => {}
    }
    assert_eq!(ask(&gemma, "current").await.unwrap().text, "[current]");
    assert_eq!(room.count("late answer"), 1);
    assert_eq!(room.count("progress"), 3);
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
    assert!(room.vacate(Package::GemmaE4b).await);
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

async fn a_revised_draft_does_not_interrupt_the_other_channel() {
    let room = Room::new("cpu", "vulkan");
    room.handle.prepare(gpu(), prefix("a"), true).await.unwrap();
    let gemma = room.handle.with(gpu());
    let mut count = 0;
    for (old, kept) in [
        (Completion::Early, Completion::Preview),
        (Completion::Preview, Completion::Early),
    ] {
        let both = async {
            let old = gemma.translate(prefix("a"), "old work:4000".into(), old);
            let other = gemma.translate(prefix("b"), "other work:350".into(), kept);
            let revise = async {
                tokio::select! {
                    _ = old => panic!("stale completion"),
                    () = room.until("complete", count + 2) => {}
                }
                ask(&gemma, "revised").await.unwrap()
            };
            tokio::join!(revise, other)
        };
        let (current, other) = both.await;
        assert_eq!(current.text, "[revised]");
        let other = other.unwrap();
        assert_eq!(other.text, "[other work:350]");
        assert_eq!(other.completion_tokens, 2);
        count += 3;
    }
    room.until("cancelled", 2).await;
    assert_eq!(room.count("progress"), 0);
    for (text, code, starts) in [
        ("refuse", "provider.service_unavailable", 1),
        ("status:503", "provider.service_unavailable", 1),
        ("incomplete", "provider.invalid_response", 1),
        ("drop", "provider.network", 2),
    ] {
        let failure = gemma
            .translate(prefix("a"), text.into(), Completion::Early)
            .await
            .unwrap_err();
        assert_eq!(failure.code, code);
        assert_eq!(ask(&gemma, "next").await.unwrap().text, "[next]");
        assert_eq!(room.count("start"), starts);
    }
    room.handle.close().await;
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
    assert!(!room.vacate(Package::GemmaE4b).await);
    assert!(room.vacate(Package::Gemma26b).await);
    assert!(alone(&room.cache()).is_none());
    room.handle.release(true);
    assert!(room.vacate(Package::GemmaE4b).await);
    assert!(alone(&room.cache()).is_some());

    ask(&room.handle.with(gpu()), "one")
        .await
        .expect("an answer");
    let Room { folder, handle } = room;
    drop(handle);
    let cache = folder.path().join("gemma-prefix-cache");
    within(3_000, || alone(&cache).is_some(), "the server to end").await;
}

async fn a_model_is_let_go_as_soon_as_its_server_ended() {
    let room = Room::new("cpu", "slow");
    let small = room.handle.prepare(Selection::cpu(), prefix("a"), true);
    small.await.expect("ready");
    let large = Selection::gpu(Model::Moe26b, "auto");
    let large = room.handle.prepare(large, prefix("a"), true);
    assert!(room.vacate(Package::GemmaE4b).await);
    large.await.expect("ready");
    assert!(!room.vacate(Package::Gemma26b).await);
    room.handle.close().await;
    room.check();
}

async fn a_lost_request_leaves_the_one_beside_it_its_answer() {
    let room = Room::new("cpu", "vulkan");
    let gemma = room.handle.with(gpu());
    ask(&gemma, "warm").await.expect("an answer");
    for (lost, kept, starts) in [
        (Completion::Final, Completion::Final, 2),
        (Completion::Early, Completion::Preview, 3),
    ] {
        let (lost, other) = tokio::join!(
            gemma.translate(prefix("a"), "work:100 drop".into(), lost),
            gemma.translate(prefix("a"), "work:500".into(), kept),
        );
        assert_eq!(lost.unwrap_err().code, "provider.network");
        assert_eq!(other.expect("an answer").text, "[work:500]");
        assert_eq!(ask(&gemma, "next").await.unwrap().text, "[next]");
        assert_eq!(room.count("start"), starts);
    }
    room.handle.close().await;
    room.check();
}

async fn only_the_gpu_server_finds_the_vulkan_library() {
    let mut room = Room::new("cpu", "cpu");
    let cpu = Program::with_backends_beside(program(room.folder.path(), "cpu"));
    let vulkan = Program {
        server: cpu.server.clone(),
        backends: cpu.backends.join("vulkan"),
    };
    fs::create_dir(&vulkan.backends).expect("a folder");
    fs::write(vulkan.backends.join("ggml-vulkan.dll"), "").expect("a library");
    room.handle = start_programs(room.folder.path(), Programs { cpu, vulkan });
    for (selection, route, found) in [
        (Selection::cpu(), Route::Cpu, 0),
        (gpu(), Route::Vulkan, 1),
        (Selection::cpu(), Route::Cpu, 1),
    ] {
        let ready = room.handle.prepare(selection, prefix("a"), true);
        ready.await.expect("ready");
        assert_eq!(room.handle.status().route, Some(route));
        assert_eq!(room.count("finds vulkan"), found);
    }
    assert_eq!(room.count("start"), 3);
    room.handle.close().await;
    room.check();
}

async fn the_server_does_not_see_other_settings_of_llama() {
    let room = Room::new("cpu", "vulkan");
    let ready = room.handle.prepare(Selection::cpu(), prefix("a"), true);
    ready.await.expect("ready");
    let seen = fs::read_to_string(room.cache().join("environment")).expect("names");
    let seen: Vec<_> = seen.lines().map(str::to_uppercase).collect();
    for name in HOSTILE {
        assert!(!seen.iter().any(|seen| seen == name), "{name}");
    }
    assert!(seen.iter().any(|seen| seen == HARMLESS));
    room.handle.close().await;
}

async fn only_the_pinned_cuda_server_on_the_requested_gpu_passes() {
    let folder = tempfile::tempdir().unwrap();
    for (kind, name, expected) in [
        ("cuda", "Stand-in GPU", Ok((1, Some("CUDA1")))),
        ("cuda", "Other GPU", Ok((1, None))),
        ("vulkan", "Stand-in GPU", Ok((0, None))),
        ("missing", "Stand-in GPU", Err(Trouble::ServerMissing)),
        ("cuda-wrong", "Stand-in GPU", Err(Trouble::WrongVersion)),
        ("cuda-exit", "Stand-in GPU", Err(Trouble::Exited(Some(3)))),
    ] {
        let server = program(folder.path(), kind);
        let result = puripuly_gemma::probe_cuda(server.parent().unwrap(), name).await;
        assert_eq!(
            result
                .as_ref()
                .map(|probe| (probe.cuda_devices, probe.matched.as_deref())),
            expected.as_ref().copied(),
            "{kind}"
        );
    }
}

#[tokio::main]
async fn run() {
    a_prefix_is_warmed_once_and_restored_after_a_restart().await;
    a_crash_at_start_falls_back_and_a_second_one_is_told().await;
    wrong_and_missing_programs_are_not_started().await;
    a_slow_start_is_waited_for_and_can_be_given_up().await;
    a_cancelled_request_frees_its_slot_first().await;
    a_revised_draft_does_not_interrupt_the_other_channel().await;
    a_broken_answer_is_told_and_the_next_request_works().await;
    the_server_ends_with_its_owner_and_leaves_for_the_models().await;
    a_model_is_let_go_as_soon_as_its_server_ended().await;
    a_lost_request_leaves_the_one_beside_it_its_answer().await;
    only_the_gpu_server_finds_the_vulkan_library().await;
    the_server_does_not_see_other_settings_of_llama().await;
    only_the_pinned_cuda_server_on_the_requested_gpu_passes().await;
    println!("test result: ok. 13 passed");
}

fn main() {
    if !stand_in::is_asked_for() {
        for name in HOSTILE.into_iter().chain([HARMLESS]) {
            unsafe { std::env::set_var(name, "1") };
        }
        run();
    }
}
