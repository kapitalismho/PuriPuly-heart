#[allow(dead_code)]
#[path = "../src/convert.rs"]
mod convert;
#[path = "../src/demand.rs"]
mod demand;
#[path = "../../gemma/tests/stand_in/mod.rs"]
mod stand_in;

use std::future::pending;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Waker};
use std::time::Duration;

use puripuly_base::{Channel, Clock, Failure};
use puripuly_gemma::{
    Files, Found, GemmaHandle, Model, Program, Programs, Selection, Setup, Stage, Status, Trouble,
    Waiting,
};
use puripuly_models::Package;
use puripuly_settings::{Settings, VoiceRoute};
use puripuly_translation::HttpClients;

use crate::demand::Demand;

struct Installed(Option<PathBuf>);

impl Files for Installed {
    fn model(&self, _: Model, _: bool) -> Waiting<Result<PathBuf, Trouble>> {
        match self.0.clone() {
            Some(folder) => Box::pin(async move { Ok(folder) }),
            None => Box::pin(pending()),
        }
    }

    fn cuda(&self, _: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
        Box::pin(async { Ok(None) })
    }

    fn stop(&self, _: Package, _: bool) {}

    fn progress(&self, _: Package) -> Option<Found> {
        None
    }

    fn changed(&self) -> Waiting<()> {
        Box::pin(pending())
    }
}

fn start(folder: Option<&Path>) -> GemmaHandle {
    start_with(folder, "cpu")
}

fn start_with(folder: Option<&Path>, cpu: &str) -> GemmaHandle {
    let program = |name: &str| {
        let server = folder.map_or_else(PathBuf::new, |folder| stand_in::program(folder, name));
        Program::with_backends_beside(server)
    };
    puripuly_gemma::start(Setup {
        files: Arc::new(Installed(folder.map(Path::to_owned))),
        programs: Programs {
            cpu: program(cpu),
            vulkan: program("vulkan"),
        },
        data: folder.map_or_else(PathBuf::new, Path::to_owned),
        clients: HttpClients::new(),
        clock: Clock::default(),
    })
}

#[derive(Clone, Copy, Debug)]
enum Change {
    Translate(bool),
    Listen(bool),
    Direct(Channel, bool),
    Choose(Option<Model>),
    Prepare,
    DropPrepare,
}

type Preparing = Pin<Box<dyn Future<Output = Result<Arc<Status>, Failure>>>>;

#[derive(Default)]
struct Wished {
    settings: Settings,
    translating: bool,
    listening: bool,
    chosen: Option<Selection>,
    preparing: Vec<Preparing>,
    held: Option<Selection>,
}

impl Wished {
    fn change(&mut self, change: Change, demand: &Demand) {
        let needed = self.needs().is_some();
        match change {
            Change::Listen(on) => {
                self.listening = on;
                demand.listens(on);
            }
            Change::Choose(model) => {
                self.chosen = model.map(|model| Selection::gpu(model, "auto"));
                demand.choose(self.chosen.clone());
            }
            Change::Translate(on) => self.translating = on,
            Change::Direct(channel, on) => {
                let route = if on {
                    VoiceRoute::GeminiLiveTranslate
                } else {
                    VoiceRoute::AsrLlm
                };
                let translation = &mut self.settings.intent.translation;
                match channel {
                    Channel::Own => translation.self_voice_route = route,
                    Channel::Peer => translation.peer_voice_route = route,
                }
            }
            Change::Prepare => {
                let demand = demand.clone();
                let mut preparing: Preparing = Box::pin(async move { demand.prepare(true).await });
                let mut context = Context::from_waker(Waker::noop());
                let answered = preparing.as_mut().poll(&mut context).is_ready();
                assert_eq!(answered, self.chosen.is_none());
                if !answered {
                    self.preparing.push(preparing);
                    self.held.clone_from(&self.chosen);
                }
            }
            Change::DropPrepare => {
                let dropped = self.preparing.pop().is_some();
                if dropped && self.preparing.is_empty() && !needed {
                    self.held = None;
                }
            }
        }
        if matches!(change, Change::Translate(_) | Change::Direct(..)) {
            demand.configure(self.settings.clone().into(), self.translating);
        }
        let needs = self.needs();
        if needed || needs.is_some() {
            self.held = needs;
        }
    }

    fn needs(&self) -> Option<Selection> {
        let translation = &self.settings.intent.translation;
        let direct = [translation.self_voice_route, translation.peer_voice_route]
            .contains(&VoiceRoute::GeminiLiveTranslate);
        let needed = self.translating || self.listening && !direct;
        self.chosen.clone().filter(|_| needed)
    }
}

async fn gemma_is_asked_for_only_while_needed_whatever_the_order() {
    let changes = [
        Change::Translate(true),
        Change::Translate(false),
        Change::Listen(true),
        Change::Listen(false),
        Change::Direct(Channel::Peer, true),
        Change::Direct(Channel::Peer, false),
        Change::Direct(Channel::Own, true),
        Change::Choose(None),
        Change::Choose(Some(Model::E4b)),
        Change::Choose(Some(Model::Moe26b)),
        Change::Prepare,
        Change::DropPrepare,
    ];
    let count = changes.len();
    for order in 0..2 * count.pow(3) {
        let sequence =
            [order, order / count, order / count.pow(2)].map(|index| changes[index % count]);
        let gemma = start(None);
        let mut wished = Wished::default();
        let demand = Demand::new(gemma.clone(), Arc::default());
        wished.change(Change::Choose(Some(Model::E4b)), &demand);
        if order >= count.pow(3) {
            wished.change(Change::Prepare, &demand);
        }
        let begun = wished.preparing.len();
        for change in sequence {
            wished.change(change, &demand);
        }
        gemma.vacate(Package::SpeechCuda).await;
        let wanted = gemma.status().selection.clone();
        assert_eq!(wanted, wished.held, "{begun} {sequence:?}");
    }
}

async fn a_prepared_gemma_stays_only_for_translation() {
    let folder = tempfile::tempdir().expect("a folder");
    let cache = folder.path().join("gemma-prefix-cache");
    std::fs::create_dir(&cache).expect("a folder");
    let ends = || stand_in::alone(&cache).is_some();
    let gemma = start(Some(folder.path()));
    let demand = Demand::new(gemma.clone(), Arc::default());

    let failure = demand.prepare(true).await.expect_err("nothing is chosen");
    assert_eq!(failure.fields["reason"], "gemma_not_selected");
    assert_eq!(gemma.status().stage, Stage::Idle);

    demand.choose(Some(Selection::cpu()));
    let left = tokio::time::timeout(Duration::from_millis(1), demand.prepare(true)).await;
    assert!(left.is_err());
    let prepared = demand.prepare(true).await.expect("ready");
    assert_eq!((prepared.stage, ends()), (Stage::Idle, true));

    demand.configure(Arc::default(), true);
    let prepared = demand.prepare(true).await.expect("ready");
    assert_eq!(prepared.serves, Some(Selection::cpu()));
    let _ = tokio::time::timeout(Duration::ZERO, demand.prepare(true)).await;
    demand.talks(true);
    gemma.vacate(Package::SpeechCuda).await;
    assert_eq!(gemma.status().serves, Some(Selection::cpu()));
    assert!(!ends());

    demand.configure(Arc::default(), false);
    assert!(gemma.vacate(Package::GemmaE4b).await);
    assert!(ends());
    let seen = std::fs::read_to_string(cache.join("seen")).expect("notes");
    assert!(!seen.contains("second server"), "{seen}");
}

async fn a_failed_start_stays_told_until_another_service_is_chosen() {
    let folder = tempfile::tempdir().expect("a folder");
    let gemma = start_with(Some(folder.path()), "missing");
    let demand = Demand::new(gemma.clone(), Arc::default());
    demand.choose(Some(Selection::cpu()));
    for _ in 0..2 {
        demand.configure(Arc::default(), true);
        let failure = demand.prepare(true).await.expect_err("no program");
        assert_eq!(failure.code, "model_assets.runtime_missing", "{failure}");
        demand.configure(Arc::default(), false);
        gemma.vacate(Package::SpeechCuda).await;
        assert_eq!(gemma.status().stage, Stage::Failed);
    }
    demand.choose(None);
    gemma.vacate(Package::SpeechCuda).await;
    assert_eq!(gemma.status().stage, Stage::Idle);
}

#[tokio::main]
async fn run() {
    gemma_is_asked_for_only_while_needed_whatever_the_order().await;
    a_prepared_gemma_stays_only_for_translation().await;
    a_failed_start_stays_told_until_another_service_is_chosen().await;
    println!("test result: ok. 3 passed");
}

fn main() {
    if !stand_in::is_asked_for() {
        run();
    }
}
