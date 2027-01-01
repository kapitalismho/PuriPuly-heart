use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use puripuly_base::{Clock, Failure};
use puripuly_gemma::{
    Completion, Files, Found, GemmaHandle, Model, Prefix, Program, Programs, Selection, Setup,
    Stage, Trouble, Waiting,
};
use puripuly_models::{Catalog, Hubs, ModelsHandle, Package, Status};
use puripuly_network::HttpClients;
use quint_connect::{Config, Driver, State, Step, quint_run, switch};
use serde::Deserialize;
use tokio::runtime::{Builder, Runtime};

#[derive(Clone, Default)]
struct Loading {
    told: Arc<Mutex<Vec<String>>>,
}

impl Loading {
    fn note(&self, line: String) {
        self.told.lock().expect("notes").push(line);
    }

    fn told(&self) -> Vec<String> {
        std::mem::take(&mut self.told.lock().expect("notes"))
    }
}

impl Files for Loading {
    fn model(&self, model: Model, download: bool) -> Waiting<Result<PathBuf, Trouble>> {
        self.note(format!("{model:?} {download}"));
        Box::pin(std::future::pending())
    }

    fn cuda(&self, _: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
        Box::pin(std::future::pending())
    }

    fn stop(&self, package: Package, for_good: bool) {
        let how = if for_good { "discard" } else { "keep" };
        self.note(format!("{how} {package:?}"));
    }

    fn progress(&self, _: Package) -> Option<Found> {
        None
    }

    fn changed(&self) -> Waiting<()> {
        Box::pin(std::future::pending())
    }
}

fn start(files: Arc<dyn Files>, data: PathBuf) -> GemmaHandle {
    let nothing = Program::with_backends_beside(PathBuf::new());
    puripuly_gemma::start(Setup {
        files,
        programs: Programs {
            cpu: nothing.clone(),
            vulkan: nothing,
        },
        data,
        clients: HttpClients::new(),
        clock: Clock::default(),
    })
}

fn prefix() -> Arc<Prefix> {
    Arc::new(Prefix {
        source: "ko".into(),
        target: "en".into(),
        system: "a".into(),
    })
}

fn large() -> Selection {
    Selection::gpu(Model::Moe26b, "auto")
}

fn prepare(gemma: &GemmaHandle, selection: Selection) {
    tokio::spawn(gemma.prepare(selection, prefix(), true));
}

async fn all_heard(gemma: &GemmaHandle) {
    let heard = gemma.vacate(Package::LlamaCuda);
    let heard = tokio::time::timeout(Duration::from_secs(5), heard).await;
    assert_eq!(heard, Ok(true));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_last_order_given_counts() {
    type Order = (&'static str, fn(&GemmaHandle), Option<Selection>);
    let orders: [Order; 6] = [
        (
            "cpu",
            |gemma| prepare(gemma, Selection::cpu()),
            Some(Selection::cpu()),
        ),
        ("large", |gemma| prepare(gemma, large()), Some(large())),
        ("cancel", |gemma| drop(gemma.cancel()), None),
        ("linger", |gemma| gemma.release(true), None),
        ("release", |gemma| gemma.release(false), None),
        ("call off", |gemma| gemma.call_off(), None),
    ];
    let mut sequences = vec![Vec::new()];
    for _ in 0..4 {
        sequences = sequences
            .iter()
            .flat_map(|before| {
                orders.iter().map(move |order| {
                    let mut now: Vec<&Order> = before.clone();
                    now.push(order);
                    now
                })
            })
            .collect();
        for sequence in &sequences {
            let gemma = start(Arc::new(Loading::default()), PathBuf::new());
            for (_, give, _) in sequence {
                give(&gemma);
            }
            all_heard(&gemma).await;
            let names: Vec<_> = sequence.iter().map(|(name, ..)| *name).collect();
            let last = sequence.last().and_then(|(.., wanted)| wanted.clone());
            assert_eq!(gemma.status().selection, last, "{names:?}");
        }
    }
}

#[tokio::test]
async fn a_download_nobody_wants_is_stopped_by_name() {
    let files = Loading::default();
    let gemma = start(Arc::new(files.clone()), PathBuf::new());
    prepare(&gemma, Selection::cpu());
    prepare(&gemma, large());
    all_heard(&gemma).await;
    assert_eq!(files.told(), ["E4b true", "keep GemmaE4b", "Moe26b true"]);
    assert!(gemma.cancel().await);
    assert_eq!(files.told(), ["discard Gemma26b"]);
    let request = gemma.with(large());
    let asked = request.translate(prefix(), "text".into(), Completion::Final);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), asked)
            .await
            .is_err()
    );
    all_heard(&gemma).await;
    assert_eq!(files.told(), ["Moe26b false"]);
}

#[tokio::test]
async fn whoever_is_called_off_is_told_so() {
    let gemma = start(Arc::new(Loading::default()), PathBuf::new());
    let first = gemma.prepare(Selection::cpu(), prefix(), true);
    let second = gemma.prepare(large(), prefix(), true);
    drop(gemma.cancel());
    let third = gemma.prepare(large(), prefix(), true);
    gemma.release(false);
    let told = async { (first.await, second.await, third.await) };
    let told = tokio::time::timeout(Duration::from_secs(5), told).await;
    let (first, second, third) = told.expect("every order is answered");
    for (preparing, reason) in [
        (first, "superseded"),
        (second, "cancelled"),
        (third, "released"),
    ] {
        let failure: Failure = preparing.expect_err("called off");
        assert_eq!(failure.code, "model_assets.cancelled");
        assert_eq!(failure.fields["reason"], reason);
    }
}

async fn until(models: &ModelsHandle, package: Package, loads: bool) {
    let mut watched = models.watch();
    let wait = watched.wait_for(|now| {
        let status = now.of(package).status;
        matches!(status, Status::Downloading { .. } | Status::Preparing) == loads
    });
    let found = tokio::time::timeout(Duration::from_secs(5), wait).await;
    assert!(
        found.is_ok_and(|found| found.is_ok()),
        "{package:?} {loads}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_models_stop_loading_what_was_called_off() {
    let silent = TcpListener::bind(("127.0.0.1", 0)).expect("a port");
    let hub = format!("http://{}", silent.local_addr().expect("an address"));
    let folder = tempfile::tempdir().expect("a folder");
    let (models, _releases) = puripuly_models::start(puripuly_models::Setup {
        data: folder.path().to_owned(),
        clients: HttpClients::new(),
        locale: "en".into(),
        catalog: Catalog {
            hubs: Hubs {
                hugging_face: hub.clone(),
                mirror: hub.clone(),
                modelscope: hub,
            },
            ..Catalog::default()
        },
    });
    let gemma = start(Arc::new(models.clone()), folder.path().to_owned());
    prepare(&gemma, Selection::cpu());
    until(&models, Package::GemmaE4b, true).await;
    prepare(&gemma, large());
    until(&models, Package::GemmaE4b, false).await;
    until(&models, Package::Gemma26b, true).await;
    assert!(gemma.cancel().await);
    until(&models, Package::Gemma26b, false).await;
    assert_eq!(gemma.status().stage, Stage::Cancelled);
    prepare(&gemma, Selection::cpu());
    until(&models, Package::GemmaE4b, true).await;
    prepare(&gemma, Selection::gpu(Model::E4b, "auto"));
    all_heard(&gemma).await;
    until(&models, Package::GemmaE4b, true).await;
    gemma.call_off();
    until(&models, Package::GemmaE4b, false).await;

    let users = models.clone();
    let download = tokio::spawn(async move { users.download(Package::GemmaE4b, None).await });
    until(&models, Package::GemmaE4b, true).await;
    for let_go in [|gemma| gemma.release(false), GemmaHandle::call_off] as [fn(&GemmaHandle); 2] {
        prepare(&gemma, Selection::cpu());
        while !matches!(gemma.status().stage, Stage::Downloading { .. }) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let_go(&gemma);
        all_heard(&gemma).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        until(&models, Package::GemmaE4b, true).await;
        assert!(!download.is_finished());
    }
    assert!(models.cancel(Package::GemmaE4b).await);
    let ended = download.await.expect("an answer");
    assert_eq!(ended.expect_err("cancelled").code, "cancelled");
    models.close().await;
}

struct Orders {
    runtime: Runtime,
    gemma: GemmaHandle,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Wish {
    wanted: String,
}

impl State<Orders> for Wish {
    fn from_driver(orders: &Orders) -> quint_connect::Result<Self> {
        let wanted = match &orders.gemma.status().selection {
            Some(wanted) if *wanted == Selection::cpu() => "small",
            Some(_) => "large",
            None => "nothing",
        };
        Ok(Self {
            wanted: wanted.to_owned(),
        })
    }
}

impl Orders {
    fn new() -> Self {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        let gemma = runtime.block_on(async { start(Arc::new(Loading::default()), PathBuf::new()) });
        Self { runtime, gemma }
    }

    fn order(&self, order: &str) {
        let _inside = self.runtime.enter();
        match order {
            "small" => prepare(&self.gemma, Selection::cpu()),
            "large" => prepare(&self.gemma, large()),
            "cancel" => drop(self.gemma.cancel()),
            "stop" => self.gemma.release(false),
            "call off" => self.gemma.call_off(),
            _ => self.gemma.release(true),
        }
    }
}

impl Driver for Orders {
    type State = Wish;

    fn config() -> Config {
        Config {
            state: &["seen"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> quint_connect::Result {
        switch!(step {
            init => *self = Orders::new(),
            userOrders(order: String) => self.order(&order),
            everybodyListens => {
                self.runtime.block_on(all_heard(&self.gemma));
            },
        })
    }
}

#[quint_run(
    spec = "spec/gemma.qnt",
    main = "orders",
    max_samples = 200,
    max_steps = 20
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn orders_arrive_as_they_were_given() -> impl Driver {
    Orders::new()
}
