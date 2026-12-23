use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_base::{Channel, Clock, Text};
use puripuly_gemma::{Files, Found, Model, Selection, Setup, Trouble, Waiting};
use puripuly_models::Package;
use puripuly_translation::*;
use serde_json::json;

struct Installed(PathBuf);
impl Files for Installed {
    fn model(&self, _: Model, _: bool) -> Waiting<Result<PathBuf, Trouble>> {
        let folder = self.0.clone();
        Box::pin(async move { Ok(folder) })
    }
    fn cuda(&self, _: bool) -> Waiting<Result<Option<PathBuf>, Trouble>> {
        Box::pin(async { Ok(None) })
    }
    fn stop(&self, _: Package) {}
    fn progress(&self, _: Package) -> Option<Found> {
        None
    }
    fn changed(&self) -> Waiting<()> {
        Box::pin(std::future::pending())
    }
}
struct Stderr;
impl log::Log for Stderr {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.target().starts_with("puripuly")
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("{}", r.args());
        }
    }
    fn flush(&self) {}
}

fn request(text: &str) -> Request {
    Request {
        channel: Channel::Own,
        kind: Kind::Final,
        neighbours: Neighbours::default(),
        source: Text {
            text: text.into(),
            language: "ko".into(),
        },
        target_language: "en".into(),
        context: Vec::new(),
        prompt: None,
        participants: None,
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    log::set_logger(&Stderr).unwrap();
    log::set_max_level(log::LevelFilter::Info);
    let (models, data, lines, backend) = (&args[0], &args[1], &args[2], &args[3]);
    let lines: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(lines).unwrap()).unwrap();
    let selection = if backend == "cpu" {
        Selection::cpu()
    } else {
        Selection::gpu(Model::E4b, "auto")
    };
    let prefix = gemma_prefix(&request("")).unwrap();
    std::fs::write(
        PathBuf::from(data).join("system.txt"),
        prefix.system.as_bytes(),
    )
    .unwrap();
    let setup = Setup {
        data: data.into(),
        ..Setup::new(
            Arc::new(Installed(models.into())),
            HttpClients::new(),
            Clock::default(),
        )
    };
    let handle = puripuly_gemma::start(setup);
    let began = Instant::now();
    handle
        .prepare(selection.clone(), prefix, true)
        .await
        .unwrap();
    let prepared = began.elapsed().as_millis();
    let translator =
        Translator::on_gemma(handle.with(selection), Arc::new(|f, _| eprintln!("{f}")));
    let mut rows = Vec::new();
    for line in &lines {
        let began = Instant::now();
        let answer = translator.translate(request(line)).await.unwrap();
        rows.push(json!({"ms": began.elapsed().as_millis() as u64, "text": &*answer.text}));
    }
    let long = lines.join(" ").repeat(4);
    let mut after_cancel = Vec::new();
    for wait in [0, 20, 60, 150, 400, 900].repeat(4) {
        eprintln!("T == {wait}");
        let cut = tokio::time::timeout(
            Duration::from_millis(wait),
            translator.translate(request(&long)),
        )
        .await;
        assert!(cut.is_err());
        let began = Instant::now();
        translator.translate(request(&lines[0])).await.unwrap();
        after_cancel.push(json!([wait, began.elapsed().as_millis() as u64]));
    }
    let pairs = {
        let began = Instant::now();
        let (a, b) = tokio::join!(
            translator.translate(request(&lines[1])),
            translator.translate(request(&lines[2]))
        );
        a.unwrap();
        b.unwrap();
        began.elapsed().as_millis() as u64
    };
    let began = Instant::now();
    handle.close().await;
    println!(
        "{}",
        json!({"prepare_ms": prepared as u64, "rows": rows, "after_cancel": after_cancel,
        "two_at_once_ms": pairs, "close_ms": began.elapsed().as_millis() as u64})
    );
}
