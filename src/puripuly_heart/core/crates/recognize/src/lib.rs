mod arguments;
mod folder;
mod lines;
mod play;
mod setup;
mod show;
mod sound;

use std::io::BufRead;
use std::path::PathBuf;

use puripuly_base::{Clock, Failure};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;

pub use arguments::Arguments;
use lines::say;
use play::Player;

pub fn run(arguments: Arguments) -> i32 {
    let clock = Clock::default();
    lines::start(clock, arguments.log);
    let done = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| defect("recognize.runtime_failed", &error))
        .and_then(|runtime| runtime.block_on(recognize(arguments, clock)));
    match done {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(failure) => {
            lines::failed(None, &failure);
            1
        }
    }
}

#[derive(Deserialize)]
struct Asked {
    file: PathBuf,
    #[serde(default)]
    whole: bool,
    #[serde(default)]
    real_time: bool,
}

async fn recognize(mut arguments: Arguments, clock: Clock) -> Result<bool, Failure> {
    let mut files = files(std::mem::take(&mut arguments.files));
    let player = Player::prepare(arguments, clock).await?;
    let mut all_heard = true;
    while let Some(asked) = files.recv().await {
        match player.play(&asked).await {
            Ok(()) => say(json!({"event": "done", "file": asked.file})),
            Err(failure) => {
                all_heard = false;
                lines::failed(Some(&asked.file), &failure);
            }
        }
    }
    Ok(all_heard)
}

fn files(named: Vec<PathBuf>) -> mpsc::Receiver<Asked> {
    let (sender, receiver) = mpsc::channel(1);
    std::thread::spawn(move || {
        let lines = named.is_empty().then(|| {
            std::io::stdin()
                .lock()
                .lines()
                .map_while(Result::ok)
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    serde_json::from_str(&line)
                        .unwrap_or_else(|_| Asked::from(PathBuf::from(line.trim())))
                })
        });
        let named = named.into_iter().map(Asked::from);
        for asked in named.chain(lines.into_iter().flatten()) {
            if sender.blocking_send(asked).is_err() {
                return;
            }
        }
    });
    receiver
}

impl From<PathBuf> for Asked {
    fn from(file: PathBuf) -> Self {
        Self {
            file,
            whole: false,
            real_time: false,
        }
    }
}

fn defect(code: &str, error: &dyn std::fmt::Display) -> Failure {
    Failure::new(
        "recognize",
        "prepare",
        code,
        puripuly_base::FailureCategory::InvalidInput,
    )
    .with("detail", error.to_string())
}
