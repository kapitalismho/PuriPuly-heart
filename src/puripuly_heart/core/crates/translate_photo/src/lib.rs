mod answer;
mod ask;
mod show;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Args;
use puripuly_base::Clock;
use puripuly_network::HttpClients;
use puripuly_photo::{AccessTokens, PhotoHandle, contract};
use puripuly_secrets::SecretStore;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};

use ask::Services;

#[derive(Clone, Debug, Args)]
#[command(
    long_about = "Translate photos with the prompts, services, parser and rules of the app, for tests and benchmarks.\n\nEach line of standard input is a JSON object {\"do\": ...} and each line of standard output {\"event\": ..., \"at\": seconds since the start}. \"prompt\" tells the prompts, \"read\" reads a recorded answer into blocks, \"prepare\" names a service and \"ask\" sends it one picture, and \"show\" runs photos from offer to card in a folder of its own. The program ends with its input."
)]
pub struct Arguments {
    #[arg(
        long,
        help = "Settings file whose photo server and saved keys \"prepare\" uses; it is only read (default: the user's)"
    )]
    pub settings: Option<PathBuf>,
}

pub type SignIn = fn(SecretStore, HttpClients) -> Arc<dyn AccessTokens>;

#[derive(Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
enum Asked {
    Prompt,
    Read(answer::Recorded),
    Prepare(Box<ask::Arm>),
    Ask(ask::Photo),
    Show(show::Folder),
}

struct Teller(Clock);

impl Teller {
    fn say(&self, mut line: Value) {
        line["at"] = json!(self.0.now().0 as f64 / 1_000.0);
        let _ = writeln!(std::io::stdout().lock(), "{line}");
    }

    fn failed(&self, code: &str) {
        self.say(json!({ "event": "failed", "code": code }));
    }
}

pub fn run(arguments: Arguments, sign_in: SignIn) -> i32 {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build();
    match runtime {
        Ok(runtime) => runtime.block_on(serve(arguments, sign_in)),
        Err(_) => 1,
    }
}

async fn serve(arguments: Arguments, sign_in: SignIn) -> i32 {
    let clock = Clock::default();
    let teller = Teller(clock);
    let mut services = Services::new(arguments.settings, sign_in);
    let mut shown: Option<PhotoHandle> = None;
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut code = 0;
    while let Ok(Some(line)) = lines.next_line().await {
        let asked = match serde_json::from_str(&line) {
            Ok(asked) => asked,
            Err(error) => {
                teller.say(json!({ "event": "refused", "reason": error.to_string() }));
                code = 1;
                break;
            }
        };
        match asked {
            Asked::Prompt => teller.say(json!({ "event": "prompt", "contract": contract() })),
            Asked::Read(recorded) => teller.say(answer::read(&recorded)),
            Asked::Prepare(arm) => match services.prepare(*arm).await {
                Ok(ready) => teller.say(ready),
                Err(code) => teller.failed(code),
            },
            Asked::Ask(photo) => services.ask(photo, &teller).await,
            Asked::Show(folder) => {
                let photos = show::start(folder, clock, sign_in).await;
                teller.say(json!({ "event": "watching" }));
                shown = Some(photos);
            }
        }
    }
    if let Some(photos) = shown {
        photos.close().await;
    }
    code
}
