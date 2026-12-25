mod facts;
mod lines;
mod newcomer;
mod stage;

use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Args;
use puripuly_base::{Clock, Failure, FailureCategory};
use puripuly_messages::{Map, SetupResult};
use puripuly_network::HttpClients;
use puripuly_puri::{Done, Puri, Report, Setup, contract};
use puripuly_relay::{Access, Prompt, Relay};
use puripuly_secrets::Secret;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::watch;
use uuid::Uuid;

use lines::{Shown, say};
use newcomer::Newcomer;
use stage::Stage;

#[derive(Clone, Debug, Args)]
#[command(
    long_about = "Hold one conversation with Puri against a pretended app, for tests and benchmarks.\n\nEach line of standard input is a JSON object {\"do\": ...} and each line of standard output {\"event\": ...}. \"open\" names the language and the addresses of Relay and Broker. What Puri asks of the app arrives as {\"event\": \"request\", \"id\": N, ...} and is answered with {\"do\": \"answer\", \"id\": N, \"result\": ...}. Nothing is read from or written to the user's profile."
)]
pub struct Arguments {
    #[arg(
        long,
        help = "Print the default settings, the names of settings, services and tools, and end"
    )]
    pub facts: bool,
}

#[derive(Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
enum Asked {
    Open {
        locale: String,
        relay: String,
        broker: String,
        log: String,
    },
    Answer {
        id: u64,
        #[serde(flatten)]
        answer: stage::Answer,
    },
    Happened {
        event: Map,
    },
    Send {
        id: u64,
        text: String,
    },
    Confirm {
        id: u64,
        card: String,
    },
    Dismiss {
        id: u64,
        card: String,
    },
    EnterKey {
        id: u64,
        card: String,
        value: String,
    },
    SendReport {
        id: u64,
        card: String,
    },
    OpenSetup {
        id: u64,
        card: String,
    },
    KeyChecked {
        provider: String,
        code: Option<String>,
    },
    Classify {
        id: u64,
        input: Vec<Value>,
        seconds: f64,
    },
    Decide {
        id: u64,
        answer: Map,
    },
    Archive {
        id: u64,
    },
    Close,
}

struct Rehearsal {
    puri: Puri,
    relay: Relay,
    reports: UnboundedReceiver<Report>,
    chat: watch::Receiver<Arc<puripuly_puri::Chat>>,
    shown: Shown,
}

pub fn run(arguments: Arguments) -> i32 {
    if arguments.facts {
        println!("{}", facts::facts());
        return 0;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build();
    match runtime {
        Ok(runtime) => runtime.block_on(rehearse(lines::read())),
        Err(_) => 1,
    }
}

async fn rehearse(mut asked: UnboundedReceiver<Result<Asked, String>>) -> i32 {
    let stage = Arc::new(Stage::default());
    let (done, mut finished) = mpsc::unbounded_channel();
    let mut open: Option<Rehearsal> = None;
    let mut code = 0;
    loop {
        let line = match &mut open {
            Some(rehearsal) => {
                tokio::select! {
                    biased;
                    Some(report) = rehearsal.reports.recv() => {
                        lines::report(report);
                        continue;
                    }
                    Ok(()) = rehearsal.chat.changed() => {
                        let chat = rehearsal.chat.borrow_and_update().clone();
                        rehearsal.shown.tell(&chat);
                        continue;
                    }
                    Some(line) = finished.recv() => {
                        say(line);
                        continue;
                    }
                    line = asked.recv() => line,
                }
            }
            None => {
                tokio::select! {
                    biased;
                    Some(line) = finished.recv() => {
                        say(line);
                        continue;
                    }
                    line = asked.recv() => line,
                }
            }
        };
        let asked = match line {
            Some(Ok(Asked::Close)) | None => break,
            Some(Ok(asked)) => asked,
            Some(Err(error)) => {
                say(json!({ "event": "refused", "reason": error }));
                code = 1;
                break;
            }
        };
        if let Asked::Open {
            locale,
            relay,
            broker,
            log,
        } = asked
        {
            match begin(&stage, locale, &relay, broker, log).await {
                Ok((rehearsal, id)) => {
                    rehearsal.puri.prepare();
                    open = Some(rehearsal);
                    say(json!({ "event": "open", "installation_id": id }));
                }
                Err(failure) => {
                    say(json!({ "event": "refused", "reason": failure.code }));
                    code = 1;
                    break;
                }
            }
            continue;
        }
        ask(asked, open.as_ref(), &stage, &done);
    }
    if let Some(rehearsal) = open {
        rehearsal.puri.close().await;
    }
    code
}

async fn begin(
    stage: &Arc<Stage>,
    locale: String,
    relay: &str,
    broker: String,
    log: String,
) -> Result<(Rehearsal, String), Failure> {
    let newcomer = Newcomer::arrive().await?;
    let id = newcomer.id();
    let access = Access::new(HttpClients::new(), Arc::new(newcomer), broker, true);
    let relay = Relay::new(access, relay, true).ok_or_else(|| {
        let category = FailureCategory::InvalidInput;
        Failure::new("rehearse", "open", "relay_address_invalid", category)
    })?;
    stage.set(&locale, log);
    let (puri, reports) = puripuly_puri::start(Setup {
        app: stage.clone(),
        relay: Some(relay.clone()),
        clock: Clock::default(),
    });
    let rehearsal = Rehearsal {
        chat: puri.watch(),
        shown: Shown::new(locale),
        puri,
        relay,
        reports,
    };
    Ok((rehearsal, id))
}

fn ask(asked: Asked, open: Option<&Rehearsal>, stage: &Arc<Stage>, done: &UnboundedSender<Value>) {
    match asked {
        Asked::Answer { id, answer } => return stage.answer(id, answer),
        Asked::Happened { event } => return stage.happen(event),
        Asked::Decide { id, answer } => {
            say(json!({ "event": "done", "id": id, "result": contract::decision(&answer) }));
            return;
        }
        _ => {}
    }
    let Some(rehearsal) = open else {
        say(json!({ "event": "refused", "reason": "not_open" }));
        return;
    };
    let puri = rehearsal.puri.clone();
    let (id, work): (u64, Work) = match asked {
        Asked::Send { id, text } => (
            id,
            Box::pin(async move { outcome(puri.send(text, None).await) }),
        ),
        Asked::Confirm { id, card } => (
            id,
            Box::pin(async move { outcome(puri.confirm(card).await) }),
        ),
        Asked::Dismiss { id, card } => (
            id,
            Box::pin(async move { outcome(puri.dismiss(card).await) }),
        ),
        Asked::EnterKey { id, card, value } => {
            let value = Secret::from(value);
            let entered = async move { outcome(puri.enter_key(card, value).await) };
            (id, Box::pin(entered))
        }
        Asked::SendReport { id, card } => (
            id,
            Box::pin(async move { outcome(puri.send_report(card).await) }),
        ),
        Asked::OpenSetup { id, card } => (
            id,
            Box::pin(async move { opened(puri.open_setup(card).await) }),
        ),
        Asked::Archive { id } => (
            id,
            Box::pin(async move { Value::from(puri.archive().await) }),
        ),
        Asked::Classify { id, input, seconds } => {
            let relay = rehearsal.relay.clone();
            let within = Duration::try_from_secs_f64(seconds).unwrap_or_default();
            let classified = async move { classified(&relay, &input, within).await };
            (id, Box::pin(classified))
        }
        Asked::KeyChecked { provider, code } => {
            puri.key_checked(&provider, stage::checked(code));
            return;
        }
        Asked::Answer { .. }
        | Asked::Happened { .. }
        | Asked::Decide { .. }
        | Asked::Open { .. }
        | Asked::Close => return,
    };
    let done = done.clone();
    tokio::spawn(async move {
        let result = work.await;
        let _ = done.send(json!({ "event": "done", "id": id, "result": result }));
    });
}

type Work = std::pin::Pin<Box<dyn Future<Output = Value> + Send>>;

fn outcome(done: Done) -> Value {
    json!({ "status": done.status, "code": done.code })
}

fn opened(opened: Result<SetupResult, Done>) -> Value {
    match opened {
        Ok(result) => json!({ "status": "opened", "url": result.url, "sign_in": result.sign_in }),
        Err(done) => outcome(done),
    }
}

async fn classified(relay: &Relay, input: &[Value], within: Duration) -> Value {
    if let Err(failure) = relay.access().token().await {
        return json!({ "status": "failed", "code": failure.problem.as_str(), "elapsed_seconds": 0 });
    }
    let started = Instant::now();
    let prompt = Prompt::new(Uuid::new_v4().simple().to_string());
    let asked = tokio::time::timeout(within, relay.classify(&prompt, input)).await;
    let mut told = match asked {
        Ok(Ok(_)) => json!({ "status": "completed" }),
        Ok(Err(failure)) => json!({ "status": "failed", "code": failure.problem.as_str() }),
        Err(_) => json!({ "status": "timeout", "code": "classify_timeout" }),
    };
    told["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
    told
}
