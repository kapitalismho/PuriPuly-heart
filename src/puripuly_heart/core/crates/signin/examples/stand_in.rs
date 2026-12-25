use std::sync::Arc;

use puripuly_base::{Channel, Text};
use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_signin::chatgpt::{ChatGptHandle, Setup};
use puripuly_signin::{chatgpt, openrouter};
use puripuly_translation::{Kind, Neighbours, Readiness, Request, Translator, message};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::task::JoinHandle;

fn show(url: &str) -> bool {
    println!("url {url}");
    true
}

fn request(line: &str) -> Request {
    Request {
        channel: Channel::Own,
        kind: Kind::Final,
        neighbours: Neighbours::default(),
        source: Text {
            text: line.into(),
            language: "ko".into(),
        },
        target_language: "en".into(),
        context: Vec::new(),
        prompt: None,
        participants: None,
        speaker: None,
    }
}

async fn chatgpt_in(handle: ChatGptHandle) {
    match handle.sign_in("ko", show, || true).await {
        Ok(done) => {
            let email = handle.watch().borrow().email.clone();
            println!("in ok first={} email={email:?}", done.first);
        }
        Err(failed) => println!("in {}", failed.code),
    }
}

async fn openrouter_in(http: HttpClients) {
    match openrouter::sign_in(&http, "ko", show).await {
        Ok(key) => println!("in ok blank={}", key.is_blank()),
        Err(failure) => println!("in {}", message(&failure).id),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let file = std::env::args().nth(1).expect("the file of the secrets");
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: file.into(),
        passphrase: Secret::from(std::env::var("PURIPULY_HEART_SECRETS_PASSPHRASE")?),
    });
    let http = HttpClients::new();
    let setup = Setup {
        secrets,
        http: http.clone(),
    };
    let (handle, mut reports) = chatgpt::start(setup);
    tokio::spawn(async move {
        while let Some(report) = reports.recv().await {
            println!("report {:?} {:?}", report.disposition, report.failure);
        }
    });
    let translator = Translator::on_chatgpt(
        http.clone(),
        Arc::new(handle.clone()),
        Arc::new(|failure, disposition| println!("told {disposition:?} {failure:?}")),
    );
    let mut signing_in: Option<JoinHandle<()>> = None;
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    println!("ready");
    while let Some(line) = lines.next_line().await? {
        let (command, rest) = line.split_once(' ').unwrap_or((&line, ""));
        match command {
            "chatgpt" => signing_in = Some(tokio::spawn(chatgpt_in(handle.clone()))),
            "openrouter" => signing_in = Some(tokio::spawn(openrouter_in(http.clone()))),
            "cancel" => {
                if let Some(running) = signing_in.take() {
                    running.abort();
                    let _ = running.await;
                }
                println!("cancelled");
            }
            "on" => {
                translator.keep_ready(Readiness::Active);
                println!("on");
            }
            "translate" => match translator.translate(request(rest)).await {
                Ok(answer) => println!("translated {}", answer.text),
                Err(failure) => println!("failed {} {failure:?}", message(&failure).id),
            },
            "status" => println!("status {:?}", *handle.watch().borrow()),
            "out" => println!("out {:?}", handle.sign_out().await),
            _ => break,
        }
    }
    handle.close().await;
    println!("closed");
    Ok(())
}
