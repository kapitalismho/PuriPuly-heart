use std::io::{BufRead, Read, stdin};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Outcome, Position, Recognizer, SegmentId, SourceLanguage,
};
use puripuly_base::{Channel, Clock, Time};
use puripuly_local::{Files, Model, Packages, Programs, Waiting, start};
use puripuly_recognition::{News, Order, Service, Session};
use serde_json::{Value, json};
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(20);

struct Folder;

impl Packages for Folder {
    fn installed(&self, model: Model) -> Waiting<'_, Option<Files>> {
        Box::pin(async move {
            matches!(
                model,
                Model::CohereNano | Model::Kanaria | Model::QwenGpu | Model::CohereGpu
            )
            .then(|| Files {
                folder: PathBuf::new(),
                model: "model.gguf".into(),
            })
        })
    }

    fn damaged(&self, _: Model) {}

    fn fetch_cuda(&self) -> Waiting<'static, Option<PathBuf>> {
        Box::pin(async { None })
    }

    fn stop_fetching(&self) {}
}

fn work() {
    for line in stdin().lock().lines().map_while(Result::ok) {
        if line.starts_with(r#"{"look""#) {
            println!(
                r#"{{"gpus":[{{"device_id":"vulkan-index-0","registry_index":0,"name":"Vulkan0","description":"GPU","device_type":"gpu","memory_total_bytes":1,"memory_free_bytes":1}}]}}"#
            );
        } else if line.starts_with(r#"{"load""#) {
            println!(
                r#"{{"loaded":{{"device":{{"device_id":"stand-in"}},"backend":"stand-in"}}}}"#
            );
        }
    }
}

fn work_as_kanaria() {
    println!(r#"{{"event":"ready","protocol":2,"pid":1}}"#);
    let mut input = stdin().lock();
    let mut line = String::new();
    while input.read_line(&mut line).is_ok_and(|length| length > 0) {
        let asked: Value = serde_json::from_str(&line).expect("a line");
        line.clear();
        if asked["type"] == "recognize" {
            let mut sound = vec![0; asked["samples"].as_u64().expect("a length") as usize * 4];
            input.read_exact(&mut sound).expect("the sound");
            let words = asked["hotwords"].as_array().into_iter().flatten();
            let words: Vec<_> = words.map(|word| word["surface"].to_string()).collect();
            let text = format!("heard {}", words.join(" "));
            println!(
                "{}",
                json!({"id": asked["id"], "status": "ok", "text": text, "recognize_ms": 1.0})
            );
        }
    }
}

async fn one_session(service: &dyn Service) {
    let recognizer = Recognizer {
        provider: service.provider().into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    };
    let mut session = service.open(Channel::Own, Arc::new(recognizer), Clock::default());
    let ready = timeout(PATIENCE, session.news.recv()).await;
    assert!(matches!(ready, Ok(Some(News::Ready(_)))), "{ready:?}");
    session.orders.send(Order::Close).expect("a session");
    let released = timeout(PATIENCE, session.news.recv()).await;
    assert_eq!(released, Ok(Some(News::Released)));
}

async fn a_model_stays_until_its_channel_is_off(provider: &str, model: Model) {
    let worker = std::env::current_exe().expect("this program");
    let programs = Programs {
        speech: worker.clone(),
        transducer: worker,
    };
    let local = start(Arc::new(Folder), programs, Clock::default());
    let service = || local.service(provider, "auto", Vec::new());
    let (talk, trial) = (service(), service());
    one_session(&*talk).await;
    assert!(!local.release(model).await, "{provider}: lost in a gap");
    one_session(&*trial).await;
    trial.left(Channel::Own, true);
    assert!(!local.release(model).await, "{provider}: lost to a trial");
    talk.left(Channel::Own, false);
    assert!(local.release(model).await, "{provider}: never let go");
}

async fn a_command_does_not_wait_for_a_busy_gpu() {
    let worker = std::env::current_exe().expect("this program");
    let programs = Programs {
        speech: worker.clone(),
        transducer: worker,
    };
    let local = start(Arc::new(Folder), programs, Clock::default());
    let opened = |service: &dyn Service, channel, command| {
        let recognizer = Arc::new(Recognizer {
            provider: service.provider().into(),
            revision: 1,
            source: SourceLanguage::Fixed("en".into()),
        });
        if command {
            service.open_command(channel, recognizer, Clock::default(), [].into())
        } else {
            service.open(channel, recognizer, Clock::default())
        }
    };
    let listen = local.service("local_qwen_gpu", "auto", Vec::new());
    let mut listening = opened(&*listen, Channel::Peer, false);
    let ready = timeout(PATIENCE, listening.news.recv()).await;
    assert!(matches!(ready, Ok(Some(News::Ready(_)))), "{ready:?}");
    let other = local.service("local_cohere_gpu", "auto", Vec::new());
    let mut refused = opened(&*other, Channel::Own, true);
    let answer = timeout(Duration::from_secs(2), refused.news.recv()).await;
    let Ok(Some(News::Lost(refusal))) = answer else {
        panic!("{answer:?}");
    };
    let failure = refusal.failure.to_string();
    assert!(
        failure.contains("model_change_requires_quiesce"),
        "{failure}"
    );
    other.left(Channel::Own, false);
    let same = local.service("local_qwen_gpu", "auto", Vec::new());
    let mut command = opened(&*same, Channel::Own, true);
    let ready = timeout(PATIENCE, command.news.recv()).await;
    assert!(matches!(ready, Ok(Some(News::Ready(_)))), "{ready:?}");
    same.left(Channel::Own, false);
    let still = timeout(Duration::from_millis(200), listening.news.recv()).await;
    assert!(still.is_err(), "{still:?}");
}

async fn what_kanaria_hears(mut session: Session) -> String {
    let segment = SegmentId {
        channel: Channel::Own,
        number: 1,
    };
    let block = Block {
        at: Position(0),
        heard: Time::ZERO,
        samples: [0.25; 512].into(),
        likeness: 1.0,
        voiced: true,
    };
    let orders = [
        Order::Begin {
            segment,
            from: Position(0),
            ends_after_ms: 400,
        },
        Order::Sound {
            segment: Some(segment),
            block,
        },
        Order::End {
            segment,
            boundary: Boundary::SourceEnded,
            silence_ms: 0,
            length_ms: 32,
            expires: Time(u64::MAX),
        },
    ];
    for order in orders {
        session.orders.send(order).expect("a session");
    }
    loop {
        let news = timeout(PATIENCE, session.news.recv()).await;
        if let News::Closed { outcome, .. } = news.expect("an answer").expect("a session") {
            let Outcome::Final(transcript) = outcome else {
                panic!("{outcome:?}");
            };
            session.orders.send(Order::Close).expect("a session");
            return transcript.text.to_string();
        }
    }
}

async fn kanaria_hears_the_words_of_a_command_only_in_that_command() {
    let worker = std::env::current_exe().expect("this program");
    let programs = Programs {
        speech: worker.clone(),
        transducer: worker,
    };
    let local = start(Arc::new(Folder), programs, Clock::default());
    let own = || vec!["ことば".into()];
    let talk = local.service("local_kanaria_ja", "auto", own());
    let command = local.service("local_kanaria_ja", "auto", own());
    let recognizer = Arc::new(Recognizer {
        provider: "local_kanaria_ja".into(),
        revision: 1,
        source: SourceLanguage::Fixed("ja".into()),
    });
    let clock = Clock::default();
    let session = talk.open(Channel::Own, recognizer.clone(), clock);
    assert_eq!(what_kanaria_hears(session).await, "heard");
    let words = ["マイク".to_owned(), "字幕".to_owned()].into();
    let session = command.open_command(Channel::Own, recognizer.clone(), clock, words);
    let heard = what_kanaria_hears(session).await;
    assert_eq!(heard, r#"heard "マイク" "字幕""#);
    let session = talk.open(Channel::Own, recognizer, clock);
    assert_eq!(what_kanaria_hears(session).await, "heard");
}

#[tokio::main]
async fn main() {
    if std::env::args().any(|argument| argument == "--model-dir") {
        return work_as_kanaria();
    }
    if std::env::args().any(|argument| argument == "--pipe") {
        return work();
    }
    a_model_stays_until_its_channel_is_off("local_cohere_nano", Model::CohereNano).await;
    a_model_stays_until_its_channel_is_off("local_cpu_auto", Model::CohereNano).await;
    a_model_stays_until_its_channel_is_off("local_qwen_gpu", Model::QwenGpu).await;
    println!("a model stays until its channel is off ... ok");
    a_command_does_not_wait_for_a_busy_gpu().await;
    println!("a command does not wait for a busy gpu ... ok");
    kanaria_hears_the_words_of_a_command_only_in_that_command().await;
    println!("kanaria hears the words of a command only in that command ... ok");
}
