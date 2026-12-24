use std::io::{BufRead, stdin};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock};
use puripuly_local::{Files, Model, Packages, Programs, Waiting, start};
use puripuly_recognition::{News, Order, Service};
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(20);

struct Folder;

impl Packages for Folder {
    fn installed(&self, _: Model) -> Waiting<'_, Option<Files>> {
        Box::pin(async {
            Some(Files {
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
        kanaria: worker,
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
        kanaria: worker,
    };
    let local = start(Arc::new(Folder), programs, Clock::default());
    let opened = |service: &dyn Service, channel, command| {
        let recognizer = Arc::new(Recognizer {
            provider: service.provider().into(),
            revision: 1,
            source: SourceLanguage::Fixed("en".into()),
        });
        if command {
            service.open_command(channel, recognizer, Clock::default())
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

#[tokio::main]
async fn main() {
    if std::env::args().any(|argument| argument == "--pipe") {
        return work();
    }
    a_model_stays_until_its_channel_is_off("local_cohere_nano", Model::CohereNano).await;
    a_model_stays_until_its_channel_is_off("local_qwen_gpu", Model::QwenGpu).await;
    println!("a model stays until its channel is off ... ok");
    a_command_does_not_wait_for_a_busy_gpu().await;
    println!("a command does not wait for a busy gpu ... ok");
}
