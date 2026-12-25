use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::{Keeper, Settings};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::time::Instant;
use url::Url;

use crate::Source;
use crate::broker::{Broker, Question};
use crate::machine::Receipt;
use crate::owner::{Configuration, Refused, Setup, SignIn, start};
use crate::ticket::Ticket;

async fn broker_that_never_answers() -> (String, UnboundedReceiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (asks, asked) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            let path = line.split(' ').nth(1).unwrap().to_owned();
            open.push(stream);
            let _ = asks.send(path);
        }
    });
    (origin, asked)
}

async fn waits(asked: &mut UnboundedReceiver<String>, asking: impl Future) -> (String, u64) {
    let mut asking = pin!(asking);
    let path = tokio::select! {
        path = asked.recv() => path.unwrap(),
        _ = &mut asking => panic!("it ended before it was asked"),
    };
    tokio::time::pause();
    let asked_at = Instant::now();
    asking.await;
    let waited = asked_at.elapsed();
    tokio::time::resume();
    (path, waited.as_secs().div_ceil(10) * 10)
}

#[tokio::test]
async fn a_request_that_makes_a_key_may_take_twice_as_long() {
    let (origin, mut asked) = broker_that_never_answers().await;
    let broker = Broker::new(HttpClients::new(), Some(Url::parse(&origin).unwrap()));
    let ticket = Ticket::new("installation".to_owned()).unwrap();
    let receipt = Receipt {
        delivery_id: "delivery".to_owned(),
        reference: "reference".to_owned(),
        token: "token".to_owned().into(),
    };
    let body = json!({});
    let asked = &mut asked;
    let seen = [
        waits(asked, broker.start(&body)).await,
        waits(
            asked,
            broker.ask(Question::Status, Source::Discord, &ticket),
        )
        .await,
        waits(asked, broker.acknowledge(&receipt)).await,
        waits(asked, broker.issue(&body, &ticket)).await,
        waits(asked, broker.assert_qq(&body, &ticket)).await,
        waits(
            asked,
            broker.ask(Question::Resume, Source::Discord, &ticket),
        )
        .await,
        waits(asked, broker.exchange(&body)).await,
    ];
    let expected = [
        ("/v1/auth/discord/start", 30),
        ("/v1/providers/openrouter/managed-operation/status", 30),
        ("/v1/providers/openrouter/managed-key-delivery/ack", 30),
        ("/v1/providers/openrouter/discord/issue", 60),
        ("/v1/auth/qq/assert", 60),
        ("/v1/providers/openrouter/managed-operation/resume", 60),
        ("/v1/providers/openrouter/issue", 60),
    ];
    assert_eq!(seen, expected.map(|(path, limit)| (path.to_owned(), limit)));
}

#[tokio::test]
async fn closing_does_not_wait_for_a_key_on_its_way() {
    let (origin, mut asked) = broker_that_never_answers().await;
    let folder = tempfile::tempdir().unwrap();
    let (keeper, mut keeps) = Keeper::new();
    tokio::spawn(async move {
        let mut settings = Settings::default();
        while let Some(keep) = keeps.recv().await {
            (keep.edit)(&mut settings.state);
            let _ = keep.kept.send(Ok(Arc::new(settings.clone())));
        }
    });
    let (accounts, _reports) = start(Setup {
        configuration: Configuration {
            broker: origin,
            selected: Some(Source::Qq),
            model: "model".to_owned(),
            locale: "en".to_owned(),
        },
        connection: Settings::default().state.managed_connection,
        keeper,
        secrets: SecretStore::with_backend(Backend::EncryptedFile {
            path: folder.path().join("secrets.json"),
            passphrase: Secret::from("trial".to_owned()),
        }),
        clients: HttpClients::new(),
        loopback_broker: true,
        open_page: |_| false,
    });
    let signing = accounts.clone();
    let signing = tokio::spawn(async move {
        let request = SignIn::Qq {
            identity: "identity".to_owned(),
            credential: "credential".to_owned(),
        };
        signing.sign_in(request).await
    });
    assert_eq!(asked.recv().await.as_deref(), Some("/v1/auth/qq/assert"));
    let closed = tokio::time::timeout(Duration::from_secs(5), accounts.close()).await;
    assert!(closed.is_ok());
    let refusal = signing.await.unwrap().unwrap_err();
    assert_eq!(refusal.refused, Refused::Cancelled);
}
