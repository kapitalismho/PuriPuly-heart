use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::{Keeper, ManagedConnection, Settings};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

pub struct StandIn {
    listener: TcpListener,
    pub origin: String,
}

pub struct Call {
    pub path: String,
    pub body: Value,
    stream: BufReader<TcpStream>,
}

impl StandIn {
    pub async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        Self { listener, origin }
    }

    pub async fn called(&self) -> Call {
        let accepted = timeout(Duration::from_secs(10), self.listener.accept()).await;
        let (stream, _) = accepted.expect("nobody called").unwrap();
        let mut stream = BufReader::new(stream);
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            assert!(stream.read_line(&mut head).await.unwrap() > 0, "{head}");
        }
        let length = head
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .map_or(0, |(_, length)| length.trim().parse().unwrap());
        let mut body = vec![0; length];
        stream.read_exact(&mut body).await.unwrap();
        Call {
            path: head.split(' ').nth(1).unwrap().to_owned(),
            body: serde_json::from_slice(&body).unwrap_or_default(),
            stream,
        }
    }

    pub async fn nobody_calls(&self) {
        let called = timeout(Duration::from_millis(100), self.listener.accept()).await;
        assert!(called.is_err(), "somebody called");
    }
}

impl Call {
    pub async fn answer(self, status: u16, body: &Value) {
        self.answer_with(status, "", &body.to_string()).await;
    }

    pub async fn answer_with(self, status: u16, headers: &str, body: &str) {
        let length = body.len();
        self.write(status, headers, body, length).await;
    }

    pub async fn break_off(self) {
        self.write(200, "", "{\"installation_id\":", 1000).await;
    }

    async fn write(mut self, status: u16, headers: &str, body: &str, length: usize) {
        let kind = if headers.contains("content-type") {
            ""
        } else {
            "content-type: application/json\r\n"
        };
        let answer = format!(
            "HTTP/1.1 {status} Said\r\n{kind}{headers}connection: close\r\n\
             content-length: {length}\r\n\r\n{body}"
        );
        self.stream.write_all(answer.as_bytes()).await.unwrap();
        self.stream.shutdown().await.unwrap();
    }
}

pub fn keeper(connection: ManagedConnection) -> (Keeper, Arc<AtomicBool>) {
    let (keeper, mut keeps) = Keeper::new();
    let refusing = Arc::new(AtomicBool::new(false));
    let refuses = Arc::clone(&refusing);
    tokio::spawn(async move {
        let mut settings = Settings::default();
        settings.state.managed_connection = connection;
        while let Some(keep) = keeps.recv().await {
            let mut edited = settings.clone();
            (keep.edit)(&mut edited.state);
            let kept = if refuses.load(Ordering::Relaxed) {
                let category = FailureCategory::Persistence;
                Err(Failure::new("settings", "save", "refused", category))
            } else {
                settings = edited;
                Ok(Arc::new(settings.clone()))
            };
            let _ = keep.kept.send(kept);
        }
    });
    (keeper, refusing)
}

pub fn secrets(folder: &tempfile::TempDir) -> SecretStore {
    SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("test".to_owned()),
    })
}

pub async fn old_identity(secrets: &SecretStore) -> String {
    let raw = include_str!("../../../../../../protocol/values/identity/signatures.json");
    let signers: Value = serde_json::from_str(raw).unwrap();
    for (name, value) in signers[0]["secrets"].as_object().unwrap() {
        let value = Secret::from(value.as_str().unwrap().to_owned());
        secrets.set(name, value).await.unwrap();
    }
    let id = &signers[0]["saved"]["installation_id"];
    id.as_str().unwrap().to_owned()
}

pub fn receipt(asked: &Value, status: &str) -> Value {
    serde_json::json!({
        "installation_id": asked["installation_id"],
        "device_public_key": asked["new_public_key"],
        "operation_id": asked["operation_id"],
        "status": status,
    })
}
