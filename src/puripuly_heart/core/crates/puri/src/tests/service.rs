use std::collections::{BTreeMap, VecDeque};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};

use flate2::read::GzDecoder;
use puripuly_messages::OperationStatus;
use puripuly_messages::state::ChatCard;
use puripuly_network::HttpClients;
use puripuly_relay::{Access, Answering, Installation, Relay};
use puripuly_secrets::{Backend, ManagedIdentity, SavedIdentity, Secret, SecretStore};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufStream};
use tokio::net::{TcpListener, TcpStream};
use url::Url;

use super::stand_in::StandIn;
use crate::project::at;
use crate::{Puri, Setup, start};

struct Asked {
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct Known(Arc<ManagedIdentity>);

impl Installation for Known {
    fn identity<'a>(&'a self, _: &'a Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(std::future::ready(Ok(self.0.clone())))
    }
}

struct Service {
    puri: Puri,
    asked: Arc<Mutex<Vec<Asked>>>,
}

async fn identity() -> Arc<ManagedIdentity> {
    let folder = tempfile::tempdir().unwrap();
    let store = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("synthetic".to_owned()),
    });
    let identity = store.create_identity(SavedIdentity::default()).await;
    Arc::new(identity.unwrap())
}

async fn read(stream: &mut BufStream<TcpStream>) -> Option<Asked> {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.ok()?);
    }
    let head = String::from_utf8(head).unwrap();
    let mut lines = head.lines();
    let path = lines.next()?.split(' ').nth(1)?.to_owned();
    let headers: BTreeMap<_, _> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.to_owned()))
        .collect();
    let mut body = vec![0; headers["content-length"].parse().unwrap()];
    stream.read_exact(&mut body).await.unwrap();
    Some(Asked {
        path,
        headers,
        body,
    })
}

fn decided(route: &str, effort: &str, modules: &[&str]) -> Value {
    let chosen =
        |name: &str, choice: &str| json!({ "name": name, "type": "choice", "choice": choice });
    let mut answers = vec![chosen("route", route), chosen("effort", effort)];
    for module in crate::context::MODULES.iter().skip(1) {
        let choice = match modules.contains(module) {
            true => "include",
            false => "omit",
        };
        answers.push(chosen(&format!("context_{module}"), choice));
    }
    answers.push(chosen("context_relation", "new"));
    json!({ "answers": answers })
}

fn replied(text: &str) -> Value {
    json!([{
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{ "type": "output_text", "text": text }],
    }])
}

fn called(name: &str, arguments: Value) -> Value {
    json!([
        { "id": "rs_1", "type": "reasoning", "encrypted_content": "synthetic", "summary": [] },
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": name,
            "arguments": arguments.to_string(),
            "status": "completed",
        },
    ])
}

impl Service {
    async fn new(decisions: Vec<Value>, outputs: Vec<Value>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(Vec::<Asked>::new()));
        let kept = asked.clone();
        let left = Arc::new(Mutex::new((
            VecDeque::from(decisions),
            VecDeque::from(outputs),
        )));
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let (kept, left) = (kept.clone(), left.clone());
                tokio::spawn(async move {
                    let mut stream = BufStream::new(stream);
                    while let Some(request) = read(&mut stream).await {
                        let (status, media, body) = match request.path.as_str() {
                            "/v1/puri/token" => {
                                let token = json!({
                                    "access_token": "synthetic",
                                    "token_type": "Bearer",
                                    "expires_in": 3600,
                                    "expires_at": "2100-01-01T00:00:00Z",
                                });
                                (200, "application/json", token.to_string())
                            }
                            "/v1/classify" => {
                                let decision = left.lock().unwrap().0.pop_front().unwrap();
                                (200, "application/json", decision.to_string())
                            }
                            "/v1/respond" => {
                                let output = left.lock().unwrap().1.pop_front().unwrap();
                                let response = json!({ "status": "completed", "output": output });
                                let event = json!({ "type": "completed", "response": response });
                                (200, "text/event-stream", format!("data: {event}\n\n"))
                            }
                            "/v1/support" => {
                                let before = kept.lock().unwrap();
                                let sent = before.iter().any(|asked| asked.path == request.path);
                                let ticket = &request.headers["x-support-ticket"];
                                let answer = json!({ "ticket": ticket }).to_string();
                                (if sent { 200 } else { 503 }, "application/json", answer)
                            }
                            path => panic!("{path}"),
                        };
                        kept.lock().unwrap().push(request);
                        let length = body.len();
                        let said = format!(
                            "HTTP/1.1 {status} Test\r\ncontent-type: {media}\r\ncontent-length: {length}\r\n\r\n{body}"
                        );
                        stream.write_all(said.as_bytes()).await.unwrap();
                        stream.flush().await.unwrap();
                    }
                });
            }
        });
        let known = Arc::new(Known(identity().await));
        let access = Access::new(HttpClients::new(), known, origin.clone(), true);
        let (puri, _) = start(Setup {
            app: Arc::new(StandIn::new()),
            relay: Relay::new(access, &format!("{origin}/v1/respond"), true),
            clock: puripuly_base::Clock::default(),
        });
        Self { puri, asked }
    }

    async fn says(&self, text: &str) {
        let done = self.puri.send(text.to_owned(), None).await;
        assert_eq!(done.status, OperationStatus::Applied, "{text}");
    }
}

fn shape(value: &Value, name: Option<&str>) -> Value {
    const VALUES: [&str; 8] = [
        "agent_protocol",
        "route",
        "effort",
        "allow_tools",
        "type",
        "role",
        "name",
        "status",
    ];
    match value {
        Value::Object(items) => items
            .iter()
            .map(|(name, item)| (name.clone(), shape(item, Some(name))))
            .collect(),
        Value::Array(items) => items.iter().map(|item| shape(item, None)).collect(),
        _ if name.is_some_and(|name| VALUES.contains(&name)) => value.clone(),
        Value::String(_) => "text".into(),
        _ => "other".into(),
    }
}

#[tokio::test]
async fn relay_is_asked_as_it_was_when_its_answers_were_recorded() {
    let service = Service::new(
        vec![
            decided("work", "high", &["output"]),
            decided("social", "low", &[]),
            decided("out_of_scope", "low", &[]),
        ],
        vec![
            called("read_app", json!({ "topic": "output" })),
            replied("It is off."),
            replied("You're welcome."),
            replied("I can only help with this app."),
        ],
    )
    .await;
    for text in ["Why are captions missing?", "Thanks!", "Write me a poem."] {
        service.says(text).await;
    }

    let asked = service.asked.lock().unwrap();
    let asked: Vec<Value> = asked
        .iter()
        .filter(|asked| asked.path != "/v1/puri/token")
        .map(|asked| {
            let body: Value = serde_json::from_slice(&asked.body).unwrap();
            json!({ "path": asked.path, "body": body })
        })
        .collect();
    let protocol = &asked[0]["body"]["agent_protocol"];
    let recorded = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../../../services/agent-relay/tests/app-requests/protocol-{protocol}.json"
    ));
    let recorded: Vec<Value> = serde_json::from_slice(&std::fs::read(recorded).unwrap()).unwrap();
    assert_eq!(asked.len(), recorded.len());
    for (asked, recorded) in asked.iter().zip(&recorded) {
        assert_eq!(asked["path"], recorded["path"]);
        assert_eq!(shape(&asked["body"], None), shape(&recorded["body"], None));
    }
}

#[tokio::test]
async fn a_report_that_failed_is_sent_again_unchanged() {
    let report = json!({ "action": "report", "summary": "It does not hear me." });
    let work = || decided("work", "low", &[]);
    let service = Service::new(
        vec![work(), work()],
        vec![
            called("manage_proposal", report),
            replied("Send it."),
            replied("Yes."),
        ],
    )
    .await;
    let puri = &service.puri;
    service.says("It does not hear me").await;
    let chat = puri.watch();
    let offer = match &chat.borrow().state.cards[..] {
        [ChatCard::Report(offer)] => offer.id.clone(),
        cards => panic!("{cards:?}"),
    };
    let failed = puri.send_report(offer.clone()).await;
    assert_eq!(failed.status, OperationStatus::Failed);
    service.says("Still there?").await;
    puri.reset();
    let sent = puri.send_report(offer).await;
    assert_eq!(sent.status, OperationStatus::Applied);

    let asked = service.asked.lock().unwrap();
    let reports: Vec<_> = asked
        .iter()
        .filter(|asked| asked.path == "/v1/support")
        .collect();
    let [first, second] = reports[..] else {
        panic!("{} reports", reports.len());
    };
    for name in ["x-support-ticket", "x-diagnostic-codes"] {
        assert_eq!(first.headers[name], second.headers[name]);
    }
    assert!(first.body == second.body);
    let mut files = tar::Archive::new(GzDecoder::new(&first.body[..]));
    let mut chat = files.entries().unwrap().nth(1).unwrap().unwrap();
    let mut said = String::new();
    chat.read_to_string(&mut said).unwrap();
    assert!(said.contains("It does not hear me") && !said.contains("Still there?"));
    assert!(!said.contains("encrypted_content") && !said.contains("configuration_update"));
    let said: Value = serde_json::from_str(&said).unwrap();
    assert_eq!(*at(&said[0], "role"), "user");
}
