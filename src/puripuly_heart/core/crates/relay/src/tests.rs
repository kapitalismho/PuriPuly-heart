use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, ManagedIdentity, SavedIdentity, Secret, SecretStore};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufStream};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::OnceCell;
use tokio::time::sleep;
use url::Url;

use crate::{
    Access, Answering, Effort, Installation, Problem, Prompt, Relay, Reply, Report, Route,
};

const JSON: &str = "application/json";
const PRIVATE: &str = "PRIVATE-PROBE";
const RAY: &str = "cf-ray: 0123456789abcdef-ICN\r\n";
const TICKET: &str = "PP-0123456789ABCDEF";

static IDENTITY: OnceCell<Arc<ManagedIdentity>> = OnceCell::const_new();

struct Asked {
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct StandIn {
    origin: String,
    asked: Arc<Mutex<Vec<Asked>>>,
}

struct Known(Arc<ManagedIdentity>);

impl Installation for Known {
    fn identity<'a>(&'a self, _: &'a Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(async { Ok(self.0.clone()) })
    }
}

struct Unknown;

impl Installation for Unknown {
    fn identity<'a>(&'a self, _: &'a Url) -> Answering<'a, Arc<ManagedIdentity>> {
        let category = FailureCategory::RateLimit;
        let mut failure = Failure::new("identity", "rotate", "rate_limited", category);
        failure.retry_after_ms = Some(60_000);
        Box::pin(async { Err(failure) })
    }
}

impl StandIn {
    async fn new(answer: impl Fn(&str, usize) -> String + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let kept = asked.clone();
        let answer = Arc::new(answer);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let (kept, answer) = (kept.clone(), answer.clone());
                tokio::spawn(async move {
                    let mut stream = BufStream::new(stream);
                    while let Some(request) = read(&mut stream).await {
                        let path = request.path.clone();
                        let before = {
                            let mut kept = kept.lock().unwrap();
                            kept.push(request);
                            kept.iter().filter(|asked| asked.path == path).count() - 1
                        };
                        let said = answer(&path, before);
                        stream.write_all(said.as_bytes()).await.unwrap();
                        stream.flush().await.unwrap();
                        if said.contains("close") {
                            return;
                        }
                    }
                });
            }
        });
        Self { origin, asked }
    }

    async fn access(&self) -> Access {
        let identity = IDENTITY.get_or_init(identity).await;
        self.access_as(Known(identity.clone()))
    }

    fn access_as(&self, installation: impl Installation) -> Access {
        let http = HttpClients::new();
        Access::new(http, Arc::new(installation), self.origin.clone(), true)
    }

    async fn relay(&self) -> Relay {
        let address = format!("{}/v1/respond", self.origin);
        Relay::new(self.access().await, &address, true).unwrap()
    }

    fn paths(&self) -> Vec<String> {
        let asked = self.asked.lock().unwrap();
        asked.iter().map(|asked| asked.path.clone()).collect()
    }

    fn body(&self, which: usize) -> Value {
        serde_json::from_slice(&self.asked.lock().unwrap()[which].body).unwrap()
    }

    fn header(&self, which: usize, name: &str) -> String {
        self.asked.lock().unwrap()[which].headers[name].clone()
    }
}

async fn identity() -> Arc<ManagedIdentity> {
    let folder = tempfile::tempdir().unwrap();
    let backend = Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("synthetic".to_owned()),
    };
    let store = SecretStore::with_backend(backend);
    let identity = store
        .create_identity(SavedIdentity::default())
        .await
        .unwrap();
    Arc::new(identity)
}

async fn read(stream: &mut BufStream<TcpStream>) -> Option<Asked> {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.ok()?);
    }
    let head = String::from_utf8(head).unwrap();
    let mut lines = head.lines();
    let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_owned();
    let headers: BTreeMap<_, _> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.to_owned()))
        .collect();
    let length = headers.get("content-length");
    let mut body = vec![0; length.map_or(0, |length| length.parse().unwrap())];
    stream.read_exact(&mut body).await.unwrap();
    Some(Asked {
        path,
        headers,
        body,
    })
}

fn said(status: u16, media: &str, headers: &str, body: &str) -> String {
    let length = body.len();
    format!(
        "HTTP/1.1 {status} Test\r\ncontent-type: {media}\r\ncontent-length: {length}\r\n{headers}\r\n{body}"
    )
}

fn token(which: usize) -> String {
    let ends = Timestamp::now() + SignedDuration::from_hours(1);
    let body = json!({
        "access_token": format!("synthetic-{which}"),
        "token_type": "Bearer",
        "expires_in": 3600,
        "expires_at": ends.to_string(),
    });
    said(200, JSON, "", &body.to_string())
}

fn refused(status: u16, error: Value) -> String {
    said(status, JSON, "", &json!({ "error": error }).to_string())
}

fn stream(events: &[Value]) -> String {
    let events = events.iter().map(|event| format!("data: {event}\n\n"));
    said(200, "text/event-stream", "", &events.collect::<String>())
}

fn completed() -> Value {
    json!({ "type": "completed", "response": { "output": [], "id": "synthetic" } })
}

fn prompt() -> Prompt {
    Prompt::new("ab".repeat(16))
}

fn question() -> Reply<'static> {
    Reply {
        input: &[],
        effort: Effort::Low,
        route: Route::OutOfScope,
        allow_tools: false,
    }
}

#[tokio::test]
async fn an_answer_arrives_piece_by_piece_with_the_proven_token() {
    let service = StandIn::new(|path, which| match path {
        "/v1/puri/token" => token(which),
        "/v1/classify" => said(200, JSON, "", r#"{"answers":[]}"#),
        _ => stream(&[
            json!({ "type": "text_delta", "text": "마이크\u{2028}" }),
            completed(),
        ]),
    })
    .await;
    let relay = service.relay().await;
    let input = [json!({ "role": "user", "content": "안녕 </>" })];
    let answers = relay.classify(&prompt(), &input).await.unwrap();
    assert_eq!(Value::from(answers), json!({ "answers": [] }));
    let mut told = String::new();
    let reply = Reply {
        input: &input,
        ..question()
    };
    let heard = |text: String| told.push_str(&text);
    let response = relay.respond(&prompt(), &reply, heard).await.unwrap();
    assert_eq!(told, "마이크\u{2028}");
    assert_eq!(response["id"], "synthetic");

    assert_eq!(
        service.paths(),
        ["/v1/puri/token", "/v1/classify", "/v1/respond"]
    );
    let proof = service.body(0);
    assert_eq!(proof["signature_alg"], "ml-dsa-44");
    assert_eq!(proof["app_version"], env!("CARGO_PKG_VERSION"));
    let signed_at = proof["signed_at"].as_str().unwrap();
    assert!(
        signed_at.len() == 24 && signed_at.ends_with('Z'),
        "{signed_at}"
    );
    assert_eq!(proof["nonce"].as_str().unwrap().len(), 43);
    let agent = format!("PuriPulyHeart/{}", env!("CARGO_PKG_VERSION"));
    assert_eq!(service.header(0, "user-agent"), agent);
    assert_eq!(service.header(2, "authorization"), "Bearer synthetic-0");
    assert_eq!(service.header(2, "accept"), "text/event-stream");
    let asked = service.asked.lock().unwrap();
    let id = "ab".repeat(16);
    assert_eq!(
        String::from_utf8_lossy(&asked[1].body),
        format!(
            r#"{{"agent_protocol":11,"input":[{{"role":"user","content":"안녕 </>"}}],"turn_id":"{id}"}}"#
        )
    );
    assert_eq!(
        String::from_utf8_lossy(&asked[2].body),
        format!(
            r#"{{"agent_protocol":11,"input":[{{"role":"user","content":"안녕 </>"}}],"turn_id":"{id}","effort":"low","route":"out_of_scope","allow_tools":false}}"#
        )
    );
}

#[tokio::test]
async fn a_refused_token_is_renewed_once_for_everybody_and_counts_for_the_prompt() {
    let service = StandIn::new(|path, which| match (path, which) {
        ("/v1/puri/token", _) => token(which),
        (_, 0 | 1) => refused(401, json!({ "code": "service_authentication_failed" })),
        _ => said(200, JSON, "", r#"{"answers":[]}"#),
    })
    .await;
    let relay = service.relay().await;
    let prompt = prompt();
    let (one, two) = tokio::join!(relay.classify(&prompt, &[]), relay.classify(&prompt, &[]));
    assert!(one.is_ok() && two.is_ok(), "{one:?} {two:?}");
    let renewals = |paths: Vec<String>| {
        let renewals = paths.iter().filter(|path| *path == "/v1/puri/token");
        renewals.count()
    };
    assert_eq!(renewals(service.paths()), 2);
    for _ in 0..11 {
        relay.classify(&prompt, &[]).await.unwrap();
    }
    let failure = relay.classify(&prompt, &[]).await.unwrap_err();
    assert_eq!(failure.problem, Problem::TurnExhausted);
    assert_eq!(service.paths().len(), 17);

    let service = StandIn::new(|path, which| match path {
        "/v1/puri/token" => token(which),
        _ => refused(401, json!({ "code": "service_authentication_failed" })),
    })
    .await;
    let failure = service.relay().await.classify(&self::prompt(), &[]).await;
    assert_eq!(failure.unwrap_err().problem, Problem::AuthenticationFailed);
    assert_eq!(service.paths().len(), 4);
}

#[tokio::test]
async fn the_broker_is_asked_twice_and_left_alone_while_it_says_so() {
    let service = StandIn::new(|_, which| match which {
        0 => said(503, "text/plain", "", ""),
        1 => refused(
            429,
            json!({ "code": "rate_limited", "class": "retryable", "retry_after_ms": 1500 }),
        ),
        _ => token(which),
    })
    .await;
    let access = service.access().await;
    for _ in 0..3 {
        let failure = access.token().await.unwrap_err();
        assert_eq!(failure.problem, Problem::RateLimited);
        assert_eq!(failure.evidence.unwrap().retry_after_ms, Some(1500));
        assert_eq!(service.paths().len(), 2);
    }
    assert_ne!(service.body(0)["nonce"], service.body(1)["nonce"]);
    sleep(Duration::from_millis(1600)).await;
    assert!(access.token().await.is_ok());
    assert_eq!(service.paths().len(), 3);

    let service = StandIn::new(|_, _| token(0)).await;
    let access = service.access_as(Unknown);
    for _ in 0..2 {
        let failure = access.token().await.unwrap_err();
        assert_eq!(failure.problem, Problem::RateLimited);
    }
    assert!(service.paths().is_empty());
}

#[tokio::test]
async fn a_dropped_wait_does_not_drop_the_renewal() {
    let service = StandIn::new(|_, which| token(which)).await;
    let access = service.access().await;
    assert!(
        tokio::time::timeout(Duration::ZERO, access.token())
            .await
            .is_err()
    );
    let token = access.token().await.unwrap();
    assert_eq!(token.expose(), "synthetic-0");
    assert_eq!(service.paths().len(), 1);
}

#[tokio::test]
async fn refusals_name_their_problem() {
    let html = format!("<!doctype html><p>{PRIVATE}");
    let challenge = format!("cf-mitigated: challenge\r\n{RAY}");
    let error = |status, code: &str| refused(status, json!({ "code": code, "message": PRIVATE }));
    for (answer, problem, category) in [
        (
            error(403, "service_authentication_failed"),
            Problem::UnexpectedStatus,
            FailureCategory::Provider,
        ),
        (
            error(429, "service_allowance_exhausted"),
            Problem::AllowanceExhausted,
            FailureCategory::Quota,
        ),
        (
            error(503, "service_shutdown"),
            Problem::Shutdown,
            FailureCategory::Unavailable,
        ),
        (
            error(400, "unsupported_agent_protocol"),
            Problem::UnsupportedProtocol,
            FailureCategory::Provider,
        ),
        (
            said(401, JSON, &challenge, ""),
            Problem::EdgeChallenge,
            FailureCategory::Provider,
        ),
        (
            said(200, "text/plain", "", &html),
            Problem::UnexpectedHtml,
            FailureCategory::Provider,
        ),
        (
            said(307, "text/plain", "location: /elsewhere\r\n", ""),
            Problem::UnexpectedStatus,
            FailureCategory::Provider,
        ),
        (
            said(200, "text/plain", "", "{}"),
            Problem::StreamInvalid,
            FailureCategory::Provider,
        ),
        (
            stream(&[json!({ "type": "text_delta", "text": "", "more": 1 })]),
            Problem::StreamInvalid,
            FailureCategory::Provider,
        ),
        (
            stream(&[completed(), completed()]),
            Problem::StreamInvalid,
            FailureCategory::Provider,
        ),
        (
            stream(&[]),
            Problem::StreamInterrupted,
            FailureCategory::Connectivity,
        ),
        (
            stream(&[json!({ "type": "error", "error": { "code": "upstream_unavailable" } })]),
            Problem::StreamInterrupted,
            FailureCategory::Unavailable,
        ),
        (
            stream(&[json!({ "type": "error", "error": { "code": "service_shutdown" } })]),
            Problem::Shutdown,
            FailureCategory::Unavailable,
        ),
    ] {
        let known = answer.clone();
        let service = StandIn::new(move |path, which| match path {
            "/v1/puri/token" => token(which),
            _ => answer.clone(),
        })
        .await;
        let relay = service.relay().await;
        let failure = relay.respond(&prompt(), &question(), |_| {}).await;
        let failure = failure.unwrap_err();
        assert_eq!(failure.problem, problem, "{known}");
        let evidence = failure.evidence.as_ref().unwrap();
        assert_eq!(evidence.category, category, "{known}");
        assert_eq!(evidence.fields["agent_endpoint"], "relay_response");
        assert!(!format!("{failure:?}").contains(PRIVATE));
        assert_eq!(service.paths().len(), 2, "{known}");
    }
}

#[tokio::test]
async fn a_cut_answer_is_not_asked_again() {
    let service = StandIn::new(|path, which| match path {
        "/v1/puri/token" => token(which),
        _ => {
            let whole = stream(&[json!({ "type": "text_delta", "text": "a" })]);
            whole.replace("content-length: ", "connection: close\r\ncontent-length: 9")
        }
    })
    .await;
    let mut told = String::new();
    let relay = service.relay().await;
    let failure = relay
        .respond(&prompt(), &question(), |text| told.push_str(&text))
        .await
        .unwrap_err();
    assert_eq!(told, "a");
    assert_eq!(failure.problem, Problem::StreamInterrupted);
    let evidence = failure.evidence.unwrap();
    assert_eq!(evidence.fields["stage"], "response_body");
    assert_eq!(evidence.fields["network_error_kind"], "network");
    assert_eq!(service.paths().len(), 2);
}

#[tokio::test]
async fn a_report_is_sent_when_its_own_ticket_comes_back() {
    let service = StandIn::new(|path, which| match (path, which) {
        ("/v1/puri/token", _) => token(which),
        (_, 0) => said(200, JSON, "", &json!({ "ticket": TICKET }).to_string()),
        _ => said(200, JSON, "", r#"{"ticket":"PP-0000000000000000"}"#),
    })
    .await;
    let relay = service.relay().await;
    let report = Report {
        ticket: TICKET.into(),
        codes: vec!["agent_chat.interrupted".into()],
        bundle: b"synthetic"[..].into(),
    };
    relay.send_report(report.clone()).await.unwrap();
    for (name, value) in [
        ("content-type", "application/gzip"),
        ("x-agent-protocol", "3"),
        ("x-support-ticket", TICKET),
        ("x-diagnostic-codes", r#"["agent_chat.interrupted"]"#),
    ] {
        assert_eq!(service.header(1, name), value);
    }
    let failure = relay.send_report(report.clone()).await.unwrap_err();
    assert_eq!(failure.problem, Problem::InvalidReceipt);
    let unsafe_code = Report {
        codes: vec![format!("agent {PRIVATE}")],
        ..report
    };
    let failure = relay.send_report(unsafe_code).await.unwrap_err();
    assert_eq!(failure.problem, Problem::InvalidReport);
    assert_eq!(service.paths().len(), 3);
}

#[tokio::test]
async fn connecting_ahead_sends_nothing_about_the_user() {
    let service = StandIn::new(|path, which| match path {
        "/v1/puri/token" => token(which),
        _ => "HTTP/1.1 200 Test\r\ncontent-length: 0\r\n\r\n".into(),
    })
    .await;
    let relay = service.relay().await;
    relay.connect_ahead().await;
    assert_eq!(service.paths(), ["/", "/"]);
    relay.access().token().await.unwrap();
    relay.connect_ahead().await;
    assert_eq!(service.paths(), ["/", "/", "/v1/puri/token", "/"]);
    let asked = service.asked.lock().unwrap();
    for asked in asked.iter().filter(|asked| asked.path == "/") {
        let mut names: Vec<_> = asked.headers.keys().map(String::as_str).collect();
        names.retain(|name| !["accept", "accept-encoding", "host"].contains(name));
        assert_eq!(names, ["user-agent"]);
        assert!(asked.body.is_empty());
    }
}

#[tokio::test]
async fn nothing_is_asked_with_more_than_the_service_takes() {
    let service = StandIn::new(|_, which| token(which)).await;
    let relay = service.relay().await;
    let input = |length| [json!("x".repeat(length))];
    let prompt = prompt();
    let failure = relay.classify(&prompt, &input(64 * 1024)).await;
    assert_eq!(failure.unwrap_err().problem, Problem::TooLarge);
    let reply = Reply {
        input: &input(1024 * 1024),
        ..question()
    };
    let failure = relay.respond(&prompt, &reply, |_| {}).await;
    assert_eq!(failure.unwrap_err().problem, Problem::TooLarge);
    assert!(service.paths().is_empty() && prompt.left() == 15);
}
