use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use puripuly_base::{Channel, Failure, FailureCategory, Text};
use puripuly_translation::{
    Answer, CompatibleServer, Disposition, HttpClients, Kind, Neighbours, Request, Secret,
    ServiceConfig, Translator,
};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const ANSWER: &str = r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}"#;
const PROXY_VARIABLES: [&str; 8] = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "WIRE_KIND",
    "WIRE_URL",
];

fn request() -> Request {
    Request {
        channel: Channel::Own,
        kind: Kind::Final,
        neighbours: Neighbours::default(),
        source: Text {
            text: "안녕".into(),
            language: "ko".into(),
        },
        target_language: "en".into(),
        context: Vec::new(),
        speaker: None,
        prompt: Some("Translate.".into()),
        participants: None,
    }
}

fn compatible(base_url: &str) -> ServiceConfig {
    ServiceConfig::Compatible(CompatibleServer::new(base_url, "model", None, Map::new()).unwrap())
}

fn qwen(base_url: &str) -> ServiceConfig {
    ServiceConfig::Qwen {
        api_key: Secret::new("test-key"),
        model: "model".into(),
        base_url: base_url.into(),
    }
}

fn translator(service: ServiceConfig) -> Translator {
    let report = |failure: Failure, disposition| panic!("{disposition:?} {failure}");
    Translator::new(service, HttpClients::new(), Arc::new(report))
}

async fn read_request(stream: &mut (impl AsyncRead + Unpin)) -> Option<String> {
    let mut seen = Vec::new();
    loop {
        let text = String::from_utf8_lossy(&seen).into_owned();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let length = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .map_or(0, |(_, length)| length.trim().parse().unwrap());
            if body.len() >= length {
                return Some(text);
            }
        }
        if stream.read_buf(&mut seen).await.ok()? == 0 {
            return None;
        }
    }
}

async fn answer(stream: &mut (impl AsyncWrite + Unpin), status: &str, headers: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\n{headers}content-length: {}\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(body).await;
}

struct Server {
    address: String,
    requests: mpsc::UnboundedReceiver<String>,
    connections: Arc<AtomicUsize>,
}

async fn serve(status: &'static str, headers: &'static str, body: &'static [u8]) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let (sender, requests) = mpsc::unbounded_channel();
    let connections = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&connections);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            counted.fetch_add(1, Ordering::Relaxed);
            let sender = sender.clone();
            tokio::spawn(async move {
                while let Some(request) = read_request(&mut stream).await {
                    let _ = sender.send(request);
                    answer(&mut stream, status, headers, body).await;
                }
            });
        }
    });
    Server {
        address,
        requests,
        connections,
    }
}

#[tokio::test]
async fn lines_share_one_warm_connection_and_look_like_this() {
    let mut server = serve("200 OK", "", ANSWER.as_bytes()).await;
    let translator = translator(compatible(&format!("http://{}/v1", server.address)));
    for _ in 0..3 {
        let Answer { text } = translator.translate(request()).await.unwrap();
        assert_eq!(&*text, "ok");
    }
    assert_eq!(server.connections.load(Ordering::Relaxed), 1);
    let sent = server.requests.recv().await.unwrap();
    let (head, body) = sent.split_once("\r\n\r\n").unwrap();
    let mut head: Vec<String> = head.lines().map(str::to_lowercase).collect();
    head[1..].sort();
    let length = body.len();
    assert_eq!(
        head,
        [
            "post /v1/chat/completions http/1.1".to_owned(),
            "accept-encoding: gzip,deflate".to_owned(),
            "accept: */*".to_owned(),
            format!("content-length: {length}"),
            "content-type: application/json".to_owned(),
            format!("host: {}", server.address),
            format!("user-agent: puripulyheart/{}", env!("CARGO_PKG_VERSION")),
        ]
    );
    assert_eq!(
        body,
        "{\"model\":\"model\",\"messages\":[{\"role\":\"system\",\"content\":\"Translate.\"},\
         {\"role\":\"user\",\"content\":\"<input>\\n안녕\\n</input>\"}],\"stream\":false}"
    );
}

#[tokio::test]
async fn a_redirect_is_refused_and_not_followed() {
    let mut server = serve("302 Found", "location: /elsewhere\r\n", b"").await;
    let translator = translator(compatible(&format!("http://{}/v1", server.address)));
    let failure = translator.translate(request()).await.unwrap_err();
    assert_eq!(failure.status, Some(302));
    assert!(
        server
            .requests
            .recv()
            .await
            .unwrap()
            .starts_with("POST /v1/chat/completions ")
    );
    assert!(server.requests.try_recv().is_err());
}

#[tokio::test]
async fn the_second_request_wins_and_the_first_is_hung_up() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let translator = translator(qwen(&base_url));
    let started = Instant::now();
    let work = tokio::spawn({
        let translator = translator.clone();
        async move { translator.translate(request()).await }
    });
    let (mut first, _) = listener.accept().await.unwrap();
    let asked = read_request(&mut first).await.unwrap();
    let (mut second, _) = listener.accept().await.unwrap();
    assert!(
        (1_250..2_500).contains(&started.elapsed().as_millis()),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(read_request(&mut second).await.unwrap(), asked);
    answer(&mut second, "200 OK", "", ANSWER.as_bytes()).await;
    assert_eq!(&*work.await.unwrap().unwrap().text, "ok");
    let hung_up = tokio::time::timeout(Duration::from_secs(2), read_request(&mut first)).await;
    assert_eq!(hung_up.unwrap(), None);
}

#[tokio::test]
async fn a_failure_beside_an_answer_is_reported_and_not_returned() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (told, mut reported) = mpsc::unbounded_channel();
    let report = move |failure: Failure, disposition| {
        told.send((failure.status, disposition)).unwrap();
    };
    let translator = Translator::new(qwen(&base_url), HttpClients::new(), Arc::new(report));
    let work = tokio::spawn(async move { translator.translate(request()).await });
    for (status, body) in [("500 Internal Server Error", ""), ("200 OK", ANSWER)] {
        let (mut stream, _) = listener.accept().await.unwrap();
        read_request(&mut stream).await.unwrap();
        answer(
            &mut stream,
            status,
            "connection: close\r\n",
            body.as_bytes(),
        )
        .await;
    }
    assert_eq!(&*work.await.unwrap().unwrap().text, "ok");
    let failure = reported.recv().await;
    assert_eq!(failure, Some((Some(500), Disposition::Recovered)));
    assert_eq!(reported.recv().await, None);
}

#[tokio::test]
async fn a_caller_that_stops_waiting_hangs_up_and_makes_room() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let translator = translator(compatible(&base_url)).with_concurrency(1);
    let ask = || {
        let translator = translator.clone();
        tokio::spawn(async move { translator.translate(request()).await })
    };
    let work = ask();
    let (mut stream, _) = listener.accept().await.unwrap();
    read_request(&mut stream).await.unwrap();
    work.abort();
    let hung_up = tokio::time::timeout(Duration::from_secs(2), read_request(&mut stream)).await;
    assert_eq!(hung_up.unwrap(), None);
    let next = ask();
    let (mut stream, _) = listener.accept().await.unwrap();
    read_request(&mut stream).await.unwrap();
    answer(&mut stream, "200 OK", "", ANSWER.as_bytes()).await;
    assert_eq!(&*next.await.unwrap().unwrap().text, "ok");
}

#[tokio::test]
#[ignore = "run by the tests below in a process with its own environment"]
async fn child() {
    let url = std::env::var("WIRE_URL").unwrap();
    let is_outside = std::env::var("WIRE_KIND").unwrap() == "outside";
    let service = if is_outside {
        qwen(&url)
    } else {
        compatible(&url)
    };
    let http = HttpClients::new();
    let unusable = http.outside().err().map(Failure::from);
    let outcome = match Translator::new(service, http, Arc::new(|_, _| {}))
        .translate(request())
        .await
    {
        Ok(answer) => json!(answer.text),
        Err(failure) => {
            let first = failure.causes.first().unwrap_or(&failure);
            json!({"error": first.fields["transport_error"]})
        }
    };
    if let Some(failure) = unusable {
        assert_eq!(failure.category, FailureCategory::Configuration);
        assert_eq!(failure.code, "invalid_tls_configuration");
        assert_eq!(outcome != "ok", is_outside);
    }
    println!("\nOUTCOME {outcome}");
}

async fn in_child(kind: &str, url: &str, variables: &[(&str, &str)]) -> Value {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "child", "--ignored", "--nocapture"]);
    for name in PROXY_VARIABLES {
        command.env_remove(name);
    }
    command
        .env("WIRE_KIND", kind)
        .env("WIRE_URL", url)
        .env("NOT_UNICODE", OsString::from_wide(&[0x61, 0xd800]))
        .envs(variables.iter().copied());
    let output = tokio::task::spawn_blocking(move || command.output())
        .await
        .unwrap()
        .unwrap();
    let output = String::from_utf8(output.stdout).unwrap();
    let outcome = output
        .lines()
        .find_map(|line| line.strip_prefix("OUTCOME "))
        .unwrap();
    serde_json::from_str(outcome).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn outside_services_go_through_the_proxy_and_local_servers_do_not() {
    let mut proxy = serve("200 OK", "", ANSWER.as_bytes()).await;
    let mut local = serve("200 OK", "", ANSWER.as_bytes()).await;
    let address = format!("http://user:pass@{}", proxy.address);
    let variables = [("HTTP_PROXY", address.as_str())];

    assert_eq!(
        in_child("outside", "http://service.invalid/v1", &variables).await,
        "ok"
    );
    let sent = proxy.requests.recv().await.unwrap().to_lowercase();
    assert!(
        sent.starts_with("post http://service.invalid/v1/chat/completions http/1.1\r\n"),
        "{sent}"
    );
    assert!(
        sent.contains("proxy-authorization: basic dxnlcjpwyxnz\r\n"),
        "{sent}"
    );

    let url = format!("http://{}/v1", local.address);
    assert_eq!(in_child("local", &url, &variables).await, "ok");
    assert!(local.requests.try_recv().is_ok());
    let excluded = [variables[0], ("NO_PROXY", "127.0.0.1")];
    assert_eq!(in_child("outside", &url, &excluded).await, "ok");
    assert!(local.requests.try_recv().is_ok());
    assert!(proxy.requests.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_proxy_that_refuses_is_named_as_the_reason() {
    let mut proxy = serve("407 Proxy Authentication Required", "", b"").await;
    let address = format!("http://{}", proxy.address);
    let outcome = in_child(
        "outside",
        "https://service.invalid/v1",
        &[("HTTPS_PROXY", &address)],
    )
    .await;
    assert_eq!(outcome, json!({"error": "proxy"}));
    assert!(
        proxy
            .requests
            .recv()
            .await
            .unwrap()
            .starts_with("CONNECT service.invalid:443 HTTP/1.1\r\n")
    );

    let outcome = in_child(
        "outside",
        "https://service.invalid/v1",
        &[("HTTPS_PROXY", "ftp://proxy")],
    )
    .await;
    assert_eq!(outcome, json!({"error": "unsupported_proxy_configuration"}));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_socks_proxy_resolves_the_name_itself() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("socks5://{}", listener.local_addr().unwrap());
    let (sender, mut asked) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let sender = sender.clone();
            tokio::spawn(async move {
                let mut greeting = [0; 2];
                stream.read_exact(&mut greeting).await.unwrap();
                let mut methods = vec![0; usize::from(greeting[1])];
                stream.read_exact(&mut methods).await.unwrap();
                stream.write_all(&[5, 0]).await.unwrap();
                let mut target = vec![0; 5];
                stream.read_exact(&mut target).await.unwrap();
                let mut rest = vec![0; usize::from(target[4]) + 2];
                stream.read_exact(&mut rest).await.unwrap();
                target.extend(rest);
                sender.send(target).unwrap();
                stream
                    .write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0])
                    .await
                    .unwrap();
                read_request(&mut stream).await.unwrap();
                answer(&mut stream, "200 OK", "", ANSWER.as_bytes()).await;
            });
        }
    });
    let outcome = in_child(
        "outside",
        "http://service.invalid/v1",
        &[("ALL_PROXY", &address)],
    )
    .await;
    assert_eq!(outcome, "ok");
    let mut expected = vec![5, 1, 0, 3, 15];
    expected.extend(b"service.invalid");
    expected.extend(80_u16.to_be_bytes());
    assert_eq!(asked.recv().await.unwrap(), expected);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_certificate_file_replaces_what_the_system_trusts() {
    let certificate = rcgen::generate_simple_self_signed(["localhost".to_owned()]).unwrap();
    let directory = std::env::temp_dir().join(format!("puripuly-trust-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let file = directory.join("trusted.pem");
    std::fs::write(&file, certificate.cert.pem()).unwrap();
    let empty = directory.join("empty.pem");
    std::fs::write(&empty, "").unwrap();

    let key = tokio_rustls::rustls::pki_types::PrivateKeyDer::Pkcs8(
        certificate.signing_key.serialize_der().into(),
    );
    #[expect(deprecated, reason = "the other provider needs a C toolchain")]
    let provider = tokio_rustls::rustls::crypto::ring::default_provider();
    let config = tokio_rustls::rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![certificate.cert.der().clone()], key)
        .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "https://localhost:{}/v1",
        listener.local_addr().unwrap().port()
    );
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                let Ok(mut stream) = acceptor.accept(stream).await else {
                    return;
                };
                while read_request(&mut stream).await.is_some() {
                    answer(&mut stream, "200 OK", "", ANSWER.as_bytes()).await;
                }
            });
        }
    });
    let trusting = |path: &std::path::Path| path.to_str().unwrap().to_owned();
    let trusted = in_child("outside", &url, &[("SSL_CERT_FILE", &trusting(&file))]).await;
    let unknown = in_child("outside", &url, &[]).await;
    let local = in_child("local", &url, &[("SSL_CERT_FILE", &trusting(&file))]).await;
    let mut nearby = serve("200 OK", "", ANSWER.as_bytes()).await;
    let nearby_url = format!("http://{}/v1", nearby.address);
    let missing = directory.join("missing.pem");
    let beside = [("SSL_CERT_FILE", trusting(&missing))];
    let beside = beside
        .each_ref()
        .map(|(name, value)| (*name, value.as_str()));
    let unaffected = in_child("local", &nearby_url, &beside).await;
    let broken = in_child("outside", &url, &[("SSL_CERT_FILE", &trusting(&empty))]).await;
    let folder = in_child("outside", &url, &[("SSL_CERT_DIR", &trusting(&file))]).await;
    std::fs::remove_dir_all(&directory).unwrap();
    assert_eq!(trusted, "ok");
    assert_eq!(unknown, json!({"error": "tls"}));
    assert_eq!(local, json!({"error": "tls"}));
    assert_eq!(unaffected, "ok");
    assert!(nearby.requests.try_recv().is_ok());
    assert_eq!(broken, json!({"error": "invalid_tls_configuration"}));
    assert_eq!(folder, json!({"error": "invalid_tls_configuration"}));
}
