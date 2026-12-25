use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use puripuly_network::{HttpClients, Socket, SocketError, TransportError};
use reqwest::header::HeaderMap;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsAcceptor;
use tokio_rustls::rustls::{self, pki_types::PrivateKeyDer};
use tokio_tungstenite::accept_async;
use url::Url;

const PATIENCE: Duration = Duration::from_secs(20);
const SETTINGS: [&str; 6] = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

#[tokio::test]
#[ignore = "run by the tests below in a process with its own environment"]
async fn child() {
    let url: Url = std::env::var("ROUTES_URL").unwrap().parse().unwrap();
    let http = HttpClients::new();
    let client = http.outside().unwrap();
    let outcome = if url.scheme().starts_with("ws") {
        let opened = Socket::connect(client, &url, HeaderMap::new(), PATIENCE).await;
        opened.map(drop).map_err(|error| match error {
            SocketError::Transport(error) => error.reason(),
            _ => "refused",
        })
    } else {
        let answer = client.get(url).send().await;
        answer
            .map(drop)
            .map_err(|error| TransportError::of(&error, false).reason())
    };
    println!("\nOUTCOME {}", outcome.err().unwrap_or("reached"));
}

async fn in_child(url: &str, settings: &[(&str, &str)]) -> String {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "child", "--ignored", "--nocapture"]);
    for name in SETTINGS {
        command.env_remove(name);
    }
    command
        .env("ROUTES_URL", url)
        .envs(settings.iter().copied());
    let output = tokio::task::spawn_blocking(move || command.output());
    let output = String::from_utf8(output.await.unwrap().unwrap().stdout).unwrap();
    let outcome = output
        .lines()
        .find_map(|line| line.strip_prefix("OUTCOME "));
    outcome.expect(&output).to_owned()
}

async fn listening() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    (listener, address)
}

async fn head(stream: &mut TcpStream) -> String {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
    }
    String::from_utf8(head).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unusable_proxy_never_becomes_a_direct_connection() {
    const UNSUPPORTED: &str = "unsupported_proxy_configuration";
    const INVALID: &str = "invalid_proxy_configuration";
    let (service, address) = listening().await;
    for (proxy, reason) in [
        ("socks4://127.0.0.1:1", UNSUPPORTED),
        ("ftp://proxy", UNSUPPORTED),
        ("http://proxy:port", INVALID),
        ("socks5://", INVALID),
        ("socks5://pro%20xy:1", INVALID),
    ] {
        for scheme in ["http", "ws"] {
            let url = format!("{scheme}://{address}/");
            let settings = [("HTTP_PROXY", proxy)];
            let outcome = tokio::select! {
                outcome = in_child(&url, &settings) => outcome,
                _ = service.accept() => "direct".to_owned(),
            };
            assert_eq!(outcome, reason, "{scheme} with {proxy}");
        }
    }
}

fn trusted_by(file: &Path) -> TlsAcceptor {
    let own = rcgen::generate_simple_self_signed(["service.test".to_owned()]).unwrap();
    std::fs::write(file, own.cert.pem()).unwrap();
    let key = PrivateKeyDer::Pkcs8(own.signing_key.serialize_der().into());
    #[expect(deprecated, reason = "the other provider needs a C toolchain")]
    let provider = rustls::crypto::ring::default_provider();
    let config = rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![own.cert.der().clone()], key)
        .unwrap();
    TlsAcceptor::from(Arc::new(config))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_websocket_goes_through_the_proxy_unless_its_host_is_excluded() {
    let (proxy, address) = listening().await;
    let file = std::env::temp_dir().join(format!("puripuly-routes-{}.pem", std::process::id()));
    let tls = trusted_by(&file);
    let settings = [
        ("HTTPS_PROXY", address.as_str()),
        ("SSL_CERT_FILE", file.to_str().unwrap()),
    ];
    let tunnel = async {
        let (mut stream, _) = proxy.accept().await.unwrap();
        let asked = head(&mut stream).await;
        stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await.unwrap();
        accept_async(tls.accept(stream).await.unwrap())
            .await
            .unwrap();
        asked
    };
    let (outcome, asked) = tokio::join!(in_child("wss://service.test/", &settings), tunnel);
    std::fs::remove_file(&file).unwrap();
    assert_eq!(outcome, "reached");
    assert!(asked.starts_with("CONNECT service.test:443 "), "{asked}");

    let (service, nearby) = listening().await;
    let settings = [("HTTP_PROXY", address.as_str()), ("NO_PROXY", "127.0.0.1")];
    let url = format!("ws://{nearby}/");
    let direct = async {
        let (stream, _) = service.accept().await.unwrap();
        accept_async(stream).await.unwrap();
    };
    let (outcome, ()) = tokio::join!(in_child(&url, &settings), direct);
    assert_eq!(outcome, "reached");
}
