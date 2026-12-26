use std::sync::Mutex;

use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_signin::chatgpt::{CLIENT_ID, REFRESH_TOKEN, Setup, start};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use url::Url;

async fn come_back(page: &str, client: &str) {
    let asked: Vec<_> = Url::parse(page)
        .unwrap()
        .query_pairs()
        .into_owned()
        .collect();
    let field = |name| &asked.iter().find(|(key, _)| key == name).unwrap().1;
    let back = Url::parse(field("redirect_uri")).unwrap();
    let address = (back.host_str().unwrap(), back.port().unwrap());
    let mut stream = TcpStream::connect(address).await.unwrap();
    let request = format!(
        "GET {}?state={}&code=code&client_id={client} HTTP/1.1\r\nhost: 127.0.0.1\r\n\r\n",
        back.path(),
        field("state")
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let _ = stream.read_to_end(&mut Vec::new()).await;
}

#[tokio::test]
async fn an_account_stays_connected_when_signing_in_again_fails() {
    let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", proxy.local_addr().unwrap());
    unsafe {
        std::env::set_var("HTTPS_PROXY", address);
        std::env::remove_var("NO_PROXY");
    }
    let folder = tempfile::tempdir().unwrap();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets"),
        passphrase: Secret::from("test".to_owned()),
    });
    let kept = [(CLIENT_ID, "known"), (REFRESH_TOKEN, "refresh")];
    for (name, value) in kept {
        let value = Secret::from(value.to_owned());
        secrets.set(name, value).await.unwrap();
    }
    let (chatgpt, _reports) = start(Setup {
        secrets: secrets.clone(),
        http: HttpClients::new(),
    });
    chatgpt.look().await;

    for (client, code) in [("another", "client_mismatch"), ("known", "network_error")] {
        let (shown, page) = tokio::sync::oneshot::channel();
        let shown = Mutex::new(Some(shown));
        let show = |page: &str| {
            let shown = shown.lock().unwrap().take().unwrap();
            shown.send(page.to_owned()).is_ok()
        };
        let person = async {
            come_back(&page.await.unwrap(), client).await;
            if client == "known" {
                let (stream, _) = proxy.accept().await.unwrap();
                let mut stream = BufReader::new(stream);
                let mut line = String::new();
                stream.read_line(&mut line).await.unwrap();
                assert!(line.starts_with("CONNECT auth.openai.com:443 "), "{line}");
            }
        };
        let (failed, ()) = tokio::join!(chatgpt.sign_in("en", show, || true), person);
        assert_eq!(failed.unwrap_err().code, code);
        chatgpt.look().await;
        assert_eq!(chatgpt.watch().borrow().signed_in, Some(true));
        for (name, value) in kept {
            let found = secrets.get(name).await.unwrap();
            assert_eq!(found, Some(Secret::from(value.to_owned())), "{name}");
        }
    }
}
