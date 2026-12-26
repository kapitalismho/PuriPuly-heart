use std::collections::BTreeMap;
use std::fs;
use std::time::Duration;

use puripuly_local::Packages;
use puripuly_models::{
    Archive, Catalog, Hubs, Item, Package, Runtime, Setup, Status, Unpack, start,
};
use puripuly_network::HttpClients;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::time::timeout;

const WHOLE: usize = 100_000;
const PATIENCE: Duration = Duration::from_secs(20);

#[tokio::test]
async fn a_download_nobody_needs_now_keeps_what_has_arrived() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let _ = stream.read(&mut [0; 4096]).await.unwrap();
        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {WHOLE}\r\n\r\n");
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(&[7; WHOLE / 2]).await.unwrap();
        std::future::pending::<()>().await;
    });
    let runtime = Runtime {
        folder: "runtime",
        version: "1",
        entrypoint: "plugin.dll",
        archives: vec![Archive {
            url: format!("{address}/first.whl").leak(),
            bytes: WHOLE as u64,
            sha256: "0",
            unpack: Unpack::Named(&[]),
        }]
        .leak(),
        tree_sha256: "0",
    };
    let data = tempfile::tempdir().unwrap();
    let (models, _releases) = start(Setup {
        data: data.path().to_owned(),
        clients: HttpClients::new(),
        locale: "en".to_owned(),
        catalog: Catalog {
            hubs: Hubs {
                hugging_face: address.clone(),
                mirror: address.clone(),
                modelscope: address,
            },
            items: BTreeMap::from([(Package::SpeechCuda, Item::Runtime(runtime))]),
        },
    });
    let mut watch = models.watch();
    let mut until = async |wanted: fn(Status) -> bool| {
        let found = watch.wait_for(|now| wanted(now.of(Package::SpeechCuda).status));
        let found = timeout(PATIENCE, found).await;
        assert!(found.is_ok_and(|found| found.is_ok()));
    };
    let fetching = tokio::spawn(models.fetch_cuda());
    until(|status| matches!(status, Status::Downloading { percent: 1.. })).await;
    models.stop_fetching();
    assert_eq!(timeout(PATIENCE, fetching).await.unwrap().unwrap(), None);
    until(|status| status == Status::Missing).await;
    let kept = fs::read_dir(data.path().join("runtime/cuda/.staging"));
    let kept: u64 = kept
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum();
    assert!(kept > 0, "what had arrived is gone");
}
