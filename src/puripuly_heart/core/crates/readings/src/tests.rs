use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{Failure, FailureCategory};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::dictionary::{Package, Store, UNIDIC_LITE};
use crate::japanese::Japanese;
use crate::resolution::resolve;
use crate::service::read;
use crate::{Annotation, Answer, DictionaryStatus, Language, Languages, ReadingsHandle};

const ARCHIVE: &str = "PURIPULY_UNIDIC_LITE_ARCHIVE";

#[expect(deprecated, reason = "the other provider needs a C toolchain")]
fn client() -> reqwest::Client {
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::new()
}

fn archive() -> PathBuf {
    std::env::var_os(ARCHIVE)
        .unwrap_or_else(|| panic!("{ARCHIVE} does not name the archive"))
        .into()
}

fn values(name: &str) -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/readings")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn payload(annotation: &Annotation) -> Value {
    annotation
        .spans()
        .iter()
        .map(|span| {
            let mut value = json!({"start": span.start, "end": span.end, "text": span.text});
            if let Some(reading) = &span.reading {
                value["reading"] = json!(reading.text);
                value["language"] = json!(reading.language);
                value["scheme"] = json!(match reading.language {
                    Language::Japanese => "furigana",
                    Language::Korean => "rr",
                    Language::Chinese => "pinyin",
                });
            }
            value
        })
        .collect()
}

fn annotate(case: &Value, japanese: Option<&Japanese>) -> Value {
    let text: Arc<str> = case["text"].as_str().unwrap().into();
    let mut end = 0;
    let heard: Vec<_> = case["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| {
            let start = end;
            end += run[0].as_str().unwrap().len();
            LanguageRun {
                text: start..end,
                language: run[1].as_str().unwrap().into(),
            }
        })
        .collect();
    let enabled = |language: &str| {
        case["enabled"]
            .as_array()
            .unwrap()
            .contains(&json!(language))
    };
    let languages = Languages {
        japanese: enabled("ja"),
        korean: enabled("ko"),
        chinese: enabled("zh"),
    };
    let runs = resolve(&text, case["language"].as_str().unwrap(), &heard, languages);
    payload(&read(&text, &runs, japanese))
}

fn needs_dictionary(case: &Value) -> bool {
    case["spans"]
        .as_array()
        .unwrap()
        .iter()
        .any(|span| span["language"] == "ja")
}

fn assert_same(cases: impl Iterator<Item = Value>, japanese: Option<&Japanese>) {
    let different: Vec<_> = cases
        .filter_map(|case| {
            let spans = annotate(&case, japanese);
            (spans != case["spans"]).then(|| {
                format!(
                    "{}\n  python {}\n  rust   {spans}",
                    case["text"], case["spans"]
                )
            })
        })
        .collect();
    assert!(
        different.is_empty(),
        "{} lines differ\n{}",
        different.len(),
        different.join("\n")
    );
}

#[test]
fn chinese_and_korean_lines_read_as_in_python() {
    let cases = ["chinese.json", "korean.json", "contexts.json"]
        .into_iter()
        .flat_map(values);
    assert_same(cases.filter(|case| !needs_dictionary(case)), None);
}

#[test]
#[ignore = "needs unidic-lite-1.0.8.tar.gz (47 MB, from PyPI); name it in PURIPULY_UNIDIC_LITE_ARCHIVE"]
fn japanese_lines_read_as_in_python() {
    let archive = archive();
    let models = tempfile::tempdir().unwrap();
    let store = Store::new(models.path(), UNIDIC_LITE);
    store
        .convert(
            File::open(archive).unwrap(),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    store.promote().unwrap();
    let (japanese, _) = store.open().unwrap();
    let cases = ["japanese.json", "contexts.json"]
        .into_iter()
        .flat_map(values);
    assert_same(cases, Some(&japanese));
}

async fn serve(body: Vec<u8>, sent: usize) -> &'static str {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.read(&mut [0; 4096]).await;
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(&body[..sent]).await;
            if sent < body.len() {
                std::future::pending::<()>().await;
            }
        }
    });
    format!("http://{address}").leak()
}

async fn settled(handle: &ReadingsHandle, wanted: DictionaryStatus) {
    let mut states = handle.dictionary();
    tokio::time::timeout(
        Duration::from_secs(60),
        states.wait_for(|state| state.status == wanted),
    )
    .await
    .unwrap()
    .unwrap();
}

#[tokio::test]
async fn a_damaged_or_cancelled_download_leaves_nothing_behind() {
    let models = tempfile::tempdir().unwrap();
    let damaged = serve(vec![0; 1000], 1000).await;
    let package = Package {
        origin: damaged,
        china_mirrors: [damaged; 2],
        bytes: 1000,
        ..UNIDIC_LITE
    };
    let handle = ReadingsHandle::with(Store::new(models.path(), package), Ok(client()));
    assert_eq!(handle.download().await.unwrap_err().code, "checksum_failed");
    let state = handle.dictionary().borrow().clone();
    assert_eq!(
        (state.status, state.failure.unwrap().code.as_str()),
        (DictionaryStatus::Missing, "checksum_failed")
    );
    assert_eq!(std::fs::read_dir(models.path()).unwrap().count(), 0);

    let stalled = serve(vec![0; 1000], 500).await;
    let package = Package {
        origin: stalled,
        china_mirrors: [stalled; 2],
        bytes: 1000,
        ..UNIDIC_LITE
    };
    let handle = ReadingsHandle::with(Store::new(models.path(), package), Ok(client()));
    let other = handle.clone();
    let download = tokio::spawn(async move { other.download().await });
    settled(&handle, DictionaryStatus::Downloading { percent: 15 }).await;
    assert_eq!(handle.download().await.unwrap_err().code, "task_busy");
    assert!(handle.cancel());
    assert_eq!(download.await.unwrap().unwrap_err().code, "cancelled");
    let state = handle.dictionary().borrow().clone();
    assert_eq!(
        (state.status, state.failure),
        (DictionaryStatus::Missing, None)
    );
    assert_eq!(std::fs::read_dir(models.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn without_a_client_only_the_download_fails() {
    let models = tempfile::tempdir().unwrap();
    let failure = Failure::new(
        "http",
        "start",
        "tls_failed",
        FailureCategory::Configuration,
    );
    let handle = ReadingsHandle::start(models.path(), Err(failure.clone()));
    let languages = Languages {
        japanese: true,
        korean: true,
        chinese: false,
    };
    handle.configure(languages, "en");
    let mut states = handle.dictionary();
    let shown = states.wait_for(|state| state.failure.is_some());
    let shown = tokio::time::timeout(Duration::from_secs(5), shown).await;
    assert_eq!(shown.unwrap().unwrap().failure, Some(failure.clone()));
    settled(&handle, DictionaryStatus::Missing).await;
    let Answer::Now(annotation) = handle.annotate(&"같이".into(), "ko", &[]) else {
        panic!("Korean needs no download");
    };
    assert_eq!(
        annotation.spans()[0]
            .reading
            .as_ref()
            .unwrap()
            .text
            .as_ref(),
        "gachi"
    );
    handle.configure(Languages::default(), "en");
    handle.close().await;
    let handle = ReadingsHandle::start(models.path(), Err(failure.clone()));
    assert_eq!(handle.download().await.unwrap_err(), failure);
}

#[tokio::test]
async fn closing_while_the_dictionary_is_checked_starts_no_download() {
    let models = tempfile::tempdir().unwrap();
    let stalled = serve(vec![0; 1000], 500).await;
    let package = Package {
        origin: stalled,
        china_mirrors: [stalled; 2],
        bytes: 1000,
        ..UNIDIC_LITE
    };
    let handle = ReadingsHandle::with(Store::new(models.path(), package), Ok(client()));
    let japanese = Languages {
        japanese: true,
        ..Languages::default()
    };
    handle.configure(japanese, "en");
    tokio::task::yield_now().await;
    let closed = tokio::time::timeout(Duration::from_secs(5), handle.close()).await;
    assert!(closed.is_ok(), "closing waited for a download");
    assert_eq!(handle.download().await.unwrap_err().code, "cancelled");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs unidic-lite-1.0.8.tar.gz (47 MB, from PyPI); name it in PURIPULY_UNIDIC_LITE_ARCHIVE"]
async fn turning_furigana_on_fetches_the_dictionary_once() {
    let bytes = std::fs::read(archive()).unwrap();
    let length = bytes.len();
    let origin = serve(bytes, length).await;
    let models = tempfile::tempdir().unwrap();
    let open = || {
        let package = Package {
            origin,
            china_mirrors: ["http://127.0.0.1:9"; 2],
            ..UNIDIC_LITE
        };
        ReadingsHandle::with(Store::new(models.path(), package), Ok(client()))
    };
    let japanese = Languages {
        japanese: true,
        ..Languages::default()
    };
    let line: Arc<str> = "東京へ".into();
    let read = |handle: &ReadingsHandle| match handle.annotate(&line, "ja", &[]) {
        Answer::Now(annotation) => annotation.spans()[0]
            .reading
            .as_ref()
            .map(|reading| reading.text.to_string()),
        answer => panic!("{answer:?}"),
    };

    let handle = open();
    handle.configure(japanese, "en");
    assert_eq!(handle.annotate(&line, "ja", &[]), Answer::Later);
    let mut states = handle.dictionary();
    let shown = tokio::spawn(async move {
        let mut shown = Vec::new();
        while states.changed().await.is_ok() {
            let status = states.borrow_and_update().status;
            if status == DictionaryStatus::Installed {
                break;
            }
            shown.extend(status.percent());
        }
        shown
    });
    settled(&handle, DictionaryStatus::Downloading { percent: 60 }).await;
    assert_eq!(read(&handle), None);
    let mut changes = handle.changes();
    changes.mark_unchanged();
    tokio::time::timeout(Duration::from_secs(60), changes.changed())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(read(&handle).as_deref(), Some("とうきょう"));
    let shown = shown.await.unwrap();
    assert!(shown.is_sorted(), "{shown:?}");
    handle.refresh();
    let again = tokio::time::timeout(Duration::from_secs(3), changes.changed()).await;
    assert!(again.is_err(), "an unchanged dictionary was opened again");
    handle.close().await;

    let handle = open();
    let mut changes = handle.changes();
    handle.configure(japanese, "en");
    changes.mark_unchanged();
    assert_eq!(handle.annotate(&line, "ja", &[]), Answer::Later);
    changes.changed().await.unwrap();
    assert_eq!(read(&handle).as_deref(), Some("とうきょう"));
    assert_eq!(handle.delete().await.unwrap_err().code, "model_in_use");
    handle.configure(Languages::default(), "en");
    assert_eq!(handle.annotate(&line, "ja", &[]), Answer::Unreadable);
    handle.delete().await.unwrap();
    assert_eq!(
        handle.dictionary().borrow().status,
        DictionaryStatus::Missing
    );
    assert_eq!(std::fs::read_dir(models.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn the_dictionary_comes_from_the_next_source_when_one_fails() {
    let (asked, mut order) = tokio::sync::mpsc::unbounded_channel();
    let good = vec![7; 1000];
    let source = async |name: &'static str, status: &'static str, body: Vec<u8>| {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let asked = asked.clone();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let _ = asked.send(name);
                let _ = stream.read(&mut [0; 4096]).await;
                let length = body.len();
                let head = format!(
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {length}\r\n\r\n"
                );
                let _ = stream.write_all(head.as_bytes()).await;
                let _ = stream.write_all(&body).await;
            }
        });
        &*format!("http://{address}").leak()
    };
    let origin = source("origin", "503 Busy", Vec::new()).await;
    let damaged = source("damaged", "200 OK", vec![0; 1000]).await;
    let whole = source("whole", "200 OK", good.clone()).await;
    let models = tempfile::tempdir().unwrap();
    let store = |mirrors| {
        let package = Package {
            origin,
            china_mirrors: mirrors,
            bytes: 1000,
            sha256: "df1329c8b6c7cf3740bbe2f8bab34d253a8d9534a79dceea18177081fdf9f0e9",
            ..UNIDIC_LITE
        };
        Store::new(models.path(), package)
    };
    let mut names = || std::iter::from_fn(|| order.try_recv().ok()).collect::<Vec<_>>();
    let never = CancellationToken::new();
    for (china, expected) in [
        (false, &["origin", "damaged", "whole"][..]),
        (true, &["damaged", "whole"]),
    ] {
        let store = store([damaged, whole]);
        let mut file = store
            .download(&client(), china, &never, |_| {})
            .await
            .unwrap();
        let mut content = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut content).unwrap();
        assert!(content == good);
        assert_eq!(names(), expected);
    }
    for (china, code) in [(false, "checksum_failed"), (true, "source_unavailable")] {
        let store = store([damaged; 2]);
        let failed = store.download(&client(), china, &never, |_| {}).await;
        assert_eq!(failed.unwrap_err().failure("download").code, code);
    }
}

#[tokio::test]
async fn a_damaged_dictionary_is_fetched_again() {
    let models = tempfile::tempdir().unwrap();
    let source = serve(vec![0; 1000], 500).await;
    let package = Package {
        origin: source,
        china_mirrors: [source; 2],
        bytes: 1000,
        converted_bytes: 4,
        ..UNIDIC_LITE
    };
    let folder = models.path().join("unidic-lite-1.0.8-vibrato");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("system.dic"), "damn").unwrap();
    let handle = ReadingsHandle::with(Store::new(models.path(), package), Ok(client()));
    settled(&handle, DictionaryStatus::Invalid).await;
    let japanese = Languages {
        japanese: true,
        ..Languages::default()
    };
    handle.configure(japanese, "en");
    settled(&handle, DictionaryStatus::Downloading { percent: 15 }).await;
    handle.close().await;
}
