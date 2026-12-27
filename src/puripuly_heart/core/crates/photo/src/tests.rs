use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jiff::civil::date;
use puripuly_base::{FileId, Time};
use puripuly_captions::{Programs, steamvr_absent};
use puripuly_messages::photo::{FontHint, LayoutHint, MOST_BLOCKS, PhotoBackend, PhotoPhase};
use puripuly_network::{HttpClients, Secret};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::answer::{Answer, Block, Found, Naming};
use crate::camera::is_a_photo_here;
use crate::coordinates::{Coordinates, measured};
use crate::machine::{Capture, Effect, Event, Machine, Plan, Route};
use crate::picture::{Picture, Space};
use crate::problem::Problem;
use crate::program::{Program, Start};
use crate::prompt::{Boxes, Detail, contract, prompt};
use crate::service::custom::{self, Server};
use crate::service::{Manner, Model, News, Question, Tuning, chatgpt, google, relay, responses};
use crate::way;
use crate::wire::Written;

const DETAILS: [(&str, Detail); 3] = [
    ("plain", Detail::Plain),
    ("layout", Detail::Layout),
    ("font", Detail::LayoutAndFont),
];

fn exported(name: &str) -> Value {
    let values = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../protocol/values/photo");
    let content = fs::read(values.join(name).with_extension("json")).unwrap();
    serde_json::from_slice(&content).unwrap()
}

fn items(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn numbers<const N: usize>(value: &Value) -> [f64; N] {
    let numbers: Vec<_> = items(value)
        .iter()
        .map(|number| number.as_f64().unwrap())
        .collect();
    numbers.try_into().unwrap()
}

fn digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn picture(size: [u32; 2], scale: f64, offset: [u32; 2]) -> Arc<Picture> {
    Arc::new(Picture {
        path: PathBuf::from("source.png"),
        jpeg_base64: "/9j/2Q==".into(),
        size,
        scale,
        offset,
        preparation_ms: 0.0,
    })
}

fn question(size: [u32; 2], language: &str) -> Question {
    Question {
        picture: picture(size, 0.5, [0, 0]),
        language: language.into(),
    }
}

fn model(name: &str) -> Model {
    [Model::Helium, Model::FlashLite]
        .into_iter()
        .find(|model| model.as_str() == name)
        .unwrap()
}

fn body(service: &str, question: &Question, detail: Detail) -> Vec<u8> {
    match service {
        "openai" => responses::body(question, detail),
        "relay" => relay::body(question, &"0".repeat(32)),
        "chatgpt" => chatgpt::message(question, detail).into_bytes(),
        google => {
            let manner = Manner {
                detail,
                ..Manner::default()
            };
            Written::Compact.write(&google::body(question, model(google), manner))
        }
    }
}

#[test]
fn the_relay_contract_is_the_same_text() {
    assert_eq!(
        serde_json::to_string(&contract()).unwrap(),
        serde_json::to_string(&exported("contract")).unwrap()
    );
}

#[test]
fn every_service_is_asked_with_the_same_bytes() {
    let exported = exported("requests");
    for case in items(&exported["whole"]) {
        let question = question([2560, 1440], "ko");
        let sent = body(text(&case["service"]), &question, Detail::default());
        assert_eq!(String::from_utf8(sent).unwrap(), text(&case["body"]));
    }
    for case in items(&exported["digests"]) {
        let detail = DETAILS.iter().find(|(name, _)| case[2] == *name).unwrap();
        let question = question([1440, 2560], text(&case[1]));
        let sent = body(text(&case[0]), &question, detail.1);
        assert_eq!(digest(&sent), text(&case[3]), "{case}");
    }
    for case in items(&exported["tuned"]) {
        let named = |name: &Value, known: [&'static str; 3]| {
            let mut known = known.into_iter();
            known.rfind(|known| name == *known)
        };
        let thinking = named(
            &text(&case[1]).to_uppercase().into(),
            ["MINIMAL", "LOW", "MEDIUM"],
        );
        let resolution = named(
            &case[2],
            ["", "MEDIA_RESOLUTION_HIGH", "MEDIA_RESOLUTION_ULTRA_HIGH"],
        );
        let manner = Manner {
            detail: Detail::default(),
            tuning: Tuning {
                thinking,
                resolution,
            },
        };
        let question = question([2560, 1440], "ko");
        let sent = google::body(&question, model(text(&case[0])), manner);
        assert_eq!(digest(&Written::Compact.write(&sent)), text(&case[3]));
    }
}

fn server(endpoint: String, options: &Value) -> Server {
    Server {
        identity: String::new(),
        endpoint,
        model: "own-model".to_owned(),
        key: Some(Secret::new("test-key")),
        options: options.as_object().unwrap().clone(),
        without_schema: false.into(),
    }
}

#[test]
fn a_custom_server_is_asked_and_measured_with_the_same_words() {
    let exported = exported("requests");
    for case in items(&exported["custom"]) {
        let mode = Coordinates::parse(text(&case["mode"])).unwrap();
        let prompt = prompt("ko", [1280, 720], Boxes::Stated(mode), Detail::default());
        let server = server(String::new(), &case["options"]);
        let (body, _) = custom::body(&server, "/9j/2Q==", &prompt);
        let sent = Written::Compact.write(&body.into());
        assert_eq!(String::from_utf8(sent).unwrap(), text(&case["body"]));
    }
    let measuring = &exported["measuring"];
    let prompt = custom::measuring_prompt();
    assert_eq!(prompt.instructions, text(&measuring["instructions"]));
    assert_eq!(prompt.user_message, text(&measuring["user_message"]));
    assert_eq!(prompt.schema.to_string(), measuring["schema"].to_string());
}

fn named<T: serde::Serialize + Default + PartialEq>(hint: &T) -> Option<Value> {
    (*hint != T::default()).then(|| serde_json::to_value(hint).unwrap())
}

fn told_block(block: &Block, exported: &Value) -> Value {
    let whole = block.bbox.map(|edge| edge as i64);
    let mut told = json!({
        "bbox": whole,
        "source": block.source,
        "translation": block.translation,
    });
    let layout = match exported.get("layout") {
        Some(layout) if layout == "auto" && block.layout == LayoutHint::Auto => {
            Some(layout.clone())
        }
        _ => named(&block.layout),
    };
    if let Some(layout) = layout {
        told["layout"] = layout;
    }
    if block.font != FontHint::Legacy {
        told["font"] = serde_json::to_value(block.font).unwrap();
    }
    told
}

#[test]
fn every_answer_is_read_into_the_same_blocks() {
    for case in items(&exported("answers")) {
        let mut answer = Answer::new(match text(&case["naming"]) {
            "google" => Naming::Google,
            "any" => Naming::Any,
            _ => Naming::Pixels,
        });
        let mut blocks = Vec::new();
        for (at, chunk) in items(&case["chunks"]).iter().enumerate() {
            let found = answer.read(text(chunk));
            let exported = case["events"].get(at).map(items);
            if let Some(exported) = exported {
                assert_eq!(found.len(), exported.len(), "{case}");
            }
            for (at, found) in found.into_iter().enumerate() {
                let exported = exported.map_or(&Value::Null, |exported| &exported[at]);
                let told = match &found {
                    Found::Box { index, bbox } => json!({
                        "index": index,
                        "bbox": bbox.map(|edge| edge as i64),
                        "kind": "bbox_ready",
                    }),
                    Found::Source { index, source } => json!({
                        "index": index,
                        "bbox": exported["bbox"],
                        "source": source,
                        "kind": "source_ready",
                    }),
                    Found::Block { index, block } => {
                        let mut told = told_block(block, exported);
                        told["index"] = (*index).into();
                        told["kind"] = "block_complete".into();
                        told
                    }
                };
                if !exported.is_null() {
                    assert_eq!(&told, exported, "{case}");
                }
                if let Found::Block { block, .. } = found {
                    blocks.push(block);
                }
            }
        }
        match (&case["blocks"], answer.finish()) {
            (Value::Null, finished) => assert!(finished.is_err(), "{case}"),
            (exported, finished) => {
                assert!(finished.is_ok(), "{case}");
                let exported = items(exported);
                assert_eq!(blocks.len(), exported.len(), "{case}");
                for (block, exported) in blocks.iter().zip(exported) {
                    assert_eq!(&told_block(block, exported), exported);
                }
            }
        }
    }
}

fn response(answer: &Value) -> reqwest::Response {
    let mut response = http::Response::builder().status(answer["status"].as_u64().unwrap() as u16);
    for (name, value) in answer["headers"].as_object().unwrap() {
        response = response.header(name, text(value));
    }
    response
        .body(text(&answer["body"]).to_owned())
        .unwrap()
        .into()
}

fn problem(problem: Problem) -> Value {
    let mut told = json!({ "code": problem.code });
    if problem.again {
        told["again"] = true.into();
    }
    if problem.quota {
        told["quota"] = true.into();
    }
    if let Some(wait) = problem.wait {
        told["wait"] = wait.as_secs().into();
    }
    told
}

fn heard(mut news: mpsc::UnboundedReceiver<News>, end: Result<(), Problem>) -> Value {
    let mut told = json!({ "text": "" });
    let mut whole = String::new();
    while let Ok(news) = news.try_recv() {
        match news {
            News::Text(text) => whole.push_str(&text),
            News::Finished { model, usage } => {
                told["model"] = model.into();
                told["usage"] = usage;
            }
            _ => {}
        }
    }
    told["text"] = whole.into();
    if let Err(end) = end {
        told["problem"] = problem(end);
    }
    told
}

#[tokio::test]
async fn every_answer_of_a_service_means_the_same() {
    let exported = exported("services");
    for service in ["google", "openai", "relay"] {
        for case in items(&exported[service]) {
            let (told, news) = mpsc::unbounded_channel();
            let response = response(&case["answer"]);
            let end = match service {
                "google" => google::answered(response, Model::Helium, &told).await,
                "openai" => responses::answered(response, &told).await,
                _ => relay::answered(response, |_| Problem::TRANSPORT, &told).await,
            };
            assert_eq!(heard(news, end), case["heard"], "{service}: {case}");
        }
    }
    for case in items(&exported["chatgpt"]) {
        let (told, news) = mpsc::unbounded_channel();
        let mut answer = responses::Heard::default();
        let mut end = Err(Problem::TRANSPORT);
        for event in items(&case["events"]) {
            let event = match event {
                Value::String(text) => serde_json::from_str(text).ok(),
                event => Some(event.clone()),
            };
            let Some(Value::Object(event)) = event else {
                end = Err(Problem::INVALID);
                break;
            };
            let said = answer.hear(&event, false, |text| {
                let _ = told.send(News::Text(text));
            });
            match said {
                Ok(None) => {}
                Ok(Some(finished)) => {
                    let _ = told.send(finished);
                    end = Ok(());
                    break;
                }
                Err(problem) => {
                    end = Err(problem);
                    break;
                }
            }
        }
        assert_eq!(heard(news, end), case["heard"], "chatgpt: {case}");
    }
}

async fn serve(listener: TcpListener, answers: Vec<Value>) -> Vec<Value> {
    let mut bodies = Vec::new();
    for answer in answers {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let body = loop {
            stream.read_buf(&mut request).await.unwrap();
            let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") else {
                continue;
            };
            let head = String::from_utf8_lossy(&request[..end]).to_lowercase();
            let length = head.split("content-length: ").nth(1).unwrap();
            let length: usize = length.lines().next().unwrap().parse().unwrap();
            if request.len() >= end + 4 + length {
                break request.split_off(end + 4);
            }
        };
        bodies.push(serde_json::from_slice(&body).unwrap());
        let content = text(&answer["body"]);
        let mut head = format!(
            "HTTP/1.1 {} X\r\ncontent-length: {}\r\nconnection: close\r\n",
            answer["status"],
            content.len()
        );
        for (name, value) in answer["headers"].as_object().unwrap() {
            head.push_str(&format!("{name}: {}\r\n", text(value)));
        }
        let whole = format!("{head}\r\n{content}");
        stream.write_all(whole.as_bytes()).await.unwrap();
        stream.shutdown().await.unwrap();
    }
    bodies
}

#[tokio::test]
async fn every_answer_of_a_custom_server_means_the_same() {
    let http = HttpClients::new();
    for case in items(&exported("services")["custom"]) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(serve(listener, items(&case["answers"]).to_vec()));
        let server = server(format!("http://{address}/v1/chat/completions"), &json!({}));
        for exported in items(&case["heard"]) {
            let (told, news) = mpsc::unbounded_channel();
            let question = question([2560, 1440], "ko");
            let mode = Coordinates::PixelXyxy;
            let end = custom::ask(&server, &http, mode, &question, Detail::default(), &told).await;
            assert_eq!(&heard(news, end), exported, "{case}");
        }
        let schemas: Vec<_> = serving
            .await
            .unwrap()
            .iter()
            .map(|body| Value::from(body.get("response_format").is_some()))
            .collect();
        assert_eq!(schemas, items(&case["schemas"]), "{case}");
    }
}

#[test]
fn boxes_are_placed_in_the_picture_the_same_way() {
    for case in items(&exported("boxes")) {
        let size = numbers::<2>(&case["size"]).map(|side| side as u32);
        let offset = numbers::<2>(&case["offset"]).map(|side| side as u32);
        let picture = picture(size, case["scale"].as_f64().unwrap(), offset);
        for exported in items(&case["boxes"]) {
            let space = match text(&exported[0]) {
                "pixels" => Space::Service(Coordinates::PixelXyxy),
                "google" => Space::Service(Coordinates::NormalizedYxyx),
                mode => Space::Server(Coordinates::parse(mode).unwrap()),
            };
            match picture.place(numbers(&exported[1]), space) {
                Ok(placed) => {
                    assert_eq!(placed.bbox, numbers::<4>(&exported[2]), "{exported}");
                    assert_eq!(placed.corrected, exported[3], "{exported}");
                }
                Err(code) => assert_eq!(code, exported[2], "{exported}"),
            }
        }
    }
}

#[test]
fn a_custom_server_keeps_its_name_and_coordinates() {
    let exported = exported("coordinates");
    for case in items(&exported["measured"]) {
        let blocks: Vec<_> = items(&case["blocks"])
            .iter()
            .map(|block| Block {
                bbox: numbers(&block[1]),
                source: text(&block[0]).to_owned(),
                layout: LayoutHint::Auto,
                font: FontHint::Legacy,
                translation: String::new(),
            })
            .collect();
        let found = measured(&blocks).map(Coordinates::as_str);
        assert_eq!(found, case["coordinates"].as_str(), "{case}");
    }
    for case in items(&exported["servers"]) {
        let settings = serde_json::from_value(case["settings"].clone()).unwrap();
        let server = way::server(&settings, text(&case["key"]));
        let told = server.as_ref();
        assert_eq!(
            told.map(|server| server.identity.as_str()),
            case["identity"].as_str(),
            "{case}"
        );
        assert_eq!(
            told.map(|server| server.endpoint.as_str()),
            case["endpoint"].as_str()
        );
        let stated = told.and_then(|_| way::stated(&settings));
        assert_eq!(
            stated.map(Coordinates::as_str),
            case["coordinates"].as_str()
        );
    }
}

#[test]
fn an_endless_answer_fails_with_the_blocks_the_headset_can_show() {
    let photo = Uuid::nil();
    let capture = Capture {
        photo,
        path: Path::new("photo.png").into(),
        id: FileId { volume: 0, file: 0 },
        length: 0,
        shutter_unix_ms: 0,
        offered_until: Time(1),
    };
    let mut machine = Machine::new(date(2026, 1, 1), None, "en".into());
    let number = 1;
    let plan = Plan::OpenAi;
    for event in [
        Event::Route(Some(Route { number, plan })),
        Event::Captured(capture),
        Event::Service(News::Opened { took_ms: 0.0 }),
        Event::Pulled(photo),
        Event::Prepared {
            photo,
            attempt: 1,
            picture: Ok(picture([1280, 720], 1.0, [0, 0])),
        },
        Event::Service(News::Sent(None)),
    ] {
        machine.on_event(Time::ZERO, event);
    }
    let block = r#"{"bbox":[100,100,300,200],"source":"A","translation":"B"}"#;
    let answer = format!("{{\"blocks\":[{}", vec![block; MOST_BLOCKS + 1].join(","));
    let effects = machine.on_event(Time::ZERO, Event::Service(News::Text(answer)));
    assert!(effects.iter().any(|effect| matches!(effect, Effect::Leave)));
    let shown = machine.shown().unwrap();
    assert_eq!(shown.phase, PhotoPhase::Failed);
    assert_eq!(shown.blocks.len(), MOST_BLOCKS);
    assert!(shown.excluded_blocks.is_empty());
}

#[test]
fn only_a_photo_vrchat_saved_on_this_computer_is_looked_at() {
    for path in [
        r"C:\Pictures\VRChat\2026-01\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"D:\VRChat_1920x1080_2021-01-01_00-00-00.999.png",
        r"C:/a/VRChat_2026-01-02_03-04-05.678_2048x1440_Player.PNG",
    ] {
        assert!(is_a_photo_here(Path::new(path)), "{path}");
    }
    for path in [
        r"\\there\share\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"\\?\UNC\there\share\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"\\?\C:\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"\\.\pipe\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"\VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"C:VRChat_2026-01-02_03-04-05.678_1920x1080.png",
        r"C:\Pictures\bank.png",
        r"C:\VRChat_2026-01-02_03-04-05.678_1920x1080.png:other.png",
    ] {
        assert!(!is_a_photo_here(Path::new(path)), "{path}");
    }
}

#[test]
fn only_the_renderer_in_the_headset_needs_steamvr() {
    let refused = |backend| {
        let nowhere = PathBuf::from("nowhere");
        let start = Start {
            program: Program::Overlay(Programs {
                directory: nowhere.clone(),
                checkout: None,
                window: None,
            }),
            backend,
            runtime: nowhere.clone(),
            calibration: nowhere.clone(),
            fonts: nowhere,
        };
        start.launch().err().unwrap()
    };
    let expected = if steamvr_absent() {
        "SteamVrNotRunning: vrserver.exe is not running"
    } else {
        "MissingExecutable"
    };
    assert!(refused(PhotoBackend::Openvr).starts_with(expected));
    assert!(refused(PhotoBackend::Offscreen).starts_with("MissingExecutable"));
}
