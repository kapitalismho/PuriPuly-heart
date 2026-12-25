use puripuly_base::speech::{Outcome, SourceLanguage};
use puripuly_base::{Channel, FailureCategory};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{News, Order, Refusal};
use puripuly_settings::SonioxStt;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use url::Url;

use crate::soniox::{Soniox, check};
use crate::stand_in::{Caller, StandIn, Talk, notices_silence};

fn service(server: &StandIn) -> Soniox {
    let settings = SonioxStt {
        endpoint: format!("ws://127.0.0.1:{}/first", server.port),
        ..SonioxStt::default()
    };
    Soniox::new(
        settings,
        Vec::new(),
        Secret::new("test-key"),
        HttpClients::new(),
    )
}

fn heard(seq: u64, text: &str) -> Value {
    json!({"seq": seq, "tokens": [{"text": text, "is_final": true}]})
}

async fn next(caller: &mut Caller) -> Message {
    loop {
        let message = caller.heard().await;
        let said = message
            .to_text()
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .unwrap_or_default();
        if said["type"] != "ping" {
            return message;
        }
        caller.tell(json!({"type": "pong", "id": said["id"]})).await;
    }
}

async fn lost(talk: &mut Talk) -> Refusal {
    loop {
        match talk.news().await {
            News::Lost(refusal) => return refusal,
            News::Closed { outcome, .. } => panic!("{outcome:?}"),
            _ => {}
        }
    }
}

#[tokio::test]
async fn a_sentence_goes_on_where_the_line_was_cut() {
    let server = StandIn::new().await;
    let service = service(&server);
    let mut talk = Talk::open(&service, Channel::Own);
    talk.begin(1);
    talk.sound(1);
    let mut first = server.answer().await;
    assert_eq!(first.asked.uri().path(), "/first");
    assert_eq!(first.read().await["enable_reconnect"], true);
    let url = format!("ws://127.0.0.1:{}/again", server.port);
    first
        .tell(json!({"type": "reconnect", "reconnect_token": "one", "reconnect_url": url}))
        .await;
    assert_eq!(next(&mut first).await.into_data().len(), 1_024);
    first.tell(heard(1, "hel")).await;
    while !matches!(talk.news().await, News::Guess { .. }) {}
    talk.sound(1);
    assert!(matches!(next(&mut first).await, Message::Binary(_)));
    first.cut();

    let mut second = server.answer().await;
    assert_eq!(second.asked.uri().path(), "/again");
    assert_eq!(second.asked.headers()["authorization"], "Bearer test-key");
    let expected = json!({"type": "reconnect", "reconnect_token": "one", "last_seq": 1});
    assert_eq!(second.read().await, expected);
    talk.end(1);
    second
        .tell(json!({"type": "reconnected", "reconnect_token": "two", "last_request": 1}))
        .await;
    assert_eq!(next(&mut second).await.into_data().len(), 1_024);
    let last = next(&mut second).await.into_text().unwrap();
    assert_eq!(*last, *r#"{"type":"finalize"}"#);
    second.tell(heard(1, "hel")).await;
    second.tell(heard(2, "lo")).await;
    second.tell(heard(3, "<fin>")).await;
    let outcome = loop {
        match talk.news().await {
            News::Closed { outcome, .. } => break outcome,
            News::Lost(refusal) => panic!("{refusal:?}"),
            _ => {}
        }
    };
    let Outcome::Final(transcript) = outcome else {
        panic!("{outcome:?}");
    };
    assert_eq!(&*transcript.text, "hello");
    talk.order(Order::Finish);
    let goodbye = next(&mut second).await;
    assert!(matches!(goodbye, Message::Close(Some(frame)) if u16::from(frame.code) == 1000));
    drop(second);
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_refusal_says_whether_to_come_again() {
    let server = StandIn::new().await;
    let service = service(&server);
    for (status, category, again) in [
        ("401 Unauthorized", FailureCategory::Authentication, false),
        ("403 Forbidden", FailureCategory::Authorization, false),
        ("429 Too Many Requests", FailureCategory::RateLimit, true),
        (
            "503 Service Unavailable",
            FailureCategory::Unavailable,
            true,
        ),
    ] {
        let mut talk = Talk::open(&service, Channel::Own);
        server.reply(status, "").await;
        let refusal = lost(&mut talk).await;
        assert_eq!((refusal.failure.category, refusal.again), (category, again));
        assert_eq!(talk.news().await, News::Released);
    }
    let mut talk = Talk::open(&service, Channel::Own);
    let mut caller = server.answer().await;
    caller.read().await;
    caller
        .tell(json!({"error_code": 401, "error_type": "unauthenticated", "error_message": "no"}))
        .await;
    caller.hang_up(1000).await;
    let refusal = lost(&mut talk).await;
    assert_eq!(refusal.failure.category, FailureCategory::Authentication);
    assert_eq!(&*refusal.failure.code, "stt.soniox_request_failed");
    assert!(!refusal.again);
    let mut talk = Talk::open(&service, Channel::Own);
    let mut caller = server.answer().await;
    caller.read().await;
    caller
        .tell(json!({"error_code": 409, "error_type": "connection_replaced"}))
        .await;
    assert!(lost(&mut talk).await.again);
    let goodbye = next(&mut caller).await;
    assert!(matches!(goodbye, Message::Close(Some(frame)) if u16::from(frame.code) == 4000));
}

#[tokio::test]
async fn a_close_code_says_whether_to_come_again() {
    let server = StandIn::new().await;
    let service = service(&server);
    for (code, again) in [
        (1000, true),
        (1001, true),
        (1008, false),
        (1011, true),
        (1012, true),
        (4000, false),
    ] {
        let mut talk = Talk::open(&service, Channel::Peer);
        talk.begin(1);
        talk.sound(1);
        let mut caller = server.answer().await;
        caller.read().await;
        caller.hang_up(code).await;
        assert_eq!(lost(&mut talk).await.again, again, "{code}");
    }
}

#[tokio::test]
async fn a_key_is_checked_by_the_first_answer_and_is_good_without_one() {
    let server = StandIn::new().await;
    let endpoint = Url::parse(&format!("ws://127.0.0.1:{}", server.port)).unwrap();
    let http = HttpClients::new();
    let key = Secret::new("test-key");
    for (answer, category) in [
        (Some(json!({"tokens": []})), None),
        (
            Some(json!({"error_code": 401, "error_message": "no"})),
            Some(FailureCategory::Authentication),
        ),
        (None, None),
    ] {
        let checking = check(&http, &key, &endpoint);
        let answering = async {
            let mut caller = server.answer().await;
            assert_eq!(caller.read().await["model"], "stt-rt-v6");
            if let Some(answer) = answer {
                caller.tell(answer).await;
                caller.is_left().await;
            } else {
                tokio::time::pause();
            }
            caller
        };
        let (checked, _caller) = tokio::join!(checking, answering);
        assert_eq!(checked.err().map(|failure| failure.category), category);
    }
}

#[tokio::test]
async fn the_line_itself_does_not_ping_as_in_python() {
    let server = StandIn::new().await;
    let source = SourceLanguage::Fixed("en".into());
    let (_, line, _) = service(&server)
        .prepare(Channel::Own, None, &source)
        .unwrap();
    assert_eq!(notices_silence(&line).await, None);
}
