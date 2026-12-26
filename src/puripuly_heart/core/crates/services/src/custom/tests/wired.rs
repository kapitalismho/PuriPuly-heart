use puripuly_base::speech::{Boundary, Outcome, Position, SourceLanguage};
use puripuly_base::{Channel, Clock, FailureCategory, Time};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{News, Order, Refusal, Session};
use puripuly_settings::{CustomStt, RealtimeProfile, SttProvider};
use serde_json::json;
use std::time::Duration;

use tokio::io::AsyncWriteExt;
use tokio::time::Instant;

use crate::custom::{Custom, Realtime};
use crate::samples;
use crate::session::{Effect, Event, Machine};
use crate::stand_in::{StandIn, Talk, notices_silence};
use crate::wire::WireEvent;

fn service(server: &StandIn, provider: SttProvider) -> Custom {
    let settings = CustomStt {
        endpoint: format!("http://127.0.0.1:{}", server.port),
        model: "whisper-1".into(),
        ..CustomStt::default()
    };
    Custom::new(
        provider,
        settings,
        Secret::new("test-key"),
        HttpClients::new(),
    )
}

async fn result(talk: &mut Talk) -> Result<Outcome, Refusal> {
    received_and_result(talk).await.1
}

async fn received_and_result(talk: &mut Talk) -> (Vec<News>, Result<Outcome, Refusal>) {
    let mut received = Vec::new();
    loop {
        match talk.news().await {
            News::Closed { outcome, .. } => return (received, Ok(outcome)),
            news @ News::Sent { .. } => received.push(news),
            News::Lost(refusal) => return (received, Err(refusal)),
            _ => {}
        }
    }
}

#[tokio::test]
async fn a_file_is_sent_and_its_text_comes_back() {
    let server = StandIn::new().await;
    let service = service(&server, SttProvider::CustomOffline);
    let mut talk = Talk::open(&service, Channel::Own);
    for (number, answer, text) in [
        (1, r#"{"text": " hello "}"#, Some("hello")),
        (2, r#"{"transcription": {"text": "there"}}"#, Some("there")),
        (3, r#"{"text": ""}"#, None),
    ] {
        talk.begin(number);
        talk.sound(number);
        talk.end(number);
        let (head, body) = server.reply_to_all("200 OK", answer).await;
        assert!(head.starts_with("POST /v1/audio/transcriptions "));
        assert!(
            head.to_lowercase()
                .contains("authorization: bearer test-key")
        );
        let wave = body.windows(4).position(|bytes| bytes == b"RIFF").unwrap();
        assert_eq!(body[wave + 40..wave + 44], 1_024_u32.to_le_bytes());
        let fields = String::from_utf8_lossy(&body[..wave]);
        assert!(
            fields.contains("name=\"file\"; filename=\"speech.wav\""),
            "{fields}"
        );
        let (received, result) = received_and_result(&mut talk).await;
        let whole = News::Sent {
            segment: Some(samples::segment(number)),
            up_to: Position(512),
        };
        assert_eq!(received, [whole]);
        let heard = match result.unwrap() {
            Outcome::Final(transcript) => Some(transcript.text.to_string()),
            Outcome::Empty => None,
            outcome => panic!("{outcome:?}"),
        };
        assert_eq!(heard.as_deref(), text);
    }
}

#[tokio::test]
async fn a_refused_file_costs_the_channel_only_what_it_must() {
    let server = StandIn::new().await;
    let service = service(&server, SttProvider::CustomOffline);
    for (status, answer, code, again) in [
        ("401 Unauthorized", "", "stt.auth_failure", Some(false)),
        (
            "404 Not Found",
            "",
            "stt.compatibility_mismatch",
            Some(false),
        ),
        (
            "400 Bad Request",
            "no such MODEL",
            "stt.model_unavailable",
            Some(false),
        ),
        ("503 Service Unavailable", "", "stt.unreachable", Some(true)),
        ("200 OK", "[]", "stt.compatibility_mismatch", Some(false)),
        ("429 Too Many Requests", "", "stt.unclassified", None),
        ("413 Payload Too Large", "", "stt.unclassified", None),
    ] {
        let mut talk = Talk::open(&service, Channel::Own);
        talk.begin(1);
        talk.sound(1);
        talk.end(1);
        server.reply_to_all(status, answer).await;
        let (received, result_told) = received_and_result(&mut talk).await;
        assert_eq!(received.len(), usize::from(status == "200 OK"), "{status}");
        let Outcome::Failed(failure) = result_told.unwrap() else {
            panic!("{status}");
        };
        assert_eq!(&*failure.code, code, "{status}");
        assert!(!format!("{failure:?}").contains("MODEL"));
        if let Some(again) = again {
            assert_eq!(result(&mut talk).await.unwrap_err().again, again);
            assert_eq!(talk.news().await, News::Released);
        } else {
            talk.begin(2);
            talk.end(2);
            server.reply_to_all("200 OK", r#"{"text": "next"}"#).await;
            assert!(matches!(result(&mut talk).await, Ok(Outcome::Final(_))));
        }
    }
}

#[tokio::test]
async fn an_answer_that_never_comes_is_given_up() {
    let server = StandIn::new().await;
    let service = service(&server, SttProvider::CustomOffline);
    let mut offline = service
        .offline(&SourceLanguage::Fixed("en".into()))
        .unwrap();
    assert_eq!(offline.within, Duration::from_secs(50));
    offline.within = Duration::from_millis(200);
    let mut session = Session::start(|orders, news| offline.run(orders, news, Clock::default()));
    for event in [samples::begin(1), samples::end(1, Boundary::Silence, 1_000)] {
        let Event::Order(order) = event else {
            unreachable!()
        };
        session.orders.send(order).unwrap();
    }
    let mut news = Vec::new();
    while let Some(told) = session.news.recv().await {
        news.push(told);
    }
    let [
        News::Ready(_),
        News::Closed { outcome, .. },
        News::Lost(refusal),
        News::Released,
    ] = &news[..]
    else {
        panic!("{news:?}");
    };
    assert!(matches!(outcome, Outcome::Failed(_)));
    assert_eq!(&*refusal.failure.code, "stt.offline_total_timeout");
    assert!(refusal.again);
}

#[test]
fn a_live_answer_that_never_comes_is_given_up() {
    let mut machine = Realtime::new(false, String::new());
    machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
    machine.on_event(Time::ZERO, samples::begin(1));
    machine.on_event(Time(100), samples::end(1, Boundary::Silence, 1_000));
    machine.on_event(
        Time(200),
        samples::heard(&json!({"type": "input_audio_buffer.committed", "item_id": "one"})),
    );
    assert_eq!(machine.wake(), Some(Time(20_100)));
    let effects = machine.on_event(Time(20_100), Event::Tick);
    let told = samples::told(effects.clone());
    assert!(told.lost.is_none(), "{effects:?}");
    let Some(Outcome::Failed(failure)) = told.closed else {
        panic!("{effects:?}");
    };
    assert_eq!(&*failure.code, "stt.final_timeout");
    assert!(effects.contains(&Effect::Hang(1000)));
    let late = machine.on_event(Time(20_200), Event::Order(Order::Finish));
    assert!(late.is_empty());
}

#[tokio::test]
async fn a_server_that_never_answers_holds_nobody_up() {
    for provider in [SttProvider::CustomOffline, SttProvider::CustomRealtime] {
        let server = StandIn::new().await;
        let service = service(&server, provider.clone());
        let mut talk = Talk::open(&service, Channel::Own);
        let live = provider == SttProvider::CustomRealtime;
        let mut caller = None;
        if live {
            let mut answered = server.answer().await;
            assert_eq!(answered.read().await["type"], "session.update");
            answered.tell(json!({"type": "session.updated"})).await;
            caller = Some(answered);
        }
        let News::Ready(manners) = talk.news().await else {
            panic!("{provider:?} is not ready");
        };
        assert!(manners.final_within > Duration::from_secs(if live { 20 } else { 50 }));
        talk.begin(1);
        talk.sound(1);
        talk.end(1);
        let mut silent = None;
        if let Some(caller) = &mut caller {
            assert_eq!(caller.read().await["type"], "input_audio_buffer.append");
            assert_eq!(caller.read().await["type"], "input_audio_buffer.commit");
        } else {
            silent = Some(server.called().await);
        }
        talk.order(Order::Close);
        tokio::time::pause();
        let since = Instant::now();
        while talk.news().await != News::Released {}
        assert!(since.elapsed() < Duration::from_secs(2), "{provider:?}");
        tokio::time::resume();
        drop((caller, silent));
    }
}

#[tokio::test]
async fn a_server_without_a_secure_line_is_not_called_again() {
    let server = StandIn::new().await;
    let service = Custom::new(
        SttProvider::CustomRealtime,
        CustomStt {
            endpoint: format!("https://127.0.0.1:{}", server.port),
            model: "whisper-1".into(),
            ..CustomStt::default()
        },
        Secret::new("test-key"),
        HttpClients::new(),
    );
    let mut talk = Talk::open(&service, Channel::Own);
    let mut called = server.called().await;
    called.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await.unwrap();
    let refusal = result(&mut talk).await.unwrap_err();
    assert!(!refusal.again);
    assert_eq!(refusal.failure.category, FailureCategory::Connectivity);
    assert_eq!(refusal.failure.fields["transport_error"], "tls");
}

#[tokio::test]
async fn a_live_line_says_whether_to_come_again() {
    let server = StandIn::new().await;
    let service = service(&server, SttProvider::CustomRealtime);
    let mut talk = Talk::open(&service, Channel::Own);
    server.reply("401 Unauthorized", "").await;
    let refusal = result(&mut talk).await.unwrap_err();
    assert_eq!(refusal.failure.category, FailureCategory::Authentication);
    assert!(!refusal.again);
    for (code, again) in [
        (None, true),
        (Some(1000), true),
        (Some(1008), false),
        (Some(1011), true),
    ] {
        let mut talk = Talk::open(&service, Channel::Own);
        let mut caller = server.answer().await;
        assert_eq!(caller.read().await["type"], "session.update");
        talk.is_ready().await;
        talk.begin(1);
        talk.sound(1);
        assert_eq!(caller.read().await["type"], "input_audio_buffer.append");
        match code {
            Some(code) => caller.hang_up(code).await,
            None => caller.cut(),
        }
        let refusal = result(&mut talk).await.unwrap_err();
        assert_eq!(refusal.again, again, "{code:?}");
    }
}

#[tokio::test]
async fn a_live_line_does_not_ping_as_in_python() {
    let server = StandIn::new().await;
    let source = SourceLanguage::Fixed("en".into());
    let profile = RealtimeProfile::Official;
    let service = service(&server, SttProvider::CustomRealtime);
    let (_, line, _) = service.realtime(profile, &source).unwrap();
    assert_eq!(notices_silence(&line).await, None);
}
