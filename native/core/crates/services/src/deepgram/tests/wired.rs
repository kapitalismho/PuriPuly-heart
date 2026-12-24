use std::cell::Cell;

use puripuly_base::speech::{Boundary, Outcome, SourceLanguage};
use puripuly_base::{Channel, FailureCategory, Time};
use puripuly_network::{Closed, Frame, HttpClients, Secret, SocketError, TransportError};
use puripuly_recognition::{News, Order, Refusal};
use puripuly_settings::DeepgramStt;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use url::Url;

use crate::deepgram::{Deepgram, check, machine};
use crate::samples;
use crate::session::{Effect, Event, Machine};
use crate::stand_in::{StandIn, Talk, notices_silence};
use crate::wire::WireEvent;

fn service(server: &StandIn) -> Deepgram {
    let mut service = Deepgram::new(
        DeepgramStt::default(),
        Vec::new(),
        Secret::new("test-key"),
        HttpClients::new(),
    );
    service.endpoint = Url::parse(&format!("ws://127.0.0.1:{}", server.port)).unwrap();
    service
}

fn result(text: &str, settled: bool, finished: bool) -> Value {
    json!({
        "type": "Results",
        "channel": {"alternatives": [{"transcript": text}]},
        "is_final": settled,
        "from_finalize": finished,
    })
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
async fn a_segment_is_ended_by_the_answer_to_finalize() {
    let server = StandIn::new().await;
    let service = service(&server);
    let mut talk = Talk::open(&service, Channel::Own);
    let mut caller = server.answer().await;
    talk.is_ready().await;
    talk.begin(1);
    talk.sound(1);
    assert_eq!(caller.heard().await.into_data().len(), 1_024);
    caller.tell(result("hello", true, false)).await;
    talk.end(1);
    assert_eq!(caller.read().await, json!({"type": "Finalize"}));
    caller.tell(result("", true, true)).await;
    let outcome = loop {
        if let News::Closed { outcome, .. } = talk.news().await {
            break outcome;
        }
    };
    assert!(matches!(outcome, Outcome::Final(text) if &*text.text == "hello"));
    talk.order(Order::Finish);
    caller.is_left().await;
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_refusal_says_whether_to_come_again() {
    let server = StandIn::new().await;
    let service = service(&server);
    for (status, body, category, again) in [
        (
            "401 Unauthorized",
            r#"{"err_code":"INVALID_AUTH","err_msg":"private"}"#,
            FailureCategory::Authentication,
            false,
        ),
        (
            "402 Payment Required",
            r#"{"err_code":"ASR_PAYMENT_REQUIRED"}"#,
            FailureCategory::Quota,
            false,
        ),
        ("402 Payment Required", "", FailureCategory::Unknown, false),
        (
            "503 Service Unavailable",
            "",
            FailureCategory::Unavailable,
            true,
        ),
    ] {
        let mut talk = Talk::open(&service, Channel::Own);
        server.reply(status, body).await;
        let refusal = lost(&mut talk).await;
        assert_eq!((refusal.failure.category, refusal.again), (category, again));
        assert_eq!(refusal.failure.status, status[..3].parse().ok());
        assert!(!format!("{refusal:?}").contains("private"));
        assert_eq!(talk.news().await, News::Released);
    }
}

#[tokio::test]
async fn a_dropped_line_says_whether_to_come_again() {
    let server = StandIn::new().await;
    let service = service(&server);
    for (code, again) in [
        (None, true),
        (Some(1000), true),
        (Some(1001), true),
        (Some(1008), false),
        (Some(1011), true),
    ] {
        let mut talk = Talk::open(&service, Channel::Peer);
        talk.begin(1);
        talk.sound(1);
        let mut caller = server.answer().await;
        assert!(matches!(caller.heard().await, Message::Binary(_)));
        caller.tell(result("half", true, false)).await;
        while !matches!(talk.news().await, News::Guess { .. }) {}
        match code {
            Some(code) => caller.hang_up(code).await,
            None => caller.cut(),
        }
        assert_eq!(lost(&mut talk).await.again, again, "{code:?}");
    }
}

#[tokio::test]
async fn a_key_is_checked_by_asking_for_its_projects() {
    let server = StandIn::new().await;
    let address = format!("http://127.0.0.1:{}/v1/projects", server.port);
    let http = HttpClients::new();
    let key = Secret::new("test-key");
    for (status, body, category) in [
        ("200 OK", "{}", None),
        (
            "401 Unauthorized",
            "{}",
            Some(FailureCategory::Authentication),
        ),
        (
            "402 Payment Required",
            r#"{"err_code":"ASR_PAYMENT_REQUIRED"}"#,
            Some(FailureCategory::Quota),
        ),
        ("402 Payment Required", "{}", Some(FailureCategory::Unknown)),
        (
            "503 Service Unavailable",
            "{}",
            Some(FailureCategory::Unavailable),
        ),
    ] {
        let (checked, asked) =
            tokio::join!(check(&http, &key, &address), server.reply(status, body));
        assert_eq!(checked.err().map(|failure| failure.category), category);
        assert!(
            asked
                .to_lowercase()
                .contains("authorization: token test-key")
        );
    }
}

fn closed(code: Option<u16>) -> Event {
    Event::Wire(WireEvent::Lost {
        writing: false,
        error: SocketError::Closed(Closed {
            code,
            reason: String::new(),
        }),
    })
}

#[test]
fn a_missing_answer_is_asked_for_once_more() {
    let closing = |told: samples::Told| match (told.closed, told.lost) {
        (Some(Outcome::Final(text)), None) => (true, text.text.to_string()),
        (Some(Outcome::Partial(text, _)), None) => (false, text.text.to_string()),
        (None, Some(_)) => (false, "half".to_owned()),
        outcome => panic!("{outcome:?}"),
    };
    let summary = json!({"type": "Metadata", "duration": 1.0});
    for (command, summed_up, polite) in [
        (false, false, true),
        (false, false, false),
        (true, true, true),
        (true, false, true),
        (true, true, false),
    ] {
        let mut machine = machine::Deepgram::new(Channel::Own, command);
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        machine.on_event(Time::ZERO, samples::begin(1));
        machine.on_event(Time(100), samples::heard(&result("half", true, false)));
        machine.on_event(Time(200), samples::end(1, Boundary::Silence, 1_000));
        machine.on_event(Time(300), samples::heard(&summary));
        assert_eq!(machine.wake(), Some(Time(1_700)));
        let asked = machine.on_event(Time(1_700), Event::Tick);
        let ending = Frame::Text(json!({"type": "CloseStream"}).to_string());
        assert_eq!(asked, [Effect::Say(ending)]);
        assert_eq!(machine.wake(), Some(Time(3_200)));
        if summed_up {
            assert_eq!(machine.on_event(Time(1_900), samples::heard(&summary)), []);
        }
        let told = samples::told(if polite {
            machine.on_event(Time(2_000), closed(Some(1000)))
        } else {
            machine.on_event(Time(3_200), Event::Tick)
        });
        assert!(told.leaving);
        assert_eq!(told.lost.is_some(), command && polite && !summed_up);
        let whole = polite && (!command || summed_up);
        assert_eq!(closing(told), (whole, "half".to_owned()));
    }
}

#[test]
fn an_outage_behind_a_proxy_is_passing() {
    let error = SocketError::Transport(TransportError::Proxy);
    let refused = Event::Wire(WireEvent::Refused(error));
    let mut machine = machine::Deepgram::new(Channel::Own, false);
    let told = samples::told(machine.on_event(Time::ZERO, refused));
    assert!(told.lost.unwrap().again);
}

#[test]
fn a_late_result_never_ends_the_channel_for_good() {
    for (late, open, lost) in [
        (result("", true, false), false, false),
        (result("", true, true), false, false),
        (result(" ", true, true), true, false),
        (result("late", true, false), false, true),
        (result("late", true, true), true, true),
    ] {
        let mut machine = machine::Deepgram::new(Channel::Own, false);
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        machine.on_event(Time::ZERO, samples::begin(1));
        machine.on_event(Time::ZERO, samples::sound(1, 0, &[0.0; 8_000]));
        machine.on_event(Time::ZERO, samples::end(1, Boundary::Silence, 1_000));
        machine.on_event(Time::ZERO, samples::heard(&result("one", true, true)));
        if open {
            machine.on_event(Time::ZERO, samples::begin(2));
        }
        let effects = machine.on_event(Time::ZERO, samples::heard(&late));
        let told = samples::told(effects);
        assert_eq!(
            told.lost.map(|lost| lost.again),
            lost.then_some(true),
            "{late}"
        );
        assert_eq!(told.leaving, lost, "{late}");
        if !lost {
            if !open {
                machine.on_event(Time::ZERO, samples::begin(2));
            }
            machine.on_event(Time::ZERO, samples::end(2, Boundary::Silence, 1_000));
            let next = machine.on_event(Time::ZERO, samples::heard(&result("two", true, true)));
            let Some(Outcome::Final(text)) = samples::told(next).closed else {
                panic!("{late}");
            };
            assert_eq!(&*text.text, "two");
        }
    }
}

#[tokio::test]
async fn a_dead_line_is_noticed_as_in_python() {
    let server = StandIn::new().await;
    let source = SourceLanguage::Fixed("en".into());
    let (_, line, _) = service(&server)
        .prepare(Channel::Own, false, &source)
        .unwrap();
    let noticed = notices_silence(&line).await.unwrap();
    assert_eq!(noticed.as_secs(), 40);
}

#[test]
fn a_silent_line_is_kept_alive_every_five_seconds() {
    let mut machine = machine::Deepgram::new(Channel::Own, false);
    machine.on_event(Time(100), Event::Wire(WireEvent::Opened));
    let alive = Effect::Say(Frame::Text(json!({"type": "KeepAlive"}).to_string()));
    for due in [5_100, 10_100, 15_100, 20_100] {
        assert_eq!(machine.wake(), Some(Time(due)));
        assert_eq!(
            machine.on_event(Time(due), Event::Tick),
            std::slice::from_ref(&alive)
        );
    }
}

#[test]
fn every_order_gives_one_result() {
    let end = samples::end(1, Boundary::Silence, 1_000);
    let happenings = [
        samples::heard(&result("a", true, false)),
        samples::heard(&result("b", false, false)),
        samples::heard(&result("c", true, true)),
        end,
        Event::Tick,
        closed(Some(1000)),
        closed(None),
        Event::Order(Order::Finish),
    ];
    let depth = 6;
    let mut endings = [0; 4];
    for path in 0..happenings.len().pow(depth) {
        let order = (0..depth).map(|place| path / happenings.len().pow(place) % happenings.len());
        let mut machine = machine::Deepgram::new(Channel::Peer, false);
        let mut now = Time::ZERO;
        let ended: Cell<Option<Time>> = Cell::new(None);
        let (mut done, mut lost, mut left) = (0, 0, 0);
        let mut settled = String::new();
        let alive = Cell::new(Time::ZERO);
        let mut watch = |now: Time, effects: Vec<Effect>| {
            for effect in effects {
                assert_eq!(left, 0, "{path}");
                if done == 0 && matches!(effect, Effect::News(News::Closed { .. } | News::Lost(_)))
                {
                    let late = ended.get().is_some_and(|ended| now > ended.after(3_000));
                    assert!(!late, "{path}: {now:?}");
                }
                match effect {
                    Effect::News(News::Closed { outcome, .. }) => {
                        done += 1;
                        let text = match outcome {
                            Outcome::Final(text) | Outcome::Partial(text, _) => text.text,
                            _ => "".into(),
                        };
                        let whole = format!("{settled} c");
                        assert!(*text == *settled || *text == *whole.trim_start(), "{path}");
                    }
                    Effect::News(News::Guess {
                        transcript,
                        settled: at,
                        ..
                    }) => transcript.text[..at].clone_into(&mut settled),
                    Effect::News(News::Lost(_)) => lost += 1,
                    Effect::Hang(_) => left += 1,
                    Effect::Say(Frame::Text(text)) if text.contains("KeepAlive") => alive.set(now),
                    _ => {}
                }
            }
        };
        watch(now, machine.on_event(now, Event::Wire(WireEvent::Opened)));
        watch(now, machine.on_event(now, samples::begin(1)));
        for happening in order {
            let event = happenings[happening].clone();
            if matches!(event, Event::Order(Order::End { .. })) {
                if ended.get().is_some() {
                    continue;
                }
                ended.set(Some(now));
            }
            if event == Event::Tick {
                now = machine.wake().unwrap_or(now);
                assert!(now <= alive.get().after(5_000), "{path}: a silent line");
            }
            watch(now, machine.on_event(now, event));
        }
        if ended.get().is_none() {
            ended.set(Some(now));
            watch(
                now,
                machine.on_event(now, samples::end(1, Boundary::Silence, 1_000)),
            );
        }
        watch(now, machine.on_event(now, Event::Order(Order::Finish)));
        while let Some(wake) = machine.wake() {
            now = wake;
            watch(now, machine.on_event(now, Event::Tick));
        }
        assert!(done <= 1 && lost <= 1 && done + lost >= 1, "{path}");
        assert_eq!(left, 1, "{path}");
        endings[done * 2 + lost] += 1;
    }
    assert!(endings[1] > 0 && endings[2] > 0, "{endings:?}");
}
