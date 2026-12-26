use puripuly_network::HttpClients;
use serde_json::json;

use super::*;
use crate::stand_in::{Caller, StandIn};

const FAREWELL: Duration = Duration::from_secs(1);

async fn opened(pings: Option<Duration>) -> (Wire, Caller) {
    let server = StandIn::new().await;
    let line = Line {
        client: HttpClients::new().sockets().unwrap().clone(),
        headers: HeaderMap::new(),
        within: Duration::from_secs(5),
        farewell: FAREWELL,
        pings,
    };
    let url = format!("ws://127.0.0.1:{}", server.port);
    let mut wire = Wire::open(&line, Url::parse(&url).unwrap());
    let caller = server.answer().await;
    assert_eq!(wire.next().await, WireEvent::Opened);
    (wire, caller)
}

#[tokio::test]
async fn a_line_that_answers_or_speaks_stays() {
    let pause = Duration::from_millis(300);
    let (mut answering, mut caller) = opened(Some(pause)).await;
    let reading = async { caller.heard().await };
    let quiet = timeout(pause * 5, answering.next());
    tokio::select! {
        quiet = quiet => assert!(quiet.is_err(), "{quiet:?}"),
        message = reading => panic!("{message:?}"),
    }
    let (mut speaking, mut caller) = opened(Some(pause)).await;
    for _ in 0..15 {
        caller.tell(json!("still here")).await;
        let heard = speaking.next().await;
        assert!(matches!(heard, WireEvent::Heard(_)), "{heard:?}");
        tokio::time::sleep(pause / 3).await;
    }
    let lost = timeout(pause * 5, speaking.next())
        .await
        .expect("the silence was not noticed");
    assert!(
        matches!(lost, WireEvent::Lost { writing: false, .. }),
        "{lost:?}"
    );
    assert_eq!(speaking.next().await, WireEvent::Gone);
}

async fn after_what_was_said(wire: &mut Wire) -> WireEvent {
    loop {
        let event = wire.next().await;
        if event != WireEvent::Said {
            return event;
        }
    }
}

#[tokio::test]
async fn a_blocked_write_is_given_up_and_the_last_words_are_heard() {
    for says_why in [false, true] {
        let (mut wire, mut caller) = opened(None).await;
        tokio::time::pause();
        let since = Instant::now();
        for _ in 0..4 {
            wire.say(Frame::Binary(vec![0; 16 << 20].into()));
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
        if says_why {
            caller.tell(json!("sorry")).await;
            caller.hang_up(1008).await;
            let heard = after_what_was_said(&mut wire).await;
            assert_eq!(heard, WireEvent::Heard(Frame::Text("\"sorry\"".into())));
        }
        let error = if says_why {
            SocketError::Closed(Closed {
                code: Some(1008),
                reason: String::new(),
            })
        } else {
            SocketError::Transport(TransportError::Timeout)
        };
        let writing = true;
        let lost = after_what_was_said(&mut wire).await;
        assert_eq!(lost, WireEvent::Lost { writing, error });
        assert!(since.elapsed() < Duration::from_secs(6));
        tokio::time::resume();
    }
}
