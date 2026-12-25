mod far;
mod orders;
mod replay;
mod wired;

use puripuly_base::speech::{Boundary, Outcome};
use puripuly_base::{Channel, FailureCategory, Time};
use puripuly_network::{Closed, Frame, HttpClients, Secret, SocketError, TransportError};
use serde_json::{Value, json};

use super::assembly::Hearing;
use super::*;
use crate::samples::{self, begin, end, expected_runs, heard, runs, sound, told, told_at, values};
use crate::session::{Effect, Event, Machine};
use crate::wire::WireEvent;

fn unopened(channel: Channel, hearing: Hearing) -> machine::Soniox {
    made(channel, false, hearing)
}

fn made(channel: Channel, command: bool, hearing: Hearing) -> machine::Soniox {
    machine::Soniox::new(Setup {
        channel,
        command,
        scope: "scope".into(),
        hearing,
        endpoint: Url::parse("wss://example.test").unwrap(),
        greeting: "greeting".into(),
        ping_ms: 1_000,
        manners: Manners::default(),
    })
}

fn opened(channel: Channel, hearing: Hearing) -> machine::Soniox {
    let mut machine = unopened(channel, hearing);
    open(&mut machine);
    machine
}

fn open(machine: &mut machine::Soniox) {
    machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
    machine.on_event(Time::ZERO, Event::Wire(WireEvent::Said));
}

#[test]
fn requests_are_those_of_python() {
    for case in values("soniox/requests.json") {
        let words = samples::vocabulary(&case);
        let service = Soniox::new(
            serde_json::from_value(case["settings"].clone()).unwrap(),
            words.clone(),
            Secret::new("test-key"),
            HttpClients::new(),
        );
        let sent = &case["sent"];
        let source = samples::source(&case);
        let command = (case["command"] == true).then_some(&words[..]);
        let greeting = service.greeting(samples::channel(&case), command, &source);
        assert_eq!(greeting, sent["first"], "{case}");
        assert_eq!(service.endpoint(), sent["url"]);
        let headers = headers(&service.key).unwrap();
        assert_eq!(headers.len(), sent["headers"].as_object().unwrap().len());
        assert_eq!(
            headers["authorization"],
            *sent["headers"]["authorization"].as_str().unwrap()
        );
    }
}

#[test]
fn answers_become_the_text_python_makes_of_them() {
    for case in values("soniox/text.json") {
        let hearing = Hearing {
            languages: case["languages"] == true,
            speakers: case["speakers"] == true,
        };
        let mut machine = opened(samples::channel(&case), hearing);
        let mut last = String::new();
        let mut shown = String::new();
        told_at(&mut machine, &case, |place, expected, told| {
            let place = format!("case {} {} step {place}", case["case"], case["channel"]);
            if let Some((transcript, settled)) = &told.guess {
                last = transcript.text[..*settled].to_owned();
            }
            let failed = matches!(
                expected["closed"]["outcome"].as_str(),
                Some("failed" | "degraded")
            );
            if !expected["closed"].is_null() {
                shown.clear();
            }
            if let Some(ended) = expected["ended"].as_object() {
                let lost = told.lost.as_ref().expect(&place);
                assert_eq!(lost.again, ended["again"], "{place}");
                let code = format!("stt.{}", ended["cause"].as_str().unwrap());
                assert_eq!(lost.failure.code, code, "{place}");
                assert_eq!(
                    told.closed.is_some(),
                    !failed && !expected["closed"].is_null()
                );
                if failed {
                    assert_eq!(last, expected["closed"]["text"], "{place}");
                }
                return;
            }
            assert!(told.lost.is_none(), "{place}");
            match &told.closed {
                Some(Outcome::Final(transcript)) => {
                    assert_eq!(expected["closed"]["outcome"], "final", "{place}");
                    let whole = runs(transcript, transcript.text.len());
                    assert_eq!(whole, expected_runs(&expected["closed"]), "{place}");
                }
                Some(outcome) => {
                    assert_eq!(outcome, &Outcome::Empty, "{place}");
                    assert_eq!(expected["closed"]["outcome"], "empty", "{place}");
                }
                None => {
                    assert!(expected["closed"].is_null(), "{place}");
                    if let Some(now) = expected["guess"]["shown"].as_str() {
                        assert!(told.guess.is_some() || shown == now, "{place}");
                        now.clone_into(&mut shown);
                    }
                    if let Some((transcript, settled)) = &told.guess {
                        let expected = &expected["guess"];
                        assert_eq!(*transcript.text, *expected["shown"].as_str().unwrap());
                        let apart = |mut runs: Value| {
                            for run in runs["speakers"].as_array_mut().unwrap() {
                                run.as_array_mut().unwrap().truncate(2);
                            }
                            runs
                        };
                        let settled = apart(runs(transcript, *settled));
                        let expected = apart(expected_runs(&expected["settled"]));
                        assert_eq!(settled, expected, "{place}");
                    }
                }
            }
        });
    }
}

#[test]
fn silence_is_added_only_where_python_adds_it() {
    for case in values("soniox/silence.json") {
        let speakers = Hearing {
            languages: false,
            speakers: false,
        };
        let command = case["boundary"] == "command_release";
        let mut machine = made(samples::channel(&case), command, speakers);
        open(&mut machine);
        machine.on_event(Time::ZERO, begin(1));
        let boundary = match case["boundary"].as_str().unwrap() {
            "silence" => Boundary::Silence,
            "delivery_pause" => Boundary::Pause,
            "delivery_deadline" => Boundary::Deadline,
            _ => Boundary::SourceEnded,
        };
        let length_ms = case["length_ms"].as_u64().unwrap();
        let said: Vec<Frame> = machine
            .on_event(Time::ZERO, end(1, boundary, length_ms))
            .into_iter()
            .filter_map(|effect| match effect {
                Effect::Say(frame) => Some(frame),
                _ => None,
            })
            .collect();
        let silence: usize = said
            .iter()
            .map(|frame| match frame {
                Frame::Binary(bytes) if bytes.iter().all(|byte| *byte == 0) => bytes.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(silence as u64, case["silence_bytes"], "{case}");
        let Some(Frame::Text(last)) = said.last() else {
            panic!("the segment was not ended");
        };
        assert_eq!(
            serde_json::from_str::<Value>(last).unwrap()["type"],
            "finalize"
        );
    }
}

#[test]
fn an_outage_behind_a_proxy_is_passing() {
    let hearing = Hearing {
        languages: false,
        speakers: false,
    };
    let refused = || {
        let error = SocketError::Transport(TransportError::Proxy);
        Event::Wire(WireEvent::Refused(error))
    };
    let told = samples::told(unopened(Channel::Own, hearing).on_event(Time::ZERO, refused()));
    assert!(told.lost.unwrap().again);

    let mut machine = opened(Channel::Own, hearing);
    let offer = serde_json::json!({
        "type": "reconnect",
        "reconnect_token": "one",
        "reconnect_url": "wss://example.test/again",
    });
    machine.on_event(Time::ZERO, samples::heard(&offer));
    let gone = || Event::Wire(WireEvent::Gone);
    let mut effects = machine.on_event(
        Time::ZERO,
        Event::Wire(WireEvent::Lost {
            writing: false,
            error: SocketError::Transport(TransportError::Network),
        }),
    );
    for _ in 0..2 {
        effects.extend(machine.on_event(Time::ZERO, gone()));
        effects.extend(machine.on_event(Time::ZERO, refused()));
    }
    effects.extend(machine.on_event(Time::ZERO, gone()));
    let opens = |effect: &&Effect| matches!(effect, Effect::Open(_));
    assert_eq!(effects.iter().filter(opens).count(), 2);
    assert!(samples::told(effects).lost.unwrap().again);
}

#[test]
fn a_line_is_resumed_only_while_the_service_remembers_it() {
    let hearing = Hearing {
        languages: false,
        speakers: false,
    };
    let offer = serde_json::json!({
        "type": "reconnect",
        "reconnect_token": "one",
        "reconnect_url": "wss://example.test/again",
    });
    for (silent_ms, resumed) in [(19_000, true), (20_000, false)] {
        let mut machine = opened(Channel::Own, hearing);
        machine.on_event(Time(1_000), samples::heard(&offer));
        let lost = WireEvent::Lost {
            writing: false,
            error: SocketError::Transport(TransportError::Network),
        };
        let now = Time(1_000 + silent_ms);
        let mut effects = machine.on_event(now, Event::Wire(lost));
        effects.extend(machine.on_event(now, Event::Wire(WireEvent::Gone)));
        let opens = |effect: &Effect| matches!(effect, Effect::Open(_));
        assert_eq!(effects.iter().any(opens), resumed, "{effects:?}");
        assert_eq!(samples::told(effects).lost.is_none(), resumed);
    }
}

const PLAIN: Hearing = Hearing {
    languages: false,
    speakers: false,
};

#[test]
fn a_server_that_numbers_nothing_hears_a_sentence_of_any_length() {
    let mut machine = opened(Channel::Own, PLAIN);
    machine.on_event(Time(1), begin(1));
    for number in 0..520 {
        let effects = machine.on_event(Time(1), sound(1, number * 512, &[0.1; 512]));
        let said = |effect: &Effect| matches!(effect, Effect::Say(Frame::Binary(_)));
        assert!(effects.iter().any(said), "message {number}");
        machine.on_event(Time(1), Event::Wire(WireEvent::Said));
        let answer = json!({"tokens": [{"text": "a", "is_final": false}]});
        assert!(
            told(machine.on_event(Time(1), heard(&answer)))
                .lost
                .is_none()
        );
    }
}

#[test]
fn a_refused_key_ends_a_session_that_is_being_resumed() {
    for (status, category) in [
        (401, FailureCategory::Authentication),
        (403, FailureCategory::Authorization),
    ] {
        let mut machine = opened(Channel::Own, PLAIN);
        let offer = json!({
            "type": "reconnect",
            "reconnect_token": "one",
            "reconnect_url": "wss://example.test/again",
        });
        machine.on_event(Time(1), heard(&offer));
        machine.on_event(Time(1), begin(1));
        machine.on_event(Time(1), sound(1, 0, &[0.1; 512]));
        let error = SocketError::Closed(Closed {
            code: Some(1012),
            reason: String::new(),
        });
        let mut effects = Vec::new();
        for event in [
            WireEvent::Lost {
                writing: false,
                error,
            },
            WireEvent::Gone,
        ] {
            effects.extend(machine.on_event(Time(1), Event::Wire(event)));
        }
        assert!(
            effects
                .iter()
                .any(|effect| matches!(effect, Effect::Open(_)))
        );
        let refused = WireEvent::Refused(SocketError::Refused {
            status,
            body: String::new(),
        });
        let effects = machine.on_event(Time(1), Event::Wire(refused));
        let refusal = told(effects).lost.expect("the session is lost");
        assert_eq!(&*refusal.failure.code, "stt.soniox_reconnect_refused");
        assert_eq!((refusal.failure.category, refusal.again), (category, false));
    }
}
