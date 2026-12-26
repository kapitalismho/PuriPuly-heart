mod wired;

use puripuly_base::Time;
use puripuly_base::speech::Outcome;
use puripuly_network::{HttpClients, Secret};
use serde_json::{Value, json};

use super::sound::{Upsampling, wav};
use super::*;
use crate::language;
use crate::pcm::pcm16;
use crate::samples::{self, told_at, value, values};
use crate::session::{Event, Machine};
use crate::wire::WireEvent;

fn shown(headers: &HeaderMap) -> Value {
    headers
        .iter()
        .map(|(name, value)| (name.to_string(), json!(value.to_str().unwrap())))
        .collect::<Map<_, _>>()
        .into()
}

#[test]
fn requests_are_those_of_python() {
    for case in values("custom/requests.json") {
        let service = Custom::new(
            case["provider"].as_str().unwrap().into(),
            serde_json::from_value(case["settings"].clone()).unwrap(),
            Secret::new("test-key"),
            HttpClients::new(),
        );
        let sent = &case["sent"];
        let source = samples::source(&case);
        match service.dialect().unwrap() {
            Dialect::Offline => {
                let offline = service.offline(&source).unwrap();
                assert_eq!(offline.url.as_str(), sent["url"], "{case}");
                assert_eq!(shown(&offline.headers), sent["headers"]);
                let parts = sent["parts"].as_array().unwrap();
                let (file, fields) = parts.split_last().unwrap();
                assert_eq!(file["name"], "file");
                let mine: Vec<Value> = offline
                    .fields
                    .iter()
                    .map(|(name, value)| json!([name, value]))
                    .collect();
                let theirs: Vec<Value> = fields
                    .iter()
                    .map(|part| json!([part["name"], part["body"]]))
                    .collect();
                assert_eq!(mine, theirs, "{case}");
            }
            Dialect::Realtime(profile) => {
                let greeting = service.greeting(profile, &source).unwrap();
                assert_eq!(greeting.url.as_str(), sent["url"], "{case}");
                assert_eq!(shown(&greeting.headers), sent["headers"]);
                assert_eq!(greeting.update, sent["first"], "{case}");
            }
        }
    }
}

#[test]
fn answers_become_the_text_python_makes_of_them() {
    for case in values("custom/text.json") {
        let official = case["profile"] == "official";
        let mut machine = Realtime::new(official, String::new());
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        if official {
            machine.on_event(
                Time::ZERO,
                samples::heard(&json!({"type": "session.updated"})),
            );
        }
        told_at(&mut machine, &case, |place, expected, told| {
            let place = format!("case {} {} step {place}", case["case"], case["profile"]);
            assert_eq!(told.leaving, !expected["ended"].is_null(), "{place}");
            if let Some(lost) = &told.lost {
                assert_eq!(lost.again, expected["ended"]["again"], "{place}");
                assert!(told.closed.is_none(), "{place}");
                return;
            }
            let (outcome, text) = match &told.closed {
                Some(Outcome::Final(transcript)) => (json!("final"), json!(*transcript.text)),
                Some(Outcome::Empty) => (json!("empty"), json!("")),
                Some(Outcome::Failed(_)) => (json!("failed"), json!("")),
                Some(outcome) => panic!("{place}: {outcome:?}"),
                None => (Value::Null, Value::Null),
            };
            assert_eq!(outcome, expected["closed"]["outcome"], "{place}");
            assert_eq!(text, expected["closed"]["text"], "{place}");
            let guess = told.guess.as_ref().map(|(transcript, settled)| {
                assert_eq!(*settled, 0);
                json!(*transcript.text)
            });
            if told.closed.is_none() {
                assert_eq!(
                    guess.unwrap_or_default(),
                    expected["guess"]["shown"],
                    "{place}"
                );
            }
        });
    }
}

#[test]
fn sound_and_languages_are_those_of_python() {
    let hex = |bytes: &[u8]| {
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let bytes = |text: &Value| -> Vec<u8> {
        let text = text.as_str().unwrap();
        (0..text.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
            .collect()
    };
    let expected = value("custom/sound.json");
    let samples: Vec<f32> = serde_json::from_value(expected["samples"].clone()).unwrap();
    assert_eq!(hex(&pcm16(&samples)), expected["pcm16"]);
    assert_eq!(hex(&wav(&bytes(&expected["wav_sound"]))), expected["wav"]);
    let mut upsampling = Upsampling::default();
    for piece in expected["upsampled"].as_array().unwrap() {
        assert_eq!(hex(&upsampling.upsample(&bytes(&piece[0]))), piece[1]);
    }
    for case in values("custom/languages.json") {
        let code = case["code"].as_str().unwrap();
        assert_eq!(language::deepgram(code), case["deepgram"], "{code}");
        assert_eq!(json!(language::soniox(code)), case["soniox"], "{code}");
        assert_eq!(
            json!(language::qwen_audio(code)),
            case["qwen_audio"],
            "{code}"
        );
        assert_eq!(json!(language::gemini(code)), case["gemini"], "{code}");
        assert_eq!(json!(language::custom(code)), case["custom"], "{code}");
    }
}
