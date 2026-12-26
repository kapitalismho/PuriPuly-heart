use std::path::Path;
use std::sync::Arc;

use puripuly_base::speech::{
    Block, Boundary, Outcome, Position, SegmentId, SourceLanguage, Transcript,
};
use puripuly_base::{Channel, Time};
use puripuly_network::Frame;
use puripuly_recognition::{News, Order, Refusal};
use puripuly_settings::Stt;
use serde_json::{Value, json};

use crate::session::{Effect, Event, Machine};
use crate::wire::WireEvent;

pub(crate) fn values(name: &str) -> Vec<Value> {
    match value(name) {
        Value::Array(values) => values,
        value => vec![value],
    }
}

pub(crate) fn value(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

pub(crate) fn channel(case: &Value) -> Channel {
    match case["channel"].as_str() {
        Some("peer") => Channel::Peer,
        _ => Channel::Own,
    }
}

pub(crate) fn source(case: &Value) -> SourceLanguage {
    match case["source"]["fixed"].as_str() {
        Some(language) => SourceLanguage::Fixed(language.into()),
        None => SourceLanguage::Detected {
            expected: case["source"]["expected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|language| Arc::from(language.as_str().unwrap()))
                .collect(),
        },
    }
}

pub(crate) fn vocabulary(case: &Value) -> Vec<String> {
    if case["channel"] == "peer" {
        return Vec::new();
    }
    let settings: Stt = serde_json::from_value(case["vocabulary"].clone()).unwrap();
    crate::vocabulary(&settings, &source(case))
}

pub(crate) fn spoken(case: &Value) -> SourceLanguage {
    let language = |code: &Value| Arc::from(code.as_str().unwrap());
    match case["expected"].as_array() {
        Some(expected) => SourceLanguage::Detected {
            expected: expected.iter().map(language).collect(),
        },
        None if case["source"].is_null() => SourceLanguage::Fixed("en".into()),
        None => SourceLanguage::Fixed(language(&case["source"])),
    }
}

pub(crate) fn terms(case: &Value) -> Vec<String> {
    let Some(terms) = case["vocabulary"].as_array() else {
        return Vec::new();
    };
    let language = case["source"].as_str().unwrap();
    let settings = Stt {
        custom_vocabulary_enabled: true,
        custom_terms: serde_json::from_value(json!({ language: terms })).unwrap(),
        ..Stt::default()
    };
    crate::vocabulary(&settings, &spoken(case))
}

pub(crate) fn segment(number: u64) -> SegmentId {
    SegmentId {
        channel: Channel::Peer,
        number,
    }
}

pub(crate) fn begin(number: u64) -> Event {
    Event::Order(Order::Begin {
        segment: segment(number),
        from: Position(0),
        ends_after_ms: 400,
    })
}

pub(crate) fn sound(number: u64, at: u64, samples: &[f32]) -> Event {
    Event::Order(Order::Sound {
        segment: Some(segment(number)),
        block: Block {
            at: Position(at),
            heard: Time::ZERO,
            samples: samples.into(),
            likeness: 1.0,
            voiced: true,
        },
    })
}

pub(crate) fn end(number: u64, boundary: Boundary, length_ms: u64) -> Event {
    Event::Order(Order::End {
        segment: segment(number),
        boundary,
        silence_ms: 0,
        length_ms,
        expires: Time(u64::MAX),
    })
}

pub(crate) fn heard(message: &Value) -> Event {
    let text = match message {
        Value::String(text) => text.clone(),
        message => message.to_string(),
    };
    Event::Wire(WireEvent::Heard(Frame::Text(text)))
}

#[derive(Default)]
pub(crate) struct Told {
    pub guess: Option<(Transcript, usize)>,
    pub closed: Option<Outcome>,
    pub lost: Option<Refusal>,
    pub leaving: bool,
}

pub(crate) fn told(effects: Vec<Effect>) -> Told {
    let mut told = Told::default();
    for effect in effects {
        match effect {
            Effect::News(News::Guess {
                transcript,
                settled,
                ..
            }) => told.guess = Some((transcript, settled)),
            Effect::News(News::Closed { outcome, .. }) => {
                assert!(told.closed.replace(outcome).is_none());
            }
            Effect::News(News::Lost(refusal)) => assert!(told.lost.replace(refusal).is_none()),
            Effect::Hang(_) | Effect::End => told.leaving = true,
            _ => {}
        }
    }
    told
}

pub(crate) fn told_at(
    machine: &mut impl Machine,
    case: &Value,
    mut compare: impl FnMut(usize, &Value, &Told),
) {
    let mut expected = case["told"].as_array().unwrap().iter();
    let mut number = 0;
    for (place, step) in case["steps"].as_array().unwrap().iter().enumerate() {
        let event = match step.as_str() {
            Some("begin") => {
                number += 1;
                begin(number)
            }
            Some("end") => end(number, Boundary::Silence, 1_000),
            _ => heard(step),
        };
        let speaks = matches!(event, Event::Wire(_));
        let told = told(machine.on_event(Time(1), event));
        let failure = match &told.closed {
            Some(Outcome::Failed(failure)) => Some(failure),
            _ => told.lost.as_ref().map(|lost| &lost.failure),
        };
        assert!(!format!("{failure:?}").contains("private"), "{failure:?}");
        if speaks {
            compare(place, expected.next().unwrap(), &told);
        }
    }
}

pub(crate) fn runs(transcript: &Transcript, end: usize) -> Value {
    let text = |run: &std::ops::Range<usize>| transcript.text[run.clone()].to_owned();
    assert!(transcript.speakers.iter().all(|run| run.text.end <= end));
    json!({
        "text": &transcript.text[..end],
        "languages": transcript
            .languages
            .iter()
            .map(|run| json!([text(&run.text), &*run.language]))
            .collect::<Vec<_>>(),
        "speakers": transcript
            .speakers
            .iter()
            .map(|run| {
                let spoken = run.spoken_ms.as_ref();
                json!([
                    text(&run.text),
                    run.speaker.as_ref().map(|speaker| &*speaker.label),
                    spoken.map(|spoken| spoken.start),
                    spoken.map(|spoken| spoken.end),
                    run.overlaps,
                ])
            })
            .collect::<Vec<_>>(),
    })
}

pub(crate) fn expected_runs(expected: &Value) -> Value {
    let list = |name: &str| expected[name].as_array().unwrap().clone();
    json!({
        "text": expected["text"],
        "languages": list("languages")
            .into_iter()
            .filter(|run| run[1] != "")
            .collect::<Vec<_>>(),
        "speakers": list("speakers")
            .into_iter()
            .map(|run| {
                let timed = !run[2].is_null() && !run[3].is_null();
                let time = |at: usize| if timed { run[at].clone() } else { Value::Null };
                json!([run[0], run[1], time(2), time(3), run[4]])
            })
            .collect::<Vec<_>>(),
    })
}
