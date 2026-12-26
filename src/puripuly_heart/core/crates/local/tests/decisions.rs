use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Block, Boundary, Position, SegmentId, SourceLanguage};
use puripuly_base::{Channel, Time};
use puripuly_local::catalog::{hint, joins, readings};
use puripuly_local::desk::JobId;
use puripuly_local::gpu::{bound, cuda_target, supports_cuda};
use puripuly_local::seat::{Effect, Event, Seat, Task};
use puripuly_local::{Gpu, Model, Place};
use puripuly_recognition::Order;
use serde::Deserialize;

#[derive(Deserialize)]
struct Decisions {
    models: Vec<Choice>,
    readings: Vec<Reading>,
    invented: Vec<Invented>,
    cards: Vec<Card>,
    targets: Vec<Target>,
    pauses: Vec<Pauses>,
    joins: Vec<Joins>,
}

#[derive(Deserialize)]
struct Choice {
    provider: String,
    language: String,
    model: Option<String>,
    manual: Option<String>,
    auto: Option<String>,
    manual_joins: Option<[bool; 2]>,
    auto_joins: Option<[bool; 2]>,
}

#[derive(Deserialize)]
struct Reading {
    word: String,
    readings: Vec<String>,
}

#[derive(Deserialize)]
struct Invented {
    text: String,
    known: bool,
}

#[derive(Deserialize)]
struct Card {
    name: String,
    driver: Option<String>,
    runs: bool,
}

#[derive(Deserialize)]
struct Target {
    gpus: Vec<Listed>,
    device: String,
    target: Option<String>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct Listed {
    id: String,
    description: String,
    runs: bool,
}

#[derive(Deserialize)]
struct Pauses {
    hangover_ms: u64,
    runs: Vec<usize>,
    fired: Vec<(u64, u64)>,
}

#[derive(Deserialize)]
struct Joins {
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    seconds: usize,
    earlier: Vec<u64>,
    joined: Vec<u64>,
    decoded_seconds: usize,
}

fn decisions() -> Decisions {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/local/decisions.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn own(number: u64) -> SegmentId {
    SegmentId {
        channel: Channel::Own,
        number,
    }
}

fn fixed(language: &str) -> SourceLanguage {
    SourceLanguage::Fixed(language.into())
}

#[test]
fn the_same_models_and_languages_are_chosen() {
    for case in decisions().models {
        let name = format!("{} {:?}", case.provider, case.language);
        let model = Model::chosen(&case.provider, &case.language);
        assert_eq!(model.map(Model::id), case.model.as_deref(), "{name}");
        let Some(model) = model else {
            continue;
        };
        for (detects, expected, joined) in [
            (false, case.manual.clone(), case.manual_joins),
            (true, case.auto.clone(), case.auto_joins),
        ] {
            let hint = hint(model, &case.language, detects);
            assert_eq!(hint.as_deref(), expected.as_deref(), "{name} {detects}");
            let joins = [Channel::Own, Channel::Peer]
                .map(|channel| joins(model, channel, detects, hint.as_deref()));
            let expected = joined.unwrap_or([model == Model::Kanaria; 2]);
            assert_eq!(joins, expected, "{name} {detects}");
        }
    }
}

#[test]
fn hotwords_get_the_same_readings() {
    for case in decisions().readings {
        assert_eq!(readings(&case.word), case.readings, "{:?}", case.word);
    }
    for case in decisions().invented {
        assert_eq!(
            Model::QwenGpu.invented(case.text.trim()),
            case.known,
            "{:?}",
            case.text
        );
        assert!(!Model::CohereGpu.invented(case.text.trim()));
    }
}

#[test]
fn the_same_cards_run_cuda() {
    for case in decisions().cards {
        let runs = supports_cuda(&case.name, || case.driver.clone());
        assert_eq!(runs, case.runs, "{} {:?}", case.name, case.driver);
    }
    for case in decisions().targets {
        let gpus: Vec<_> = case
            .gpus
            .iter()
            .map(|gpu| Gpu {
                id: gpu.id.as_str().into(),
                name: "".into(),
                description: gpu.description.as_str().into(),
                runs_cuda: gpu.runs,
                ..Gpu::default()
            })
            .collect();
        let expected = case
            .target
            .as_deref()
            .map(Arc::from)
            .ok_or(case.reason.as_deref());
        assert_eq!(
            cuda_target(&gpus, &case.device),
            expected,
            "{}",
            case.device
        );
        let plain = case.device.trim_start_matches("vulkan:");
        assert_eq!(
            &*bound(&gpus, &case.device),
            case.target.as_deref().unwrap_or(plain)
        );
    }
}

#[test]
fn early_recognition_starts_at_the_same_blocks() {
    for case in decisions().pauses {
        let task = Task::new(Model::CohereGpu, Channel::Own, &fixed("en"));
        assert_eq!(task.model.place(), Place::Gpu);
        let mut seat = Seat::new(1, task);
        seat.on_event(Time(0), Event::Order(Order::Wanted { early: true }));
        seat.on_event(
            Time(0),
            Event::Order(Order::Begin {
                segment: own(1),
                from: Position(0),
                ends_after_ms: case.hangover_ms,
            }),
        );
        let mut fired = Vec::new();
        let mut number = 0;
        for (index, run) in case.runs.iter().enumerate() {
            for _ in 0..*run {
                let now = Time(number * 32);
                let effects = seat.on_event(
                    now,
                    Event::Order(Order::Sound {
                        segment: Some(own(1)),
                        block: Block {
                            at: Position(number * 512),
                            heard: now,
                            samples: [0.0; 512].into(),
                            likeness: 0.0,
                            voiced: index % 2 == 0,
                        },
                    }),
                );
                for effect in effects {
                    if let Effect::Submit {
                        expires,
                        preview: true,
                        ..
                    } = effect
                    {
                        fired.push((number, expires.since(now)));
                    }
                }
                number += 1;
            }
        }
        assert_eq!(fired, case.fired, "{} {:?}", case.hangover_ms, case.runs);
    }
}

#[test]
fn the_same_sentences_are_joined() {
    for case in decisions().joins {
        let task = Task::new(Model::Kanaria, Channel::Own, &fixed("ja"));
        let mut seat = Seat::new(1, task);
        for (step, number) in case.steps.iter().zip(1..) {
            let segment = own(number);
            let orders = [
                Order::Begin {
                    segment,
                    from: Position(0),
                    ends_after_ms: 400,
                },
                Order::Sound {
                    segment: Some(segment),
                    block: Block {
                        at: Position(0),
                        heard: Time(0),
                        samples: vec![0.0; step.seconds * 16_000].into(),
                        likeness: 1.0,
                        voiced: true,
                    },
                },
                Order::Join {
                    segment,
                    earlier: step.earlier.iter().copied().map(own).collect(),
                },
                Order::End {
                    segment,
                    boundary: Boundary::Silence,
                    silence_ms: 0,
                    length_ms: 0,
                    expires: Time(12_000),
                },
            ];
            let effects: Vec<_> = orders
                .into_iter()
                .flat_map(|order| seat.on_event(Time(0), Event::Order(order)))
                .collect();
            let [Effect::Submit { job, sound, .. }] = &effects[..] else {
                panic!("{effects:?}");
            };
            assert_eq!(sound.len(), step.decoded_seconds * 16_000);
            let closed = seat.on_event(Time(0), text(*job, "はい"));
            let joined: Vec<_> = step.joined.iter().copied().map(own).collect();
            assert!(
                matches!(
                    closed.last(),
                    Some(Effect::Closed { segment: closed, joined: known, .. })
                        if *closed == segment && *known == joined
                ),
                "{closed:?}"
            );
        }
    }
}

fn text(job: JobId, text: &str) -> Event {
    Event::Answer(
        job,
        puripuly_local::desk::Answer::Heard {
            heard: puripuly_local::desk::Heard {
                text: text.into(),
                language: None,
                took: Duration::ZERO,
            },
            decode_ms: 10,
            queue_ms: 0,
        },
    )
}
