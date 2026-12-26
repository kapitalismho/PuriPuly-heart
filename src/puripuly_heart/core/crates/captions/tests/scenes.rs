use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use puripuly_base::speech::Speaker;
use puripuly_base::{
    Channel, Origin, Piece, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase, Voice,
};
use puripuly_captions::fragments::{fragments, reading_ms};
use puripuly_captions::stage::{Block, Stage, StageEffect, StageEvent, Words};
use puripuly_captions::{Content, Guide, ReadingSpan, TextScale};
use serde_json::{Value, json};

fn typed(phase: TurnPhase, targets: &[(&str, TargetState)]) -> Turn {
    Turn {
        id: TurnId(1),
        place: TurnId(1),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Arc::default(),
        source: Text {
            text: "안녕하세요, 오늘 뭐 해요?".into(),
            language: "ko".into(),
        },
        targets: targets
            .iter()
            .map(|(language, state)| Target {
                language: (*language).into(),
                state: state.clone(),
            })
            .collect(),
        phase,
        started: Time::ZERO,
    }
}

fn ready(text: &str) -> TargetState {
    TargetState::Ready(text.into())
}

fn values(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/captions")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn typed_lines_look_like_before_in_many_orders() {
    for (number, steps) in values("typed-lines.json").iter().enumerate() {
        let steps = steps.as_array().unwrap();
        let mut stage = Stage::new(Content::default(), TextScale(1.0));
        let mut now = Time::ZERO;
        for (index, step) in steps.iter().enumerate() {
            let line = |target, phase| {
                let id = step["line"].as_u64().unwrap();
                StageEvent::Turn(Arc::new(Turn {
                    id: TurnId(id),
                    source: Text {
                        text: format!(" line {id} ").into(),
                        language: "ko".into(),
                    },
                    ..typed(phase, &[("en", target)])
                }))
            };
            let events = match step["event"].as_str().unwrap() {
                "typed" => vec![line(TargetState::Pending, TurnPhase::Closed)],
                "translated" => {
                    let translation = ready(&format!("translation {}", step["line"]));
                    vec![line(translation, TurnPhase::Complete)]
                }
                "failed" => vec![line(TargetState::Failed, TurnPhase::Failed)],
                "view" => vec![StageEvent::Content(Content {
                    show_translation: step["show_translation"].as_bool().unwrap(),
                    ..Content::default()
                })],
                _ => {
                    now = now.after(step["ms"].as_u64().unwrap());
                    vec![StageEvent::Tick]
                }
            };
            for event in events {
                stage.on_event(now, event);
            }
            let picture = stage.picture();
            let blocks: Value = picture
                .blocks
                .iter()
                .map(|block| {
                    let secondary = (!block.secondary.text.is_empty())
                        .then(|| json!([block.secondary.text, block.secondary.language]));
                    json!({
                        "line": block.id.turn.0,
                        "appearance": block.appearance,
                        "variant": if block.live { "active_self" } else { "finalized" },
                        "primary": [block.primary.text, block.primary.language],
                        "secondary": secondary,
                        "secondary_enabled": block.secondary_enabled,
                        "expires_ms": block.expires.unwrap().0,
                    })
                })
                .collect();
            assert_eq!(
                blocks, step["blocks"],
                "sequence {number}, step {index}: {step}"
            );
            assert_eq!(
                picture.lower_slot, step["lower_slot"],
                "sequence {number}, step {index}: {step}"
            );
        }
    }
}

fn text(value: &Value) -> Arc<str> {
    value.as_str().unwrap_or_default().into()
}

fn id(value: &Value) -> TurnId {
    TurnId(value.as_u64().unwrap())
}

fn ids(value: &Value) -> Vec<TurnId> {
    value.as_array().unwrap().iter().map(id).collect()
}

fn told_turn(told: &Value) -> Turn {
    let direct = told["origin"] == "direct";
    let language = |name: &str, usual: &str| {
        let language = told[name].as_str().unwrap_or(usual);
        Arc::<str>::from(language)
    };
    Turn {
        id: id(&told["id"]),
        place: id(&told["place"]),
        after: None,
        channel: if told["channel"] == "own" {
            Channel::Own
        } else {
            Channel::Peer
        },
        origin: match told["origin"].as_str().unwrap() {
            "typed" => Origin::Typed,
            "spoken" => Origin::Spoken,
            _ => Origin::Direct,
        },
        heard: Arc::default(),
        source: Text {
            text: text(&told["source"]),
            language: language("source_language", if direct { "ja" } else { "ko" }),
        },
        targets: vec![Target {
            language: language("target_language", "en"),
            state: match told["state"].as_str().unwrap() {
                "pending" => TargetState::Pending,
                "ready" => TargetState::Ready(text(&told["translation"])),
                "failed" => TargetState::Failed,
                "cancelled" => TargetState::Cancelled,
                "expired" => TargetState::Expired,
                _ => TargetState::SourceOnly,
            },
        }],
        phase: match told["phase"].as_str().unwrap() {
            "open" => TurnPhase::Open,
            "closed" => TurnPhase::Closed,
            "complete" => TurnPhase::Complete,
            "failed" => TurnPhase::Failed,
            "cancelled" => TurnPhase::Cancelled,
            _ => TurnPhase::Expired,
        },
        started: Time::ZERO,
    }
}

fn told_piece(told: &Value) -> Piece {
    let voice = &told["voice"];
    Piece {
        id: id(&told["id"]),
        place: id(&told["place"]),
        source: Text {
            text: text(&told["source"]),
            language: "en".into(),
        },
        heard: Arc::default(),
        target: "ko".into(),
        translation: told["translation"].as_str().map(Arc::from),
        preview: told["preview"].as_bool().unwrap(),
        as_original: told["as_original"].as_bool().unwrap(),
        absorbs: ids(&told["absorbs"]),
        needs: ids(&told["needs"]),
        voice: match voice[0].as_str().unwrap() {
            "undivided" => Voice::Undivided,
            "unclear" => Voice::Unclear,
            _ => Voice::Known {
                speaker: Speaker {
                    service: text(&voice[1]),
                    scope: text(&voice[2]),
                    label: text(&voice[3]),
                },
                color: voice[4].as_u64().map(|color| color as u8),
            },
        },
    }
}

fn told_event(event: &Value) -> StageEvent {
    let (kind, told) = event.as_object().unwrap().iter().next().unwrap();
    match kind.as_str() {
        "turn" => StageEvent::Turn(Arc::new(told_turn(told))),
        "piece" => StageEvent::Piece(Arc::new(told_piece(told))),
        "frozen" => StageEvent::PieceFrozen {
            piece: id(&told[0]),
            may_return: told[1].as_bool().unwrap(),
        },
        "gone" => StageEvent::PieceGone(id(told)),
        "stopped" => StageEvent::PiecesStopped,
        "content" => StageEvent::Content(Content {
            show_translation: told["translation"].as_bool().unwrap(),
            show_peer_original: told["original"].as_bool().unwrap(),
            translating: told["translating"].as_bool().unwrap(),
        }),
        "scale" => StageEvent::TextScale(TextScale(told.as_f64().unwrap())),
        "wait" => StageEvent::Tick,
        other => panic!("{other}"),
    }
}

fn readable(character: char) -> bool {
    matches!(character, '가'..='힣' | '一'..='\u{9fff}' | '々')
}

fn guide(text: &str) -> Guide {
    let mut spans: Vec<ReadingSpan> = Vec::new();
    for (at, character) in text.chars().enumerate() {
        let reads = readable(character);
        if let Some(span) = spans
            .last_mut()
            .filter(|span| span.reading.is_some() == reads)
        {
            span.end = at + 1;
            span.text.push(character);
            continue;
        }
        spans.push(ReadingSpan {
            start: at,
            end: at + 1,
            text: character.into(),
            reading: reads.then(|| "a".into()),
            language: None,
            scheme: None,
        });
    }
    if spans.iter().any(|span| span.reading.is_some()) {
        Guide::Ready(spans.into())
    } else {
        Guide::None
    }
}

fn words(words: &Words, drawn: bool, stopped: bool) -> Value {
    if words.text.is_empty() || !drawn {
        return Value::Null;
    }
    let readings = match &words.guide {
        Guide::Ready(spans) if !stopped => spans
            .iter()
            .filter(|span| span.reading.is_some())
            .map(|span| json!([span.start, span.end]))
            .collect(),
        _ => Value::Null,
    };
    let eligible = (!stopped).then_some(words.guide != Guide::None);
    let read_as = words.read_as.as_ref().filter(|_| !stopped);
    json!([words.text, words.language, eligible, read_as, readings])
}

fn drawn(block: &Block, stopped: bool) -> Value {
    json!({
        "id": [block.id.turn.0, block.id.part],
        "at": block.appearance,
        "live": block.live,
        "primary": words(&block.primary, true, stopped),
        "secondary": words(&block.secondary, block.secondary_enabled, stopped),
        "room": block.secondary_enabled,
        "source": block.primary_is_source,
        "style": block.style,
        "until": block.expires.map(|at| at.0),
    })
}

#[test]
fn every_kind_of_line_looks_like_before_in_many_orders() {
    for (number, steps) in values("all-lines.json").iter().enumerate() {
        let mut stage = Stage::new(Content::default(), TextScale(1.0));
        let mut now = Time::ZERO;
        let mut expected = json!({});
        let mut held = BTreeSet::new();
        let mut absorbed = BTreeSet::new();
        let mut told = BTreeSet::new();
        let mut stopped = BTreeSet::new();
        for (index, step) in steps.as_array().unwrap().iter().enumerate() {
            let place = || format!("sequence {number}, step {index}: {}", step["events"]);
            for (name, value) in step.as_object().unwrap() {
                expected[name] = value.clone();
            }
            for event in step["events"].as_array().unwrap() {
                now = now.after(event["wait"].as_u64().unwrap_or_default());
                let event = told_event(event);
                match &event {
                    StageEvent::Piece(piece) => {
                        told.insert(piece.id.0);
                        held.insert(piece.id.0);
                        absorbed.extend(piece.absorbs.iter().map(|id| id.0));
                    }
                    StageEvent::PieceGone(id) => {
                        held.remove(&id.0);
                    }
                    StageEvent::PiecesStopped => stopped = told.clone(),
                    _ => {}
                }
                let mut effects = stage.on_event(now, event);
                while let Some(effect) = effects.pop() {
                    match effect {
                        StageEffect::Read(request) => {
                            let guide = guide(&request.text);
                            effects.extend(stage.on_event(now, StageEvent::Guide(request, guide)));
                        }
                        StageEffect::Over(id) => {
                            held.remove(&id.0);
                        }
                    }
                }
            }
            let picture = stage.picture();
            let blocks: Value = picture
                .blocks
                .iter()
                .map(|block| drawn(block, stopped.contains(&block.id.turn.0)))
                .collect();
            for name in ["id", "at", "live", "until", "style", "source", "room"] {
                let each = |blocks: &Value| -> Vec<Value> {
                    let blocks = blocks.as_array().unwrap().iter();
                    blocks.map(|block| block[name].clone()).collect()
                };
                assert_eq!(
                    each(&blocks),
                    each(&expected["blocks"]),
                    "{name} {}",
                    place()
                );
            }
            for (block, expected) in blocks
                .as_array()
                .unwrap()
                .iter()
                .zip(expected["blocks"].as_array().unwrap())
            {
                for line in ["primary", "secondary"] {
                    for part in 0..5 {
                        assert_eq!(
                            block[line][part],
                            expected[line][part],
                            "{} {line} {part} {}",
                            block["id"],
                            place()
                        );
                    }
                }
            }
            assert_eq!(picture.lower_slot, expected["lower"], "{}", place());
            assert_eq!(picture.speaker_divider, expected["divider"], "{}", place());
            let whole: BTreeSet<_> = stage
                .shown_whole()
                .map(|(id, _)| id.0)
                .filter(|id| !stopped.contains(id))
                .collect();
            assert_eq!(json!(whole), expected["whole"], "{}", place());
            let kept = |held: &mut dyn Iterator<Item = u64>| -> Vec<u64> {
                held.filter(|id| !absorbed.contains(id)).collect()
            };
            let expected = expected["held"].as_array().unwrap();
            assert_eq!(
                kept(&mut held.iter().copied()),
                kept(&mut expected.iter().map(|id| id.as_u64().unwrap())),
                "{}",
                place()
            );
        }
    }
}

#[test]
fn long_texts_are_cut_where_they_were() {
    for value in values("fragments.json") {
        let text = value[0].as_str().unwrap();
        let at = |bytes: usize| text[..bytes].chars().count();
        let cut: Value = fragments(text, value[1].as_f64().unwrap())
            .into_iter()
            .map(|part| {
                let gaps: Value = part
                    .left_out
                    .iter()
                    .map(|gap| json!([at(gap.start), at(gap.end)]))
                    .collect();
                json!([
                    part.text,
                    [at(part.range.start), at(part.range.end)],
                    gaps,
                    reading_ms(&part.text)
                ])
            })
            .collect();
        let expected: Value = value[2]
            .as_array()
            .unwrap()
            .iter()
            .map(|part| {
                let budget = (part[3].as_f64().unwrap() * 1_000.0).ceil() as u64;
                json!([part[0], part[1], part[2], budget])
            })
            .collect();
        assert_eq!(cut, expected, "{text:?}");
    }
}
