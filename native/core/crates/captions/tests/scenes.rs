use std::path::Path;
use std::sync::Arc;

use puripuly_base::{Channel, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_captions::Content;
use puripuly_captions::stage::{Stage, StageEvent};
use serde_json::{Value, json};

fn typed(phase: TurnPhase, targets: &[(&str, TargetState)]) -> Turn {
    Turn {
        id: TurnId(1),
        channel: Channel::Own,
        typed: true,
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

#[test]
fn typed_lines_look_like_before_in_many_orders() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../protocol/values/captions/typed-lines.json");
    let sequences: Vec<Vec<Value>> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    for (number, steps) in sequences.iter().enumerate() {
        let mut stage = Stage::new(Content::default());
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
                        "line": block.turn.0,
                        "appearance": block.appearance,
                        "variant": if block.live { "active_self" } else { "finalized" },
                        "primary": [block.primary.text, block.primary.language],
                        "secondary": secondary,
                        "secondary_enabled": block.secondary_enabled,
                        "expires_ms": block.expires.0,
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
