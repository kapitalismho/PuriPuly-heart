use puripuly_base::Time;
use puripuly_base::speech::{Piece, Position};
use puripuly_speech::Direct;
use puripuly_speech::held::{Held, Selected};
use serde_json::Value;

fn number(value: &Value) -> u64 {
    value.as_u64().expect("the value is a number")
}

fn near(ours: Option<(Piece, bool)>, theirs: &Value) -> bool {
    let Some((piece, inside_speech)) = ours else {
        return theirs.is_null();
    };
    let Some(theirs) = theirs.as_array() else {
        return false;
    };
    let (at, length) = (number(&theirs[0]), number(&theirs[1]));
    let inside = theirs.get(2).and_then(Value::as_bool).unwrap_or_default();
    piece.at.0.abs_diff(at) <= 1
        && (piece.samples.len() as u64).abs_diff(length) <= 1
        && inside_speech == inside
}

#[test]
fn game_audio_is_kept_and_cut_as_in_python() {
    let exported: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../../protocol/values/link/held.json"
    )))
    .expect("the exported values are JSON");
    let sequences = exported.as_array().expect("the sequences are a list");
    for (index, sequence) in sequences.iter().enumerate() {
        let mut held = Held::default();
        for step in sequence.as_array().expect("a sequence is a list") {
            match step[0].as_str() {
                Some("sound") => {
                    let piece = Piece {
                        at: Position(number(&step[1])),
                        heard: Time(number(&step[3])),
                        samples: vec![0.0; number(&step[2]) as usize],
                    };
                    let heard = if held.direct() {
                        held.keep(piece);
                        None
                    } else {
                        held.after_cut(piece)
                    };
                    let heard = heard.map(|piece| (piece, false));
                    assert!(near(heard, &step[4]), "{index}: {step}");
                }
                Some("route") => {
                    let direct = step[1] == true;
                    held.tell(Direct::Route(direct));
                    let heard = std::iter::from_fn(|| held.take().filter(|_| !direct));
                    let heard: Vec<Selected> = heard.collect();
                    let theirs = step[2].as_array().expect("what was heard is a list");
                    assert_eq!(heard.len(), theirs.len(), "{index}: {step}");
                    for (ours, theirs) in heard.into_iter().zip(theirs) {
                        let ours = Some((ours.piece, ours.inside_speech));
                        assert!(near(ours, theirs), "{index}: {step}");
                    }
                }
                Some("received") => {
                    held.tell(Direct::Received {
                        until: Time(number(&step[1])),
                        estimated: step[2] == true,
                    });
                }
                _ => {
                    held.tell(Direct::RoomLeft(Time(number(&step[1]))));
                }
            }
        }
    }
}
