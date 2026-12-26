mod common;

use puripuly_base::speech::{Arrival, BLOCK, Heard, Interruption, Piece, Position};
use puripuly_base::{Channel, Time};
use puripuly_speech::{Cutting, Mute, Replay, Settings};

fn blocks_before_the_mute(cutting: Cutting) -> usize {
    let settings = Settings {
        cutting,
        ..Settings::PEER
    };
    let mut replay = Replay::new(Channel::Own, settings, common::silero(Channel::Own), None);
    replay.mute(Mute::Muted { from: Time(400) });
    let sound = &common::sound("sentence-en")[..32 * BLOCK];
    let heard: Vec<_> = sound
        .chunks(BLOCK)
        .enumerate()
        .flat_map(|(index, samples)| {
            let piece = Piece {
                at: Position((index * BLOCK) as u64),
                heard: Time((index as u64 + 1) * 32),
                samples: samples.to_vec(),
            };
            let arrival = Arrival::Sound(piece);
            replay.arrive(arrival).unwrap()
        })
        .collect();
    let muted = |event: &Heard| matches!(event, Heard::Interrupted(Interruption::Muted));
    let end = heard.iter().position(muted).expect("it was never muted");
    let sounds = |event: &&Heard| matches!(event, Heard::Sound { .. });
    heard[..end].iter().filter(sounds).count()
}

#[test]
fn a_mute_closes_the_microphone_at_its_time_in_the_sound() {
    assert_eq!(blocks_before_the_mute(Cutting::AtSilence), 12);
    assert_eq!(blocks_before_the_mute(Cutting::Never), 0);
}
