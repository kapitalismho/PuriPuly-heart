use std::time::{Duration, Instant};

use puripuly_base::Clock;
use puripuly_base::speech::{Arrival, Interruption, RATE, SoundSource};
use puripuly_settings::{DiscordChannel, ProcessTarget};

use super::machine::Wish;
use super::source::OutputSource;
use super::stand_in::StandIn;
use super::stream::{Follow, Packet};
use super::{Captured, PcSound, start};
use crate::Loss;
use crate::playback::Recording;
use crate::program::ProgramSource;

const RATE_48K: u32 = 48_000;

#[test]
fn an_overrun_is_counted_and_a_pause_is_not() {
    let mut output = Follow::Position {
        next: None,
        ended: None,
    };
    let packets = [
        (480, 960, 0, true),
        (480, 1_440, 100_000, false),
        (480, 2_400, 16_358_800, false),
        (480, 11_520, 18_258_900, true),
        (96, 12_000, 18_358_900, true),
        (480, 12_480, 18_458_800, false),
        (480, 13_920, 18_758_800, false),
        (480, 14_400, 38_858_800, true),
    ];
    let losses = packets.map(|(frames, position, start, flagged)| {
        let packet = Packet {
            frames,
            position,
            start: Some(start),
            read: start,
            flagged,
        };
        output.lost_before(packet, RATE_48K)
    });
    assert_eq!(
        losses,
        [
            None,
            None,
            None,
            Some(Loss::Counted(8_640)),
            None,
            Some(Loss::Counted(384)),
            Some(Loss::Counted(960)),
            None,
        ]
    );
}

#[test]
fn only_a_late_reader_of_a_program_lost_sound() {
    let mut program = Follow::Timestamps {
        ended: None,
        emptied: 100_000,
    };
    let mut lost = |start: u64, read: u64| {
        let packet = Packet {
            frames: 480,
            position: 0,
            start: Some(start),
            read,
            flagged: false,
        };
        let lost = program.lost_before(packet, RATE_48K);
        program.emptied(read);
        lost
    };
    assert_eq!(lost(100_000, 200_000), None);
    assert_eq!(lost(338_000, 430_000), None);
    assert_eq!(lost(1_338_000, 1_830_000), Some(Loss::Counted(4_320)));
    assert_eq!(lost(1_438_020, 1_830_000), None);
}

fn counting(name: &str) -> Recording {
    let lead = RATE * 6 / 10;
    Recording {
        name: name.into(),
        channels: 1,
        rate: RATE as u32,
        sound: (0..6 * RATE)
            .map(|place| (place + 1).saturating_sub(lead) as f32)
            .collect(),
    }
}

#[derive(Default)]
struct Hearing {
    next: u64,
    jumps: Vec<u64>,
    interruptions: Vec<Interruption>,
}

fn hear(sound: &mut PcSound, hearing: &mut Hearing, time: Duration) -> Arrival {
    let until = Instant::now() + time;
    let lead = RATE as f32 * 0.6;
    while Instant::now() < until {
        match sound.next(Duration::from_millis(50)) {
            Arrival::Sound(piece) => {
                if piece.at.0 != hearing.next {
                    hearing.jumps.push(piece.at.0 - hearing.next);
                }
                if hearing.interruptions.is_empty() {
                    for (place, sample) in piece.samples.iter().enumerate() {
                        let wanted = (piece.at.0 as f32 + place as f32 + 1.0 - lead).max(0.0);
                        assert_eq!(*sample, wanted);
                    }
                }
                hearing.next = piece.at.0 + piece.samples.len() as u64;
            }
            Arrival::Interrupted(interruption) => hearing.interruptions.push(interruption),
            Arrival::Nothing => {}
            ended @ Arrival::Ended(_) => return ended,
        }
    }
    Arrival::Nothing
}

#[test]
fn a_vanished_output_is_replaced_and_taken_back() {
    let clock = Clock::default();
    let mut sound = start(move |outlet| {
        let script = "1-2 absent; 90- other absent";
        let wish = Wish::named("speaker.wav");
        OutputSource::open(
            StandIn::new(counting("speaker.wav"), script, clock),
            wish,
            outlet,
            clock,
        )
    })
    .unwrap();
    let state = sound.state();
    let captured = |name: &str, fallback| Captured::Output {
        name: name.to_owned(),
        fallback,
    };
    assert_eq!(*state.borrow(), captured("speaker.wav", false));
    let mut hearing = Hearing::default();
    let mut states = Vec::new();
    for _ in 0..29 {
        hear(&mut sound, &mut hearing, Duration::from_millis(100));
        let now = state.borrow().clone();
        if states.last() != Some(&now) {
            states.push(now);
        }
    }
    assert_eq!(
        states,
        [
            captured("speaker.wav", false),
            captured("other", true),
            captured("speaker.wav", false),
        ]
    );
    assert_eq!(
        hearing.interruptions,
        [Interruption::Lost { samples: None }; 2]
    );
    assert!(hearing.jumps.len() <= 2 && !hearing.jumps.is_empty());
}

#[test]
fn the_end_of_the_program_ends_the_sound_once() {
    let clock = Clock::default();
    let mut sound = start(move |outlet| {
        let target = ProcessTarget::Discord(DiscordChannel::Stable);
        ProgramSource::stand_in(
            StandIn::new(counting("program.wav"), "1 ended", clock),
            target,
            outlet,
            clock,
        )
    })
    .unwrap();
    let mut hearing = Hearing::default();
    let end = hear(&mut sound, &mut hearing, Duration::from_secs(3));
    let Arrival::Ended(Some(failure)) = end else {
        panic!("the sound did not end: {end:?}");
    };
    assert_eq!(failure.code, "capture.peer.target_exited");
    assert!(hearing.next.abs_diff(RATE as u64) < RATE as u64 / 10);
    assert_eq!(*sound.state().borrow(), Captured::Ended(failure.into()));
    assert!(matches!(sound.next(Duration::ZERO), Arrival::Ended(_)));
}
