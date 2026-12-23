mod common;

use std::collections::VecDeque;
use std::time::Duration;

use puripuly_base::speech::{Arrival, Boundary, Heard, Piece, Position, RATE, SoundSource};
use puripuly_base::{Channel, Clock, Time};
use puripuly_speech::{
    Mute, Numbers, Replay, Segment, Settings, Setup, Timeline, listen, segments,
};

const PIECE: usize = RATE / 100;

struct Pieces {
    left: VecDeque<Piece>,
    ends: bool,
}

impl SoundSource for Pieces {
    fn next(&mut self, within: Duration) -> Arrival {
        match self.left.pop_front() {
            Some(piece) => Arrival::Sound(piece),
            None if self.ends => Arrival::Ended(None),
            None => {
                std::thread::sleep(within);
                Arrival::Nothing
            }
        }
    }
}

fn pieces(until_ms: usize) -> VecDeque<Piece> {
    let path = common::repository().join("protocol/recordings/sound/en-long.wav");
    let sound: Vec<f32> = hound::WavReader::open(path)
        .unwrap()
        .samples::<i16>()
        .take(until_ms * RATE / 1000)
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect();
    let pieces = sound.chunks(PIECE).enumerate();
    pieces
        .map(|(index, samples)| Piece {
            at: Position((index * PIECE) as u64),
            heard: Time((index as u64 + 1) * 10),
            samples: samples.to_vec(),
        })
        .collect()
}

async fn first_segment(left: VecDeque<Piece>, ends: bool) -> Segment {
    let source = Box::new(Pieces { left, ends });
    let setup = Setup {
        channel: Channel::Peer,
        source,
        settings: Settings::PEER,
        mute: Mute::Open,
        silero: common::silero(Channel::Peer),
        smart_turn: None,
        numbers: Numbers::default(),
        timeline: Timeline::default(),
        clock: Clock::default(),
    };
    let (_ear, mut outbox) = listen(setup).unwrap();
    let mut heard = Vec::new();
    while !matches!(heard.last(), Some(Heard::Ended { .. })) {
        heard.push(outbox.recv().await.expect("the ear ended"));
    }
    segments(heard).remove(0)
}

#[tokio::test]
async fn a_cut_follows_the_sound_and_not_the_moment_it_is_worked_on() {
    let mut replay = Replay::new(
        Channel::Peer,
        Settings::PEER,
        common::silero(Channel::Peer),
        None,
    );
    let heard = pieces(7_000)
        .into_iter()
        .flat_map(|piece| replay.arrive(Arrival::Sound(piece)).unwrap());
    let due = segments(heard).remove(0);
    let cut = first_segment(pieces(7_000), true).await;
    assert_eq!(due.boundary, Boundary::Deadline);
    assert_eq!((cut.boundary, cut.to), (due.boundary, due.to));
}

#[tokio::test]
async fn a_sound_that_stops_arriving_is_cut_by_the_clock() {
    let cut = first_segment(pieces(3_000), false).await;
    assert_eq!(cut.boundary, Boundary::Deadline);
}
