use puripuly_base::speech::{
    Arrival, Boundary, Heard, Interruption, Piece, Position, RATE, SegmentId,
};
use puripuly_base::{Channel, Failure, Time};

use crate::hearing::{Hearing, Hour, Judge, Numbers};
use crate::mute::Mute;
use crate::settings::Settings;
use crate::silero::Silero;
use crate::smart_turn::SmartTurnModel;

const PIECE: usize = RATE;

pub struct Replay {
    hearing: Hearing,
    now: Time,
}

impl Replay {
    pub fn new(
        channel: Channel,
        settings: Settings,
        silero: Silero,
        smart_turn: Option<SmartTurnModel>,
    ) -> Self {
        let judge = smart_turn.map_or(Judge::None, |model| Judge::Here(Box::new(model)));
        Self {
            hearing: Hearing::new(
                channel,
                Hour::AsHeard,
                settings,
                Mute::Open,
                silero,
                judge,
                Numbers::default(),
            ),
            now: Time::ZERO,
        }
    }

    pub fn mute(&mut self, mute: Mute) {
        self.hearing.mute(mute);
    }

    pub fn share_segments(&mut self, shared: bool) {
        self.hearing.share(shared);
    }

    pub fn change(&mut self, settings: Settings) {
        self.hearing.change(settings);
    }

    pub fn wait(&mut self, until: Time) -> Vec<Heard> {
        let mut heard = Vec::new();
        self.now = until;
        self.hearing.wait(until, &mut |event| heard.push(event));
        heard
    }

    pub fn arrive(&mut self, arrival: Arrival) -> Result<Vec<Heard>, Failure> {
        let mut heard = Vec::new();
        let mut out = |event| heard.push(event);
        match arrival {
            Arrival::Sound(piece) => {
                self.now = piece.heard;
                self.hearing.piece(&piece, &mut out)?;
            }
            Arrival::Interrupted(interruption) => {
                self.hearing.interrupted(self.now, interruption, &mut out);
            }
            Arrival::Nothing => {}
            Arrival::Ended(None) => self.hearing.end(self.now, &mut out)?,
            Arrival::Ended(Some(_)) => {
                let lost = Interruption::Lost { samples: None };
                self.hearing.interrupted(self.now, lost, &mut out);
            }
        }
        Ok(heard)
    }

    pub fn play(&mut self, samples: &[f32]) -> Result<Vec<Heard>, Failure> {
        let mut heard = Vec::new();
        for (index, samples) in samples.chunks(PIECE).enumerate() {
            let at = index * PIECE;
            let end = at + samples.len();
            heard.extend(self.arrive(Arrival::Sound(Piece {
                at: Position(at as u64),
                heard: Time((end * 1000 / RATE) as u64),
                samples: samples.to_vec(),
            }))?);
        }
        heard.extend(self.arrive(Arrival::Ended(None))?);
        Ok(heard)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub id: SegmentId,
    pub onset: bool,
    pub from: Position,
    pub to: Position,
    pub boundary: Boundary,
    pub silence_ms: u64,
    pub unfinished: bool,
    pub samples: Vec<f32>,
}

pub fn segments(heard: impl IntoIterator<Item = Heard>) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    for event in heard {
        match event {
            Heard::Began {
                segment,
                onset,
                from,
                lead,
                ..
            } => segments.push(Segment {
                id: segment,
                onset,
                from,
                to: from,
                boundary: Boundary::SourceEnded,
                silence_ms: 0,
                unfinished: false,
                samples: lead
                    .iter()
                    .flat_map(|block| block.samples.iter().copied())
                    .collect(),
            }),
            Heard::Sound {
                segment: Some(_),
                block,
            } => {
                if let Some(segment) = segments.last_mut() {
                    segment.to = Position(block.at.0 + block.samples.len() as u64);
                    segment.samples.extend_from_slice(&block.samples);
                }
            }
            Heard::Ended {
                boundary,
                silence_ms,
                unfinished,
                ..
            } => {
                if let Some(segment) = segments.last_mut() {
                    segment.boundary = boundary;
                    segment.silence_ms = silence_ms;
                    segment.unfinished = unfinished;
                }
            }
            Heard::Sound { segment: None, .. } | Heard::Interrupted(_) => {}
        }
    }
    segments
}
