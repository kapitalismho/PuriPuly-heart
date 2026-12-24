use std::collections::VecDeque;

use puripuly_base::Time;
use puripuly_base::speech::{Piece, Position, RATE};

const LONGEST: usize = 7 * RATE;
const MARGIN_MS: u64 = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direct {
    Route(bool),
    Received { until: Time, estimated: bool },
    RoomLeft(Time),
}

#[derive(Debug, Default)]
pub struct Held {
    direct: bool,
    pieces: VecDeque<Piece>,
    samples: usize,
    shortened: bool,
    cut: Option<Time>,
    room_since: Option<Time>,
    received: bool,
}

#[derive(Debug, PartialEq)]
pub struct Selected {
    pub piece: Piece,
    pub inside_speech: bool,
}

impl Held {
    pub fn direct(&self) -> bool {
        self.direct
    }

    pub fn tell(&mut self, direct: Direct) -> bool {
        match direct {
            Direct::Route(direct) => {
                let begins = direct && !self.direct;
                self.direct = direct;
                if begins {
                    self.forget_sound();
                }
                begins
            }
            Direct::Received { until, estimated } => {
                let until = until.after(MARGIN_MS);
                let floor = if estimated { self.cut } else { self.room_since };
                self.cut = Some(floor.map_or(until, |floor| floor.max(until)));
                self.received = true;
                false
            }
            Direct::RoomLeft(at) => {
                self.forget_sound();
                self.received = false;
                self.room_since = Some(at);
                self.cut = Some(at);
                true
            }
        }
    }

    pub fn forget_sound(&mut self) {
        self.pieces.clear();
        self.samples = 0;
        self.shortened = false;
    }

    pub fn keep(&mut self, piece: Piece) {
        self.samples += piece.samples.len();
        self.pieces.push_back(piece);
        while self.samples > LONGEST
            && let Some(mut first) = self.pieces.pop_front()
        {
            self.shortened = true;
            self.samples -= first.samples.len();
            let kept = LONGEST.saturating_sub(self.samples);
            if kept > 0 {
                let skipped = first.samples.len() - kept;
                without_start(&mut first, skipped);
                self.samples += kept;
                self.pieces.push_front(first);
            }
        }
    }

    pub fn take(&mut self) -> Option<Selected> {
        while let Some(piece) = self.pieces.pop_front() {
            self.samples -= piece.samples.len();
            let began = began(&piece);
            let inside_speech = match self.cut {
                None => self.shortened,
                Some(cut) => self.received && cut < began,
            };
            self.shortened = false;
            if let Some(piece) = self.after_cut(piece) {
                return Some(Selected {
                    piece,
                    inside_speech,
                });
            }
        }
        None
    }

    pub fn after_cut(&mut self, mut piece: Piece) -> Option<Piece> {
        let Some(cut) = self.cut else {
            return Some(piece);
        };
        if piece.heard <= cut {
            return None;
        }
        self.cut = None;
        self.received = false;
        let began = began(&piece);
        if cut > began {
            let length = piece.samples.len();
            let within = cut.since(began) as usize * length;
            let skipped = within.div_ceil(piece.heard.since(began) as usize);
            if skipped >= length {
                return None;
            }
            without_start(&mut piece, skipped);
        }
        Some(piece)
    }
}

fn began(piece: &Piece) -> Time {
    let length = (piece.samples.len() * 1_000 / RATE) as u64;
    Time(piece.heard.0.saturating_sub(length))
}

fn without_start(piece: &mut Piece, samples: usize) {
    piece.samples.drain(..samples);
    piece.at = Position(piece.at.0 + samples as u64);
}
