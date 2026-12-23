use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use puripuly_base::speech::{BLOCK, Interruption, Piece, Position, RATE};
use puripuly_base::{Failure, Time};

use super::Purpose;
use crate::listener::Outlet;

const SAMPLES_PER_MS: u64 = RATE as u64 / 1_000;

#[derive(Clone, Default)]
pub(super) struct Audience(Arc<Shared>);

#[derive(Default)]
struct Shared {
    hall: Mutex<Hall>,
    level: AtomicU32,
}

#[derive(Default)]
struct Hall {
    members: Vec<Member>,
    next: u64,
    heard: Option<Time>,
    loudest: f32,
    measured: usize,
}

struct Member {
    number: u64,
    purpose: Purpose,
    outlet: Outlet,
    joined: u64,
    interrupted: bool,
}

impl Audience {
    fn hall(&self) -> MutexGuard<'_, Hall> {
        self.0.hall.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.0.level.load(Ordering::Relaxed))
    }

    pub fn is_empty(&self) -> bool {
        self.hall().members.is_empty()
    }

    pub fn join(&self, number: u64, purpose: Purpose, outlet: Outlet) {
        let mut hall = self.hall();
        if purpose == Purpose::Command && !hall.held() {
            for member in &mut hall.members {
                if member.purpose == Purpose::Talk {
                    let _ = member.outlet.interrupted(Interruption::HandedOver);
                    member.interrupted = true;
                }
            }
        }
        let joined = hall.next;
        hall.members.push(Member {
            number,
            purpose,
            outlet,
            joined,
            interrupted: true,
        });
    }

    pub fn leave(&self, number: u64) {
        self.hall().members.retain(|member| member.number != number);
    }

    pub fn end(&self, failure: Option<Arc<Failure>>) {
        for member in self.hall().members.drain(..) {
            member.outlet.end(failure.clone());
        }
    }

    pub fn resumes_at(&self, first_sample: Time) -> Position {
        let hall = self.hall();
        let missing = hall
            .heard
            .map_or(0, |heard| first_sample.since(heard) * SAMPLES_PER_MS);
        Position(hall.next + missing)
    }

    pub fn sound(&self, piece: Piece) {
        let mut hall = self.hall();
        hall.next = piece.at.0 + piece.samples.len() as u64;
        hall.heard = Some(piece.heard);
        if let Some(level) = hall.measure(&piece.samples) {
            self.0.level.store(level.to_bits(), Ordering::Relaxed);
        }
        let held = hall.held();
        hall.members.retain_mut(|member| {
            if held && member.purpose == Purpose::Talk {
                return true;
            }
            member.interrupted = false;
            let piece = Piece {
                at: Position(piece.at.0.saturating_sub(member.joined)),
                heard: piece.heard,
                samples: piece.samples.clone(),
            };
            member.outlet.sound(piece).is_ok()
        });
    }

    pub fn interrupted(&self, interruption: Interruption) {
        for member in &mut self.hall().members {
            if !member.interrupted {
                member.interrupted = true;
                let _ = member.outlet.interrupted(interruption);
            }
        }
    }

    pub fn silence(&self) {
        let mut hall = self.hall();
        (hall.loudest, hall.measured) = (0.0, 0);
        self.0.level.store(0, Ordering::Relaxed);
    }
}

impl Hall {
    fn held(&self) -> bool {
        self.members
            .iter()
            .any(|member| member.purpose == Purpose::Command)
    }

    fn measure(&mut self, samples: &[f32]) -> Option<f32> {
        let mut level = None;
        for sample in samples {
            self.loudest = self.loudest.max(sample.abs());
            self.measured += 1;
            if self.measured == BLOCK {
                level = Some(self.loudest.min(1.0));
                (self.loudest, self.measured) = (0.0, 0);
            }
        }
        level
    }
}
