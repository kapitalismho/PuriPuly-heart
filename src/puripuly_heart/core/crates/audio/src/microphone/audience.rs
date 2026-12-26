use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use puripuly_base::speech::{BLOCK, Interruption, Piece, Position, RATE};
use puripuly_base::{Failure, Time};

use super::Purpose;
use crate::listener::Outlet;

const SAMPLES_PER_MS: u64 = RATE as u64 / 1_000;

#[derive(Clone, Default)]
pub(super) struct Audience(Arc<Shared>);

pub(super) struct Entrance {
    shared: Arc<Shared>,
    number: u64,
}

pub struct Hold(Arc<Shared>);

#[derive(Default)]
struct Shared {
    hall: Mutex<Hall>,
    level: AtomicU32,
}

#[derive(Default)]
struct Hall {
    members: Vec<Member>,
    holds: usize,
    admitted: Option<u64>,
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

impl Shared {
    fn hall(&self) -> MutexGuard<'_, Hall> {
        self.hall.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Audience {
    fn hall(&self) -> MutexGuard<'_, Hall> {
        self.0.hall()
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.0.level.load(Ordering::Relaxed))
    }

    pub fn is_empty(&self) -> bool {
        self.hall().members.is_empty()
    }

    pub fn join(&self, number: u64, purpose: Purpose, outlet: Outlet) {
        let mut hall = self.hall();
        let joined = hall.next;
        hall.members.push(Member {
            number,
            purpose,
            outlet,
            joined,
            interrupted: true,
        });
    }

    pub fn hold(&self) -> Hold {
        let mut hall = self.hall();
        if hall.holds == 0 {
            for member in &mut hall.members {
                if member.purpose == Purpose::Talk {
                    let _ = member.outlet.interrupted(Interruption::HandedOver);
                    member.interrupted = true;
                }
            }
        }
        hall.holds += 1;
        Hold(self.0.clone())
    }

    pub fn leave(&self, number: u64) {
        self.hall().members.retain(|member| member.number != number);
    }

    pub fn end(&self, failure: Option<Arc<Failure>>) {
        for member in self.hall().members.drain(..) {
            member.outlet.end(failure.clone());
        }
    }

    pub fn admit(&self, number: u64) -> Entrance {
        self.hall().admitted = Some(number);
        Entrance {
            shared: self.0.clone(),
            number,
        }
    }

    pub fn revoke(&self) {
        let mut hall = self.hall();
        hall.admitted = None;
        hall.interrupted(Interruption::Lost { samples: None });
        (hall.loudest, hall.measured) = (0.0, 0);
        self.0.level.store(0, Ordering::Relaxed);
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.0.hall().holds -= 1;
    }
}

impl Entrance {
    fn hall(&self) -> Option<MutexGuard<'_, Hall>> {
        Some(self.shared.hall()).filter(|hall| hall.admitted == Some(self.number))
    }

    pub fn resumes_at(&self, first_sample: Time) -> Position {
        let hall = self.shared.hall();
        let missing = hall
            .heard
            .map_or(0, |heard| first_sample.since(heard) * SAMPLES_PER_MS);
        Position(hall.next + missing)
    }

    pub fn sound(&self, piece: Piece) {
        let Some(mut hall) = self.hall() else {
            return;
        };
        hall.next = piece.at.0 + piece.samples.len() as u64;
        hall.heard = Some(piece.heard);
        if let Some(level) = hall.measure(&piece.samples) {
            self.shared.level.store(level.to_bits(), Ordering::Relaxed);
        }
        let held = hall.holds > 0;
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
        if let Some(mut hall) = self.hall() {
            hall.interrupted(interruption);
        }
    }
}

impl Hall {
    fn interrupted(&mut self, interruption: Interruption) {
        for member in &mut self.members {
            if !member.interrupted {
                member.interrupted = true;
                let _ = member.outlet.interrupted(interruption);
            }
        }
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
