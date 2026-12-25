use std::sync::Arc;

use puripuly_base::{Clock, Failure, Time};
use tokio::sync::watch;
use wasapi::WasapiError;

use super::Captured;
use super::stream::Feed;
use crate::listener::{Gone, Outlet};
use crate::{Converter, Format, Loss};

const WARN_EVERY_MS: u64 = 1_000;

pub(crate) struct Delivery {
    converter: Converter,
    outlet: Outlet,
    sound: Vec<f32>,
    moved_ms: Option<u64>,
    losses: Losses,
    clock: Clock,
}

pub(crate) enum Unheard {
    Nobody,
    Broken(WasapiError),
}

#[derive(Default)]
struct Losses {
    gaps: u64,
    frames: u64,
    told: Option<(Time, u64, u64)>,
}

impl From<Gone> for Unheard {
    fn from(_: Gone) -> Self {
        Self::Nobody
    }
}

impl Delivery {
    pub fn new(format: Format, outlet: Outlet, clock: Clock) -> Self {
        Self {
            converter: Converter::new(format),
            outlet,
            sound: Vec::new(),
            moved_ms: None,
            losses: Losses::default(),
            clock,
        }
    }

    pub fn moved(&mut self, format: Format, missing_ms: u64) {
        if format != self.converter.format() {
            self.converter = Converter::new(format).starting(self.converter.position());
        }
        self.moved_ms = Some(self.moved_ms.unwrap_or(0) + missing_ms);
    }

    pub fn pass_on(&mut self, feed: &mut dyn Feed) -> Result<(), Unheard> {
        while let Some(taken) = feed.take(&mut self.sound).map_err(Unheard::Broken)? {
            if let Some(missing_ms) = self.moved_ms.take() {
                let frames = missing_ms * u64::from(feed.format().rate) / 1_000;
                self.interrupt(Loss::Estimated(frames))?;
            }
            if let Some(loss) = taken.lost {
                self.interrupt(loss)?;
                self.losses.count(loss);
            }
            if let Some(piece) = self.converter.convert(&self.sound, taken.heard) {
                self.outlet.sound(piece)?;
            }
        }
        self.losses.tell(self.clock.now());
        Ok(())
    }

    pub fn end(self, state: &watch::Sender<Captured>, failure: Failure) {
        let failure = Arc::new(failure);
        state.send_replace(Captured::Ended(failure.clone()));
        self.outlet.end(Some(failure));
    }

    fn interrupt(&mut self, loss: Loss) -> Result<(), Gone> {
        self.outlet.interrupted(self.converter.lost(loss))
    }
}

impl Losses {
    fn count(&mut self, loss: Loss) {
        let (Loss::Counted(frames) | Loss::Estimated(frames)) = loss;
        self.gaps += 1;
        self.frames += frames;
    }

    fn tell(&mut self, now: Time) {
        let (at, gaps, frames) = match self.told {
            None => (None, 0, 0),
            Some((at, gaps, frames)) => (Some(at), gaps, frames),
        };
        if self.gaps == gaps || at.is_some_and(|at| now.since(at) < WARN_EVERY_MS) {
            return;
        }
        log::warn!(
            "[Peer · Capture] Audio callback interruption observed · \
             Callback events {} (+{}) · Dropped frames {} (+{})",
            self.gaps,
            self.gaps - gaps,
            self.frames,
            self.frames - frames,
        );
        self.told = Some((now, self.gaps, self.frames));
    }
}
