use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use puripuly_base::Failure;
use puripuly_base::speech::{Arrival, Interruption, Piece, SoundSource};

pub const WAITING_PIECES: usize = 256;

enum Delivery {
    Sound(Option<Interruption>, Piece),
    Interrupted(Interruption),
}

pub struct Outlet {
    deliveries: SyncSender<Delivery>,
    failure: Arc<OnceLock<Arc<Failure>>>,
    owed: Option<Interruption>,
}

pub struct Listener {
    deliveries: Receiver<Delivery>,
    failure: Arc<OnceLock<Arc<Failure>>>,
    after: Option<Piece>,
    leaves: Option<Box<dyn FnOnce() + Send>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gone;

pub fn outlet(waiting: usize) -> (Outlet, Listener) {
    let (sender, receiver) = sync_channel(waiting);
    let failure = Arc::new(OnceLock::new());
    (
        Outlet {
            deliveries: sender,
            failure: failure.clone(),
            owed: None,
        },
        Listener {
            deliveries: receiver,
            failure,
            after: None,
            leaves: None,
        },
    )
}

impl Outlet {
    pub fn sound(&mut self, piece: Piece) -> Result<(), Gone> {
        let lost = Interruption::Lost {
            samples: Some(piece.samples.len() as u64),
        };
        match self
            .deliveries
            .try_send(Delivery::Sound(self.owed.take(), piece))
        {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(Delivery::Sound(owed, _))) => {
                self.owed = Some(together(owed, lost));
                Ok(())
            }
            Err(_) => Err(Gone),
        }
    }

    pub fn interrupted(&mut self, interruption: Interruption) -> Result<(), Gone> {
        let interruption = together(self.owed.take(), interruption);
        match self
            .deliveries
            .try_send(Delivery::Interrupted(interruption))
        {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                self.owed = Some(interruption);
                Ok(())
            }
            Err(TrySendError::Disconnected(_)) => Err(Gone),
        }
    }

    pub fn end(self, failure: Option<Arc<Failure>>) {
        if let Some(failure) = failure {
            let _ = self.failure.set(failure);
        }
    }
}

fn together(owed: Option<Interruption>, next: Interruption) -> Interruption {
    use Interruption::Lost;
    match (owed, next) {
        (None, next) => next,
        (
            Some(Lost {
                samples: Some(before),
            }),
            Lost {
                samples: Some(after),
            },
        ) => Lost {
            samples: Some(before + after),
        },
        _ => Lost { samples: None },
    }
}

impl Listener {
    pub fn leaving(mut self, leaves: impl FnOnce() + Send + 'static) -> Self {
        self.leaves = Some(Box::new(leaves));
        self
    }
}

impl SoundSource for Listener {
    fn next(&mut self, within: Duration) -> Arrival {
        if let Some(piece) = self.after.take() {
            return Arrival::Sound(piece);
        }
        match self.deliveries.recv_timeout(within) {
            Ok(Delivery::Sound(None, piece)) => Arrival::Sound(piece),
            Ok(Delivery::Sound(Some(interruption), piece)) => {
                self.after = Some(piece);
                Arrival::Interrupted(interruption)
            }
            Ok(Delivery::Interrupted(interruption)) => Arrival::Interrupted(interruption),
            Err(RecvTimeoutError::Timeout) => Arrival::Nothing,
            Err(RecvTimeoutError::Disconnected) => {
                Arrival::Ended(self.failure.get().map(|failure| Failure::clone(failure)))
            }
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if let Some(leaves) = self.leaves.take() {
            leaves();
        }
    }
}

#[cfg(test)]
mod tests {
    use puripuly_base::Time;
    use puripuly_base::speech::Position;

    use super::*;

    #[test]
    fn a_slow_listener_learns_what_it_lost() {
        let piece = |at: u64| Piece {
            at: Position(at),
            heard: Time(at),
            samples: vec![0.5; 10],
        };
        let (mut outlet, mut listener) = outlet(2);
        for at in 0..5 {
            assert_eq!(outlet.sound(piece(at * 10)), Ok(()));
        }
        let mut next = || listener.next(Duration::ZERO);
        assert_eq!(next(), Arrival::Sound(piece(0)));
        assert_eq!(next(), Arrival::Sound(piece(10)));
        assert_eq!(next(), Arrival::Nothing);
        assert_eq!(outlet.sound(piece(50)), Ok(()));
        assert_eq!(
            next(),
            Arrival::Interrupted(Interruption::Lost { samples: Some(30) })
        );
        assert_eq!(next(), Arrival::Sound(piece(50)));
        outlet.end(None);
        assert_eq!(next(), Arrival::Ended(None));
    }
}
