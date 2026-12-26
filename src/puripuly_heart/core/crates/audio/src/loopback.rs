use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Duration;

use puripuly_base::speech::{Arrival, SoundSource};
use puripuly_base::{Clock, Failure, FailureCategory};
use puripuly_settings::{CaptureTarget, ProcessTarget};
use tokio::sync::watch;

use crate::Listener;
use crate::devices;
use crate::listener::{Outlet, WAITING_PIECES, outlet};
use crate::program::ProgramSource;

pub(crate) mod delivery;
pub mod machine;
mod outputs;
mod source;
pub(crate) mod stand_in;
pub(crate) mod stream;
#[cfg(test)]
mod tests;

pub use outputs::output_names;

use machine::Wish;
use outputs::Windows;
use source::OutputSource;
use stand_in::StandIn;

pub const FALLBACK: &str = "audio_test.device.default_fallback";

const POLL: Duration = Duration::from_millis(10);

#[derive(Clone, Debug, PartialEq)]
pub enum Captured {
    Output { name: String, fallback: bool },
    NoOutput,
    Program(ProcessTarget),
    Ended(Arc<Failure>),
}

pub struct PcSound {
    listener: Listener,
    state: watch::Receiver<Captured>,
}

pub(crate) trait Capturing {
    fn turn(&mut self) -> Result<(), Stop>;

    fn end(self, failure: Failure);
}

pub(crate) enum Stop {
    Unheard,
    Ended(Failure),
}

pub fn open(target: &CaptureTarget, output_device: &str, clock: Clock) -> Result<PcSound, Failure> {
    let stand_in = StandIn::chosen(clock);
    let wish = match target {
        CaptureTarget::Process(program) => {
            let program = program.clone();
            return start(move |outlet| match stand_in {
                Some(stand_in) => ProgramSource::stand_in(stand_in, program, outlet, clock),
                None => ProgramSource::open(program, outlet, clock),
            });
        }
        CaptureTarget::NamedOutput(name) => Wish::named(name),
        CaptureTarget::DefaultOutput => Wish::named(output_device),
    };
    match stand_in {
        Some(stand_in) => start(move |outlet| OutputSource::open(stand_in, wish, outlet, clock)),
        None => start(move |outlet| {
            let windows =
                Windows::new(clock).map_err(|error| not_opened(Some(stream::code(&error))))?;
            OutputSource::open(windows, wish, outlet, clock)
        }),
    }
}

fn start<C: Capturing>(
    open: impl FnOnce(Outlet) -> Result<(C, watch::Receiver<Captured>), Failure> + Send + 'static,
) -> Result<PcSound, Failure> {
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = stop.clone();
    let (outlet, listener) = outlet(WAITING_PIECES);
    let (opened, opening) = sync_channel(1);
    let thread = thread::Builder::new()
        .name("pc-sound".to_owned())
        .spawn(move || {
            devices::ready();
            let _boost = devices::boost();
            let mut capture = match open(outlet) {
                Ok((capture, state)) => {
                    let _ = opened.send(Ok(state));
                    capture
                }
                Err(failure) => {
                    let _ = opened.send(Err(failure));
                    return;
                }
            };
            while !stopped.load(Ordering::Relaxed) {
                match capture.turn() {
                    Ok(()) => thread::sleep(POLL),
                    Err(Stop::Unheard) => return,
                    Err(Stop::Ended(failure)) => {
                        log::warn!("{failure}");
                        return capture.end(failure);
                    }
                }
            }
        })
        .map_err(|error| not_opened(Some(error.to_string())))?;
    let state = opening.recv().unwrap_or_else(|_| Err(not_opened(None)))?;
    Ok(PcSound {
        listener: listener.leaving(move || {
            stop.store(true, Ordering::Relaxed);
            let _ = thread.join();
        }),
        state,
    })
}

impl PcSound {
    pub fn state(&self) -> watch::Receiver<Captured> {
        self.state.clone()
    }
}

impl SoundSource for PcSound {
    fn next(&mut self, within: Duration) -> Arrival {
        self.listener.next(within)
    }
}

pub(crate) fn failure(operation: &str, code: &str) -> Failure {
    Failure::new(
        "capture.peer",
        operation,
        &format!("capture.peer.{code}"),
        FailureCategory::Unknown,
    )
}

pub(crate) fn not_opened(windows: Option<String>) -> Failure {
    let failure = failure("source_open", "source_open_failed");
    match windows {
        Some(code) => failure.with("windows", code),
        None => failure,
    }
}
