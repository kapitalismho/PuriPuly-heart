use puripuly_base::{Clock, Failure};
use puripuly_settings::ProcessTarget;
use tokio::sync::watch;

use super::{Gone, Missing, Watch, find, processes, supported};
use crate::listener::Outlet;
use crate::loopback::delivery::{Delivery, Unheard};
use crate::loopback::stand_in::StandIn;
use crate::loopback::stream::{Feed, Stream, code};
use crate::loopback::{Captured, Capturing, Stop, failure, not_opened};

pub(crate) struct ProgramSource {
    gone: Box<dyn FnMut() -> Option<Gone>>,
    feed: Box<dyn Feed>,
    delivery: Delivery,
    state: watch::Sender<Captured>,
}

impl ProgramSource {
    pub fn open(
        target: ProcessTarget,
        outlet: Outlet,
        clock: Clock,
    ) -> Result<(Self, watch::Receiver<Captured>), Failure> {
        if !supported() {
            return Err(unavailable(Missing::UnsupportedPlatform));
        }
        let processes =
            processes().map_err(|error| not_opened(Some(format!("{:#010x}", error.code().0))))?;
        let instance = find(&target, &processes).map_err(unavailable)?;
        let mut watch = Watch::open(instance)
            .map_err(|gone| not_opened(None).because(ended(gone, "process_watch")))?;
        let stream =
            Stream::program(instance.pid, clock).map_err(|error| not_opened(Some(code(&error))))?;
        let kind = match target {
            ProcessTarget::Generic(_) => "generic_executable",
            ProcessTarget::Vrchat(_) => "vrchat",
            ProcessTarget::Discord(_) => "discord",
        };
        log::info!("[AudioDiag][ProcessCapture][peer] target_kind={kind} capture=process");
        Ok(Self::of(
            target,
            Box::new(stream),
            Box::new(move || watch.gone()),
            outlet,
            clock,
        ))
    }

    pub fn stand_in(
        stand_in: StandIn,
        target: ProcessTarget,
        outlet: Outlet,
        clock: Clock,
    ) -> Result<(Self, watch::Receiver<Captured>), Failure> {
        let feed = stand_in
            .program()
            .ok_or_else(|| unavailable(Missing::NoProcess))?;
        let gone = Box::new(move || stand_in.gone());
        Ok(Self::of(target, feed, gone, outlet, clock))
    }

    fn of(
        target: ProcessTarget,
        feed: Box<dyn Feed>,
        gone: Box<dyn FnMut() -> Option<Gone>>,
        outlet: Outlet,
        clock: Clock,
    ) -> (Self, watch::Receiver<Captured>) {
        let (state, states) = watch::channel(Captured::Program(target));
        let source = Self {
            gone,
            delivery: Delivery::new(feed.format(), outlet, clock),
            feed,
            state,
        };
        (source, states)
    }
}

impl Capturing for ProgramSource {
    fn turn(&mut self) -> Result<(), Stop> {
        let gone = (self.gone)();
        match self.delivery.pass_on(self.feed.as_mut()) {
            Ok(()) => {}
            Err(Unheard::Nobody) => return Err(Stop::Unheard),
            Err(Unheard::Broken(error)) => {
                return Err(Stop::Ended(
                    failure("source_read", "source_failure").with("windows", code(&error)),
                ));
            }
        }
        match gone {
            Some(gone) => Err(Stop::Ended(ended(gone, "source_read"))),
            None => Ok(()),
        }
    }

    fn end(self, failure: Failure) {
        self.delivery.end(&self.state, failure);
    }
}

fn unavailable(missing: Missing) -> Failure {
    failure("readiness", "target_unavailable").with("reason", missing.as_str())
}

fn ended(gone: Gone, operation: &str) -> Failure {
    match gone {
        Gone::Exited => failure(operation, "target_exited"),
        Gone::Replaced => failure(operation, "target_identity_mismatch"),
        Gone::Unknown(error) => failure("process_watch", "identity_unavailable")
            .with("windows", format!("{:#010x}", error.code().0)),
    }
}
