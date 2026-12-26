use std::sync::{Arc, OnceLock};

use puripuly_base::Clock;
use puripuly_control::Control;
use puripuly_control::runtime::Notice;
use puripuly_host::{Circumstances, Disposition, Failures, Severity};
use puripuly_puri::{Puri, Report, Setup};
use puripuly_relay::Relay;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use crate::hearing::tell_changes;
use crate::parts::Parts;

pub struct Chat {
    pub puri: Arc<OnceLock<Puri>>,
    pub relay: Option<Relay>,
    pub clock: Clock,
    pub failures: Failures,
    pub notices: UnboundedSender<Notice>,
}

impl Chat {
    pub fn start(self, control: Control<Parts>) {
        let (puri, reports) = puripuly_puri::start(Setup {
            app: Arc::new(control),
            relay: self.relay,
            clock: self.clock,
        });
        let _ = self.puri.set(puri.clone());
        tell_changes(puri.watch(), self.notices, |_| Notice::ChatMoved);
        tokio::spawn(tell_failures(reports, self.failures));
    }
}

async fn tell_failures(mut reports: UnboundedReceiver<Report>, failures: Failures) {
    while let Some(report) = reports.recv().await {
        let Report::Failed { failure, degraded } = report else {
            continue;
        };
        let circumstances = if degraded {
            Circumstances {
                severity: Severity::Warning,
                disposition: Disposition::Degraded,
                ..Circumstances::default()
            }
        } else {
            Circumstances::default()
        };
        failures.report_as(&failure, &circumstances);
    }
}
