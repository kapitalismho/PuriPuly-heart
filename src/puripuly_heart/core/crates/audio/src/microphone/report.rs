use puripuly_base::{Failure, FailureCategory};

use super::choice::{Choice, Way};
use super::opener::{Attempt, Ending, Outcome, Status, Step};
use super::owner::State;
use crate::Format;

const COMPONENT: &str = "capture.self";

impl Step {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Find => "find",
            Self::Format => "format",
            Self::Open => "open",
            Self::Start => "start",
            Self::Read => "read",
            Self::Stalled => "stalled",
            Self::Closed => "closed",
        }
    }
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sound => "sound",
            Self::Refused(_) => "refused",
            Self::Silent => "silent",
            Self::Stuck => "stuck",
            Self::SoonLost(_) => "soon_lost",
            Self::Gone => "gone",
            Self::Dismissed => "dismissed",
        }
    }

    pub fn ending(self) -> Option<Ending> {
        match self {
            Self::Refused(ending) | Self::SoonLost(ending) => Some(ending),
            _ => None,
        }
    }
}

fn shown(format: Option<Format>) -> String {
    format.map_or("unknown".into(), |Format { rate, channels }| {
        format!("{rate}/{channels}")
    })
}

fn code(ending: Ending) -> String {
    format!("{:#010x}", ending.code)
}

pub(super) fn attempt(attempt: &Attempt) {
    let ending = attempt.outcome.ending();
    let line = format!(
        "[Capture] microphone_attempt channel=self way={} device={:?} own_format={} \
         opened_format={} outcome={} step={} code={} after_ms={}",
        attempt.way.as_str(),
        attempt.device.name,
        shown(attempt.device.own),
        shown(attempt.format),
        attempt.outcome.as_str(),
        ending.map_or("none", |ending| ending.step.as_str()),
        ending.map_or("none".into(), code),
        attempt.after_ms,
    );
    match attempt.outcome {
        Outcome::Sound | Outcome::Dismissed => log::info!("{line}"),
        _ => log::warn!("{line}"),
    }
}

pub(super) fn opened(choice: &Choice, status: &Status) {
    let (Some(device), Some(way)) = (&status.device, status.way) else {
        return;
    };
    log::info!(
        "[STT] Microphone opened: saved_host_api={:?} actual_host_api={:?} device={:?} \
         opened_device={:?} way={} fallback={} own_format={} opened_format={}",
        choice.host_api,
        way.host_api(),
        choice.device,
        device.name,
        way.as_str(),
        status.fallback,
        shown(device.own),
        shown(status.format),
    );
}

pub(super) fn only_zeros(status: &Status, only: bool) {
    let way = status.way.map_or("none", Way::as_str);
    if only {
        log::warn!("[Capture] microphone_only_zeros channel=self way={way} state=true");
    } else {
        log::info!("[Capture] microphone_only_zeros channel=self way={way} state=false");
    }
}

pub(super) fn lost(before: &State, ending: Option<Ending>) {
    log::warn!(
        "[Capture] microphone_lost channel=self way={} device={:?} step={} code={}",
        before.way.map_or("none", Way::as_str),
        before.device.as_ref().map_or("", |device| &*device.name),
        ending.map_or("device_changed", |ending| ending.step.as_str()),
        ending.map_or("none".into(), code),
    );
}

pub(super) fn failure(choice: &Choice, status: &Status) -> Failure {
    let failed = Failure::new(
        COMPONENT,
        "source_open",
        "capture.self.source_open_failed",
        FailureCategory::Unavailable,
    )
    .with("attempts", status.attempts.len());
    if status.attempts.is_empty() {
        return failed.because(
            Failure::new(
                COMPONENT,
                "device_resolution",
                "capture.self.device_resolution_failed",
                FailureCategory::Unavailable,
            )
            .with("saved_host_api", &*choice.host_api),
        );
    }
    status.attempts.iter().fold(failed, |failed, attempt| {
        let mut cause = Failure::new(
            COMPONENT,
            "source_open",
            "capture.self.source_open_failed",
            FailureCategory::Unavailable,
        )
        .with("capture_attempt", attempt.way.as_str())
        .with("outcome", attempt.outcome.as_str())
        .with("device_format", shown(attempt.device.own))
        .with("after_ms", attempt.after_ms);
        if let Some(ending) = attempt.outcome.ending() {
            cause = cause
                .with("step", ending.step.as_str())
                .with("windows_code", code(ending));
        }
        failed.because(cause)
    })
}
