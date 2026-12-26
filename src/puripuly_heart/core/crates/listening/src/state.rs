use std::sync::Arc;

use puripuly_base::Failure;
use puripuly_direct::Trouble as VoiceTrouble;

use crate::plan::Plan;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Phase {
    #[default]
    Off,
    Starting(Waiting),
    On,
    Stopping,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Waiting {
    Model,
    Recognition,
    Sound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    AdmissionRejected,
    ProviderFailed,
    SourceOpenFailed,
    TargetUnavailable,
    SourceLost,
    VadFailed,
    SessionFailed,
    CleanupFailed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Trouble {
    pub reason: Reason,
    pub failure: Arc<Failure>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub wanted: bool,
    pub phase: Phase,
    pub provider: Option<Arc<str>>,
    pub trouble: Option<Trouble>,
    pub serving: Option<Arc<Plan>>,
    pub refused: Option<Arc<Plan>>,
    pub voices: Vec<VoiceTrouble>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    pub level: f64,
    pub probability: f64,
    pub threshold: f64,
    pub speech: bool,
    pub failure: Option<Arc<Failure>>,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AdmissionRejected => "admission_rejected",
            Self::ProviderFailed => "provider_failed",
            Self::SourceOpenFailed => "source_open_failed",
            Self::TargetUnavailable => "target_unavailable",
            Self::SourceLost => "source_lost",
            Self::VadFailed => "vad_failed",
            Self::SessionFailed => "session_failed",
            Self::CleanupFailed => "cleanup_failed",
        }
    }
}

impl Reason {
    pub(crate) fn of_sound(failure: &Failure, otherwise: Self) -> Self {
        match failure.code.as_str() {
            "capture.peer.target_unavailable" => Self::TargetUnavailable,
            code if code.contains("vad") || code.contains("onnxruntime") => Self::VadFailed,
            _ => otherwise,
        }
    }
}

impl Trouble {
    pub fn target_reason(&self) -> Option<&str> {
        if self.reason != Reason::TargetUnavailable {
            return None;
        }
        self.failure.fields.get("reason")?.as_str()
    }

    pub fn code(&self) -> String {
        match self.target_reason() {
            Some(reason) => format!("process_unavailable_{reason}"),
            None => self.reason.as_str().to_owned(),
        }
    }

    pub fn action(&self) -> Option<&'static str> {
        match self.failure.code.as_str() {
            "gemini_live_translate.credential_required" => Some("set_gemini_api_key"),
            "gemini_live_translate.credential_read_failed" => Some("retry_gemini_credential_read"),
            _ if self.reason == Reason::TargetUnavailable => {
                Some("select_available_capture_target")
            }
            _ => None,
        }
    }
}

impl State {
    pub fn kept(&self) -> bool {
        self.refused.is_some()
    }

    pub fn settled(&self) -> bool {
        !matches!(self.phase, Phase::Starting(_) | Phase::Stopping)
    }

    pub fn can_retry(&self) -> bool {
        let lost = |trouble: &Trouble| {
            matches!(
                trouble.reason,
                Reason::TargetUnavailable | Reason::SourceLost
            )
        };
        self.wanted && self.phase == Phase::Failed && self.trouble.as_ref().is_some_and(lost)
    }
}
