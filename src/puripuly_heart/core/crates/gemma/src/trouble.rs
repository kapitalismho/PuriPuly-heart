use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};

const PROVIDER: &str = "managed_gemma";

#[derive(Clone, Debug, PartialEq)]
pub enum Trouble {
    Transport(&'static str),
    Status(u16),
    Unusable(&'static str),
    Superseded,
    Released,
    Cancelled,
    Files(Arc<Failure>),
    UnknownGpu,
    ServerMissing,
    WrongVersion,
    NotLaunched(Option<i32>),
    Exited(Option<i32>),
    NotReady,
    SlotUnconfirmed,
    WarmUp(Box<Trouble>),
    Unstoppable,
}

impl Trouble {
    pub fn blames_program_files(&self) -> bool {
        matches!(self, Self::ServerMissing | Self::WrongVersion)
    }

    pub fn failure(&self) -> Failure {
        match self {
            Self::Files(failure) => (**failure).clone(),
            Self::Transport("timeout") => {
                request("timeout", FailureCategory::Timeout).with("transport_error", "timeout")
            }
            Self::Transport(reason) => {
                request("network", FailureCategory::Connectivity).with("transport_error", *reason)
            }
            Self::Status(status) => {
                let (code, category) = match status {
                    500 | 502 | 503 | 504 => ("service_unavailable", FailureCategory::Unavailable),
                    _ => ("invalid_response", FailureCategory::Provider),
                };
                Failure {
                    status: Some(*status),
                    ..request(code, category)
                }
            }
            Self::Unusable(reason) => {
                request("invalid_response", FailureCategory::Provider).with("reason", *reason)
            }
            Self::Superseded => called_off("superseded"),
            Self::Released => called_off("released"),
            Self::Cancelled => called_off("cancelled"),
            Self::UnknownGpu => runtime("runtime", "gpu_not_identifiable"),
            Self::ServerMissing => assets("runtime_files", "runtime_missing"),
            Self::WrongVersion => assets("runtime_version", "runtime_incompatible"),
            Self::NotLaunched(error) => {
                let failure = runtime("runtime_startup", "not_launched");
                match error {
                    Some(error) => failure.with("errno", *error),
                    None => failure,
                }
            }
            Self::Exited(code) => {
                assets("runtime", "process_exited").with("exit_code", serde_json::json!(code))
            }
            Self::NotReady => Failure {
                category: FailureCategory::Timeout,
                ..runtime("runtime_startup", "not_ready")
            },
            Self::SlotUnconfirmed => runtime("slot_cleanup", "not_confirmed"),
            Self::WarmUp(cause) => runtime("prefix", "warm_up_failed").because(cause.failure()),
            Self::Unstoppable => runtime("cleanup", "process_did_not_stop"),
        }
    }
}

fn request(code: &str, category: FailureCategory) -> Failure {
    Failure::new(
        "provider.llm",
        "translate",
        &format!("provider.{code}"),
        category,
    )
    .with("provider", PROVIDER)
}

fn assets(operation: &str, code: &str) -> Failure {
    Failure::new(
        "model_assets",
        operation,
        &format!("model_assets.{code}"),
        FailureCategory::Unknown,
    )
}

fn called_off(reason: &str) -> Failure {
    assets("runtime", "cancelled").with("reason", reason)
}

fn runtime(operation: &str, reason: &str) -> Failure {
    assets(operation, "runtime_failed").with("reason", reason)
}
