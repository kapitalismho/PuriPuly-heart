use std::collections::VecDeque;

use puripuly_base::Failure;
use puripuly_host::failure_json;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionMode {
    #[default]
    Automatic,
    Manual,
    Off,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Availability {
    #[default]
    Starting,
    Available,
    Off,
    ReceiverUnavailable,
    SenderUnavailable,
    Closed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Observation {
    Available,
    Absent,
    #[default]
    Unavailable,
    Unsupported,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationSource {
    #[default]
    Off,
    Manual,
    Discovered,
    Fallback,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ListenerStatus {
    #[default]
    Unknown,
    NotApplicable,
    VrchatNotRunning,
    Matched,
    OtherProcess,
    NotListening,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ListenerObservation {
    pub status: ListenerStatus,
    pub vrchat_running: Option<bool>,
    pub observed_at: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Remote {
    pub host: String,
    pub send_port: Option<u16>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Unpublished {
    pub failure: Failure,
    pub completed: usize,
    pub requested: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub mode: ConnectionMode,
    pub host: String,
    pub configured_send_port: u16,
    pub configured_receive_port: u16,
    pub availability: Availability,
    pub send_port: Option<u16>,
    pub receive_port: Option<u16>,
    pub query_running: bool,
    pub advertised_port: Option<u16>,
    pub remote: Option<Remote>,
    pub query_failed: bool,
    pub query_failure: Option<Failure>,
    pub discovery: Observation,
    pub discovery_failure: Option<Failure>,
    pub avatar: Observation,
    pub avatar_failure: Option<Failure>,
    pub destination_source: DestinationSource,
    pub listener: ListenerObservation,
    pub unpublished: Option<Unpublished>,
    pub failures: VecDeque<Failure>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RediscoveryOutcome {
    Applied,
    Degraded,
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RediscoveryReason {
    LifecycleStopped,
    DiscoveryInProgress,
    ConnectionChanged,
    AutomaticModeRequired,
    OscqueryUnavailable,
    LocalSenderUnavailable,
    TargetNotFound,
    DiscoveryTimeout,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rediscovery {
    pub outcome: RediscoveryOutcome,
    pub reason: Option<RediscoveryReason>,
    pub started: bool,
    pub failure: Option<Failure>,
    pub status: Status,
}

impl Status {
    pub fn effective_mode(&self) -> ConnectionMode {
        if self.availability == Availability::Closed {
            ConnectionMode::Off
        } else {
            self.mode
        }
    }

    pub fn ports(&self) -> (Option<u16>, Option<u16>) {
        if self.receive_port.is_none() {
            return (None, None);
        }
        (
            self.send_port.or(Some(self.configured_send_port)),
            self.receive_port,
        )
    }

    pub fn output(&self) -> Value {
        let diagnostics = |failure: &Option<Failure>| failure.as_ref().map(failure_json);
        json!({
            "configured_mode": self.mode,
            "configured_host": self.host,
            "configured_send_port": self.configured_send_port,
            "configured_receive_port": self.configured_receive_port,
            "effective_mode": self.effective_mode(),
            "effective_send_port": self.send_port,
            "effective_receive_port": self.receive_port,
            "receiver_available": self.receive_port.is_some(),
            "sender_available": self.send_port.is_some(),
            "query_service_started": self.query_running,
            "query_advertised_port": self.advertised_port,
            "discovered_remote_present": self.remote.is_some(),
            "discovered_remote": self.remote,
            "query_failure": self.query_failed.then_some("oscquery_unavailable"),
            "query_diagnostics": diagnostics(&self.query_failure),
            "discovery_observation": self.discovery,
            "avatar_observation": self.avatar,
            "discovery_diagnostics": diagnostics(&self.discovery_failure),
            "avatar_diagnostics": diagnostics(&self.avatar_failure),
            "runtime_failures": [],
            "service_failures": self.failures.iter().map(failure_json).collect::<Vec<_>>(),
            "dispatch_failures": [],
            "destination_source": self.destination_source,
            "local_listener": self.listener,
            "state_publication": self.unpublished.as_ref().map(Unpublished::output),
            "local_availability": self.availability,
            "remote_delivery": "unacknowledged",
        })
    }
}

impl Unpublished {
    fn output(&self) -> Value {
        json!({
            "diagnostic_id": self.failure.id,
            "code": self.failure.code,
            "local_send_completed": self.completed,
            "local_send_requested": self.requested,
            "disposition": if self.completed > 0 { "partial" } else { "failed" },
        })
    }
}

impl Rediscovery {
    pub fn stopped(status: Status) -> Self {
        Self {
            outcome: RediscoveryOutcome::Rejected,
            reason: Some(RediscoveryReason::LifecycleStopped),
            started: false,
            failure: None,
            status,
        }
    }

    pub fn output(&self) -> Value {
        let mut output = json!({
            "status": self.outcome,
            "retry_started": self.started,
            "output": self.status.output(),
        });
        match self.outcome {
            RediscoveryOutcome::Applied => output["effect"] = "discovery_target_applied".into(),
            RediscoveryOutcome::Degraded => output["effect"] = "discovery_unavailable".into(),
            RediscoveryOutcome::Rejected => {}
        }
        if let Some(reason) = self.reason {
            output["reason"] = json!(reason);
        }
        if let Some(failure) = &self.failure {
            output["diagnostics"] = failure_json(failure).into();
        }
        output
    }
}
