use puripuly_base::{Channel, TurnId};
use puripuly_messages::UnavailableReason;
use puripuly_settings::Settings;
use puripuly_view::LOCAL_MODELS;
use serde_json::{Map, Value, json};

use crate::arguments::{Command, InvalidArguments};
use crate::diagnostics::Diagnostic;
use crate::status::capture_channel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Accepted,
    Running,
    Applied,
    Noop,
    Partial,
    Degraded,
    Rejected,
    PersistenceFailed,
    Failed,
    ActionRequired,
    Cancelled,
    Interrupted,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub status: Status,
    pub details: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Receipt {
    pub instance_id: String,
    pub operation_id: String,
    pub request_id: String,
    pub revision: u64,
    pub outcome: Outcome,
}

#[derive(Clone, Copy, Debug)]
pub enum Commit<'a> {
    Applied,
    Degraded(&'a [Diagnostic]),
    NotSaved(&'a Diagnostic),
    Interrupted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    Sound,
    LocalModels,
    Gpu,
    Accounts,
    Photo,
    VoiceInput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresetRef {
    pub slot: u8,
    pub revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetRefusal {
    RevisionConflict,
    Empty,
    Unreadable,
    InvalidAlias,
    DuplicateAlias,
    InvalidConfiguration,
    InlineCredentials,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TargetProbe {
    NotStarted,
    Unavailable { code: &'static str },
    Succeeded,
    Failed(Diagnostic),
    Cancelled,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Running => "running",
            Self::Applied => "applied",
            Self::Noop => "noop",
            Self::Partial => "partial",
            Self::Degraded => "degraded",
            Self::Rejected => "rejected",
            Self::PersistenceFailed => "persistence_failed",
            Self::Failed => "failed",
            Self::ActionRequired => "action_required",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn terminal(self) -> bool {
        !matches!(self, Self::Accepted | Self::Running)
    }
}

impl Area {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sound => "sound",
            Self::LocalModels => "local_models",
            Self::Gpu => "gpu",
            Self::Accounts => "accounts",
            Self::Photo => "photo",
            Self::VoiceInput => "voice_input",
        }
    }
}

impl PresetRefusal {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RevisionConflict => "slot_revision_conflict",
            Self::Empty => "empty_preset",
            Self::Unreadable => "invalid_snapshot_resave",
            Self::InvalidAlias => "invalid_or_reserved_alias",
            Self::DuplicateAlias => "duplicate_alias",
            Self::InvalidConfiguration => "invalid_configuration",
            Self::InlineCredentials => "inline_credentials",
        }
    }
}

impl Receipt {
    pub fn accepted(instance: &str, operation: &str, request: &str, revision: u64) -> Self {
        Self {
            instance_id: instance.to_owned(),
            operation_id: operation.to_owned(),
            request_id: request.to_owned(),
            revision,
            outcome: Outcome::new(Status::Accepted),
        }
    }

    pub fn to_json(&self) -> Map<String, Value> {
        let status = self.outcome.status;
        let mut receipt = Map::with_capacity(6 + self.outcome.details.len());
        receipt.insert("instance_id".into(), self.instance_id.as_str().into());
        receipt.insert("operation_id".into(), self.operation_id.as_str().into());
        receipt.insert("request_id".into(), self.request_id.as_str().into());
        receipt.insert("status".into(), status.as_str().into());
        receipt.insert("terminal".into(), status.terminal().into());
        receipt.insert("revision".into(), self.revision.into());
        receipt.extend(self.outcome.details.clone());
        receipt
    }

    pub fn cannot_cancel(&self) -> Map<String, Value> {
        let mut receipt = self.to_json();
        receipt.insert("cancellation".into(), "unsupported".into());
        receipt
    }

    pub(crate) fn diagnostic_id(&self) -> Option<&str> {
        let details = &self.outcome.details;
        details
            .get("diagnostic_id")
            .or_else(|| {
                details
                    .get("transaction")?
                    .get("diagnostics")?
                    .get("diagnostic_id")
            })
            .and_then(Value::as_str)
    }
}

impl From<InvalidArguments> for Outcome {
    fn from(_: InvalidArguments) -> Self {
        Self::new(Status::Rejected).with(
            "error",
            json!({ "code": "invalid_arguments", "type": "InvalidArgumentsError" }),
        )
    }
}

impl Outcome {
    pub fn new(status: Status) -> Self {
        Self {
            status,
            details: Map::new(),
        }
    }

    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.details.insert(name.to_owned(), value.into());
        self
    }

    fn refused(code: &str) -> Self {
        Self::new(Status::Rejected).with("error", json!({ "code": code }))
    }

    pub fn revision_conflict(current: u64) -> Self {
        Self::new(Status::Rejected).with(
            "error",
            json!({ "code": "revision_conflict", "current_revision": current }),
        )
    }

    pub fn failed(failure: &Diagnostic) -> Self {
        Self::new(Status::Failed)
            .with("error", json!({ "code": failure.field("code") }))
            .with("diagnostics", failure.to_json())
            .with("diagnostic_id", failure.field("diagnostic_id"))
    }

    pub fn audio_target_unavailable() -> Self {
        Self::new(Status::ActionRequired)
            .with("error", json!({ "code": "capture_target_unavailable" }))
    }

    pub fn unavailable(area: Area) -> Self {
        Self::new(Status::Rejected).with(
            "error",
            json!({ "code": "unavailable", "area": area.as_str() }),
        )
    }

    pub fn committed(commit: Commit<'_>) -> Self {
        let (status, name, failure, secondary) = match commit {
            Commit::Applied => (
                Status::Applied,
                "settings_commit_success_runtime_applied",
                None,
                &[][..],
            ),
            Commit::Degraded(failures) => {
                let (first, rest) = failures
                    .split_first()
                    .map_or((None, &[][..]), |(first, rest)| (Some(first), rest));
                (
                    Status::Degraded,
                    "settings_commit_success_runtime_degraded",
                    first,
                    rest,
                )
            }
            Commit::NotSaved(failure) => (
                Status::PersistenceFailed,
                "settings_commit_failed",
                Some(failure),
                &[][..],
            ),
            Commit::Interrupted => (
                Status::Interrupted,
                "settings_commit_success_runtime_interrupted",
                None,
                &[][..],
            ),
        };
        let shown = secondary.len().min(4);
        Self::new(status).with(
            "transaction",
            json!({
                "status": name,
                "message": null,
                "diagnostics": failure.map(Diagnostic::to_json),
                "secondary_diagnostics": secondary[..shown]
                    .iter()
                    .map(Diagnostic::to_json)
                    .collect::<Vec<_>>(),
                "secondary_omitted_count": secondary.len() - shown,
                "secondary_truncated": secondary.len() > shown,
            }),
        )
    }

    pub fn text_admitted(turn: TurnId) -> Self {
        Self::new(Status::Applied)
            .with("admission", "admitted")
            .with("turn_id", turn_identity(turn))
            .with("child_turn_ids", json!([]))
            .with("output_delivery", "unobserved")
    }

    pub fn text_refused(turn: TurnId) -> Self {
        Self::refused("text_not_admitted")
            .with("admission", "rejected")
            .with("turn_id", turn_identity(turn))
            .with("child_turn_ids", json!([]))
            .with("output_delivery", "unobserved")
    }

    pub fn text_unavailable() -> Self {
        Self::refused("text_admission_unavailable")
            .with("admission", "unavailable")
            .with("turn_id", Value::Null)
            .with("child_turn_ids", json!([]))
            .with("output_delivery", "unobserved")
    }

    pub fn translation_enabled(enabled: bool) -> Self {
        Self::new(Status::Applied).with("translation_enabled", enabled)
    }

    pub fn translation_blocked(enabled: bool, ready: bool, reasons: &[UnavailableReason]) -> Self {
        let status = if reasons.is_empty() {
            Status::Failed
        } else {
            Status::ActionRequired
        };
        let mut error = Map::new();
        error.insert("code".into(), "translation_unavailable".into());
        error.extend(explain(reasons));
        Self::new(status)
            .with("error", error)
            .with("translation_enabled", enabled)
            .with("runtime_ready", ready)
    }

    pub fn stopping() -> Self {
        Self::new(Status::Applied).with("cleanup_outcome", "unobserved")
    }

    pub fn accept_peer_terms() -> Self {
        Self::new(Status::ActionRequired).with("action", "accept_peer_translation_terms")
    }

    pub fn unknown_preset() -> Self {
        Self::refused("unknown_preset")
    }

    pub fn preset_saved(preset: PresetRef, changed: bool) -> Self {
        Self::new(if changed {
            Status::Applied
        } else {
            Status::Noop
        })
        .preset(preset)
        .with("saved", true)
    }

    pub fn preset_not_saved(preset: PresetRef) -> Self {
        Self::new(Status::PersistenceFailed)
            .preset(preset)
            .with("saved", false)
    }

    pub fn preset_refused(preset: PresetRef, refusal: PresetRefusal) -> Self {
        let mut error = json!({ "code": refusal.as_str() });
        if refusal == PresetRefusal::InlineCredentials {
            error["action"] = "use_credential_storage".into();
        }
        Self::new(Status::Rejected)
            .preset(preset)
            .with("error", error)
    }

    pub fn preset_unavailable(preset: PresetRef, reasons: &[UnavailableReason]) -> Self {
        let mut error = Map::new();
        error.insert("code".into(), "configuration_unavailable".into());
        error.extend(explain(reasons));
        Self::new(Status::Rejected)
            .preset(preset)
            .with("error", error)
    }

    pub fn with_preset_problems(mut self, reasons: &[UnavailableReason]) -> Self {
        if !reasons.is_empty() {
            self.details
                .insert("configuration_state".into(), "unavailable".into());
            self.details.extend(explain(reasons));
        }
        self
    }

    fn preset(self, preset: PresetRef) -> Self {
        self.with("slot", preset.slot)
            .with("slot_revision", preset.revision)
    }

    pub fn for_preset(mut self, preset: PresetRef) -> Self {
        let details = std::mem::take(&mut self.details);
        self = self.preset(preset);
        self.details.extend(details);
        self
    }

    pub fn secret_verified() -> Self {
        Self::new(Status::Applied)
            .with("verification", "verified")
            .with("reason", "Verification successful")
    }

    pub fn secret_not_verified() -> Self {
        Self::new(Status::Rejected)
            .with("verification", "failed")
            .with("reason", "verification_failed")
    }

    pub fn secret_not_verifiable() -> Self {
        Self::new(Status::ActionRequired)
            .with("verification", "unavailable")
            .with("reason", "secret_has_no_verification_protocol")
    }

    pub fn desktop_overlay_unavailable() -> Self {
        Self::new(Status::ActionRequired).with("reason", "desktop_overlay_unavailable")
    }

    pub fn overlay_set(requested: bool, output: Value) -> Self {
        let is = |name: &str| output[name] == true;
        let running = is("runtime_active");
        let (status, reason) = if !requested {
            let stopped = !is("desired_enabled")
                && !running
                && output["lifecycle"] == "off"
                && output["effective_target"].is_null();
            if stopped {
                (Status::Applied, None)
            } else {
                (Status::Degraded, Some("overlay_runtime_not_ready"))
            }
        } else if is("ingress_stopped") {
            (Status::Cancelled, Some("overlay_ingress_stopped"))
        } else if !is("desired_enabled") {
            (Status::Degraded, Some("overlay_enable_not_requested"))
        } else if running && is("presentation_ready") && !output["effective_target"].is_null() {
            (Status::Applied, None)
        } else if output["failure_reason"] == "output_unavailable" {
            (Status::ActionRequired, Some("output_unavailable"))
        } else {
            (Status::Degraded, Some("overlay_runtime_not_ready"))
        };
        let outcome = Self::new(status)
            .with(
                "intent",
                json!({
                    "requested_enabled": requested,
                    "desired_enabled": output["desired_enabled"],
                }),
            )
            .with("output", output);
        match reason {
            Some(reason) => outcome.with("reason", reason),
            None => outcome,
        }
    }

    pub fn translation_probe(
        channel: Channel,
        source: &str,
        targets: &[(String, TargetProbe)],
    ) -> Self {
        let reached = targets
            .iter()
            .map(|(_, probe)| probe)
            .take_while(|probe| !matches!(probe, TargetProbe::NotStarted))
            .last();
        let last = reached.unwrap_or(&TargetProbe::Unavailable {
            code: "translation_direction_unavailable",
        });
        let outcome = Self::new(last.status())
            .with("translation_result", last.as_str())
            .with("source_language", source)
            .with(
                "target_language",
                json!(targets.first().map(|(language, _)| language)),
            )
            .with(
                "target_languages",
                json!(
                    targets
                        .iter()
                        .map(|(language, _)| language)
                        .collect::<Vec<_>>()
                ),
            )
            .with("output_delivery", "not_exercised")
            .with("display", "not_exercised")
            .with("channel", channel.as_str())
            .with(
                "target_results",
                targets
                    .iter()
                    .map(|(language, probe)| {
                        let mut result = json!({
                            "target_language": language,
                            "translation_result": probe.as_str(),
                        });
                        if let TargetProbe::Failed(failure) = probe {
                            result["diagnostics"] = failure.to_json();
                            result["diagnostic_id"] = failure.field("diagnostic_id");
                        }
                        result
                    })
                    .collect::<Vec<_>>(),
            );
        match last {
            TargetProbe::Unavailable { code } => outcome.with("error", json!({ "code": code })),
            TargetProbe::Failed(failure) => outcome
                .with("error", json!({ "code": "translation_probe_failed" }))
                .with("failure_category", failure.field("category"))
                .with("diagnostics", failure.to_json())
                .with("diagnostic_id", failure.field("diagnostic_id")),
            _ => outcome,
        }
    }
}

impl TargetProbe {
    fn as_str(&self) -> &'static str {
        match self {
            Self::NotStarted => "not_started",
            Self::Unavailable { .. } => "unavailable",
            Self::Succeeded => "succeeded",
            Self::Failed(_) => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn status(&self) -> Status {
        match self {
            Self::Succeeded => Status::Applied,
            Self::Failed(_) => Status::Failed,
            Self::Cancelled => Status::Cancelled,
            Self::NotStarted | Self::Unavailable { .. } => Status::ActionRequired,
        }
    }
}

pub fn turn_identity(turn: TurnId) -> String {
    let id = turn.0;
    format!(
        "00000000-0000-0000-{:04x}-{:012x}",
        id >> 48,
        id & 0xffff_ffff_ffff
    )
}

pub(crate) fn explain(reasons: &[UnavailableReason]) -> Map<String, Value> {
    let mut explained = Map::new();
    explained.insert(
        "reasons".into(),
        reasons
            .iter()
            .map(|reason| reason.text.as_str())
            .collect::<Vec<_>>()
            .into(),
    );
    if !reasons.is_empty() {
        explained.insert(
            "problems".into(),
            reasons
                .iter()
                .map(|reason| json!({ "message": reason.message, "needs": reason.needs }))
                .collect(),
        );
    }
    explained
}

fn local_model(id: &str) -> bool {
    LOCAL_MODELS.iter().any(|model| model.id == id)
}

pub fn without_owner(command: &Command, settings: &Settings) -> Option<Outcome> {
    let refused = |reason: &str| Outcome::new(Status::Rejected).with("reason", reason);
    Some(match command {
        Command::SetCapture {
            channel,
            enabled: false,
            ..
        } => Outcome::new(Status::Applied).with("channel", capture_channel(settings, *channel)),
        Command::TestAudio { enabled: false } => {
            Outcome::new(Status::Applied).with("audio_test", crate::status::audio_test())
        }
        Command::RetryAudio => refused("no_faulted_process_capture"),
        Command::CancelInstall { backend } => Outcome::new(Status::Rejected)
            .with("backend", backend.as_str())
            .with("reason", "no_active_install"),
        Command::CancelDownload { model_id } if local_model(model_id) => {
            Outcome::new(Status::Rejected)
                .with("model_id", model_id.as_str())
                .with("reason", "no_active_download")
        }
        Command::DownloadModel { model_id, .. }
        | Command::ImportModel { model_id, .. }
        | Command::DeleteModel { model_id }
            if local_model(model_id) =>
        {
            Outcome::unavailable(Area::LocalModels)
        }
        Command::CancelGemma => refused("no_active_preparation"),
        Command::SetCapture { .. }
        | Command::ProbeRecognition { .. }
        | Command::TestAudio { .. }
        | Command::DiagnoseAudio => Outcome::unavailable(Area::Sound),
        Command::InstallModels { .. }
        | Command::PrepareModels { .. }
        | Command::RetryModels
        | Command::PrepareGemma => Outcome::unavailable(Area::LocalModels),
        Command::DiscoverGpus => Outcome::unavailable(Area::Gpu),
        Command::LogIn(_) | Command::LogOut { .. } | Command::RefreshManagedAccount => {
            Outcome::unavailable(Area::Accounts)
        }
        Command::TestPhotoCoordinates => Outcome::unavailable(Area::Photo),
        Command::SetVoiceInput { enabled: true, .. } => Outcome::unavailable(Area::VoiceInput),
        _ => return None,
    })
}
