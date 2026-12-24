use puripuly_base::Failure;
use puripuly_catalog::{Diagnostic, Outcome, Status};
use puripuly_messages::{
    CommandResult, Message, Need, NeedKind, OperationStatus, UnavailableReason,
};
use puripuly_view::{Rejection, known};
use serde_json::{Map, Value, json};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shown {
    pub status: OperationStatus,
    pub code: Option<String>,
    pub message: Option<Message>,
    pub field: Option<String>,
    pub needs: Option<Need>,
    pub diagnostic_id: Option<String>,
    pub result: Option<CommandResult>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Answer {
    pub outcome: Outcome,
    pub shown: Shown,
    pub failure: Option<Box<Failure>>,
}

impl Shown {
    pub fn new(status: OperationStatus) -> Self {
        Self {
            status,
            code: None,
            message: None,
            field: None,
            needs: None,
            diagnostic_id: None,
            result: None,
        }
    }
}

impl From<Outcome> for Answer {
    fn from(outcome: Outcome) -> Self {
        Self::explained(outcome, None)
    }
}

impl Answer {
    pub fn explained(outcome: Outcome, prefix: Option<&str>) -> Self {
        Self {
            shown: shown(&outcome, prefix),
            outcome,
            failure: None,
        }
    }

    pub fn applied() -> Self {
        Outcome::new(Status::Applied).into()
    }

    pub fn noop() -> Self {
        Outcome::new(Status::Noop).into()
    }

    pub fn returning(result: CommandResult) -> Self {
        let mut answer = Self::applied();
        answer.shown.result = Some(result);
        answer
    }

    pub fn refused(status: Status, code: &str, message: Message) -> Self {
        let mut answer = Self::from(Outcome::new(status).with("error", json!({ "code": code })));
        answer.shown.message = Some(message);
        answer
    }

    pub fn rejected(code: &str, message: &str) -> Self {
        Self::refused(Status::Rejected, code, Message::new(message))
    }

    pub fn unavailable(message: &str) -> Self {
        Self::rejected("unavailable", message)
    }

    pub fn misplaced(rejection: Rejection) -> Self {
        let mut answer = Self::refused(Status::Rejected, "invalid_value", rejection.reason);
        answer.shown.field = Some(rejection.field.to_owned());
        answer
    }

    pub fn failed(failure: &Diagnostic, message: Message) -> Self {
        let mut answer = Self::from(Outcome::failed(failure));
        answer.shown.message = Some(message);
        answer
    }

    pub fn blocked(code: &str, reason: &UnavailableReason) -> Self {
        let mut answer = Self::refused(Status::ActionRequired, code, reason.message.clone());
        answer.shown.needs.clone_from(&reason.needs);
        answer
    }

    pub fn with(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.outcome = self.outcome.with(name, value);
        self
    }

    pub fn with_all(mut self, details: Map<String, Value>) -> Self {
        self.outcome.details.extend(details);
        self
    }

    pub fn needing(mut self, kind: NeedKind, id: &str) -> Self {
        self.shown.needs = Some(Need::new(kind, id));
        self
    }

    pub fn saved(&self) -> bool {
        matches!(
            self.outcome.status,
            Status::Applied | Status::Degraded | Status::Interrupted
        )
    }
}

fn shown(outcome: &Outcome, prefix: Option<&str>) -> Shown {
    let details = &outcome.details;
    let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
    let error = details.get("error");
    let action = details.get("action").and_then(Value::as_str);
    let code = text(error.and_then(|error| error.get("code")))
        .or_else(|| text(details.get("reason")))
        .or_else(|| action.map(str::to_owned));
    let problems = error
        .and_then(|error| error.get("problems"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let diagnostic_id = text(details.get("diagnostic_id")).or_else(|| {
        text(
            details
                .get("transaction")?
                .get("diagnostics")?
                .get("diagnostic_id"),
        )
    });
    let plain = Shown {
        code,
        diagnostic_id,
        ..Shown::new(operation_status(outcome.status))
    };
    match outcome.status {
        Status::Accepted
        | Status::Pending
        | Status::Running
        | Status::Applied
        | Status::Noop
        | Status::Cancelled => return plain,
        Status::Degraded if problems.is_empty() => return plain,
        _ => {}
    }
    if let Some(needs) = action.and_then(action_needs) {
        return Shown {
            needs: Some(needs),
            ..plain
        };
    }
    let named = prefix
        .zip(plain.code.as_deref())
        .map(|(prefix, code)| format!("{prefix}.{code}"))
        .filter(|id| known(id));
    let general = || {
        let id = match (plain.code.as_deref(), outcome.status) {
            (Some("revision_conflict"), _) => "operation.changed_elsewhere",
            (_, Status::PersistenceFailed) => "operation.save_failed",
            _ => "operation.failed",
        };
        id.to_owned()
    };
    let told = problems
        .first()
        .and_then(|problem| serde_json::from_value(problem.get("message")?.clone()).ok());
    let needs = problems
        .iter()
        .find_map(|problem| serde_json::from_value(problem.get("needs")?.clone()).ok());
    Shown {
        message: Some(told.unwrap_or_else(|| Message::new(named.unwrap_or_else(general)))),
        needs,
        ..plain
    }
}

fn operation_status(status: Status) -> OperationStatus {
    match status {
        Status::Accepted | Status::Pending | Status::Running => OperationStatus::Running,
        Status::Applied => OperationStatus::Applied,
        Status::Noop => OperationStatus::Noop,
        Status::Partial | Status::Degraded => OperationStatus::Degraded,
        Status::Rejected => OperationStatus::Rejected,
        Status::PersistenceFailed => OperationStatus::PersistenceFailed,
        Status::Failed => OperationStatus::Failed,
        Status::ActionRequired => OperationStatus::ActionRequired,
        Status::Cancelled => OperationStatus::Cancelled,
        Status::Interrupted => OperationStatus::Interrupted,
    }
}

fn action_needs(action: &str) -> Option<Need> {
    Some(match action {
        "accept_peer_translation_terms" => Need::new(NeedKind::Consent, "peer_translation"),
        "set_gemini_api_key" | "retry_gemini_credential_read" => {
            Need::new(NeedKind::Credential, "gemini_api_key")
        }
        "select_available_capture_target" => Need::new(NeedKind::Setting, "audio.loopback_target"),
        "select_available_audio_devices" => Need::new(NeedKind::Setting, "audio.input_device"),
        "qq" | "discord" => Need::new(NeedKind::Account, action),
        _ => return None,
    })
}
