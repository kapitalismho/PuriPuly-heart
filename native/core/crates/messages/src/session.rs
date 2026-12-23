use std::collections::BTreeMap;

use serde_json::Value;

use crate::schema::{Invalid, check};
use crate::{
    CalibrationChoices, Collections, CommandResult, FieldRule, Map, Message, Operation, Sections,
};

pub const PROTOCOL_VERSION: i64 = 2;
pub const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_CLIENT_MESSAGE_BYTES: usize = 1024 * 1024;

defined_names! {
    enum Feed ("What a client has to ask for: private text and live sound levels. Levels are measured only while asked for.") {
        Conversation = "conversation",
        Chat = "chat",
        LevelsSelf = "levels.self",
        LevelsPeer = "levels.peer",
    }
}

inline_names! {
    enum ProtocolErrorCode {
        IncompatibleProtocol = "incompatible_protocol",
        Unauthorized = "unauthorized",
        StaleInstance = "stale_instance",
        ClientsUnavailable = "clients_unavailable",
        Stopping = "stopping",
        InvalidMessage = "invalid_message",
        MessageTooLarge = "message_too_large",
    }
    enum RefusalCode {
        InvalidMessage = "invalid_message",
        UnknownCommand = "unknown_command",
        InvalidArguments = "invalid_arguments",
        RevisionRequired = "revision_required",
        IdReused = "id_reused",
        Busy = "busy",
        Stopping = "stopping",
        InternalError = "internal_error",
        NotRunning = "not_running",
        NotCancellable = "not_cancellable",
    }
    enum ClosingReason {
        Stopping = "stopping",
        ProtocolError = "protocol_error",
        Failed = "failed",
    }
    enum LaunchPhase {
        Ready = "ready",
        Running = "running",
        Failed = "failed",
    }
}

objects! {
    struct ClientInfo {
        name: String ["minLength": 1, "maxLength": 64],
        version: String ["maxLength": 64],
    }
    struct Hello ("The first line. token and instance_id are needed only on a port. attend: this is the app's window, and the core must not keep listening without it.") [private] {
        protocol: i64,
        client: ClientInfo,
    } optional {
        token: String,
        instance_id: String,
        attend: bool,
        feeds: Vec<Feed> ["uniqueItems": true],
    }
    struct CommandMessage as "Command" ("Runs once per id; sending the same id and arguments again only asks for its result. revision is the settings revision the change was based on.") [private] {
        id: String ["minLength": 16, "maxLength": 128],
        name: String,
        arguments: Map,
    } optional {
        revision: i64,
    }
    struct Watch {
        feeds: Vec<Feed> ["uniqueItems": true],
    }
    struct Resync as "Sync" ("Asks for the complete state again.") {
    }
    struct Cancel {
        id: String ["minLength": 16, "maxLength": 128],
    }
    struct Bye ("The window closed on purpose.") {
    }
    struct Welcome {
        protocol: i64,
        core_version: String,
        instance_id: String,
        session: String,
    }
    struct ErrorValues {
    } optional {
        supported: Vec<i64>,
        core_version: String,
        rule: String,
    }
    struct ProtocolError {
        code: ProtocolErrorCode,
        values: ErrorValues,
    }
    struct ChoicesPart ("Only the changed members of choices. Each entry in fields replaces that setting's rule; the other rules stay.") {
    } optional {
        checked: bool,
        fields: BTreeMap<String, FieldRule>,
        calibration: CalibrationChoices,
        gpu_discovered: bool,
        recent_languages: Vec<String>,
    }
    struct StateParts {
    } optional {
        choices: ChoicesPart,
    }
    struct StateUpdate ("previous is null when this is the complete state; otherwise it is the version this one follows. If it is not the version you hold, send sync. parts changes members of a section already held and never comes with the complete state.") {
        version: u64,
        previous: Option<u64>,
        sections: Sections,
        collections: Collections,
    } optional {
        parts: Box<StateParts>,
    }
    struct Accepted {
        id: String,
    }
    struct RefusalError {
        code: RefusalCode,
        detail: Option<String>,
    }
    struct Refused ("The command did not start.") {
        id: String,
        error: RefusalError,
    }
    struct Finished {
        id: String,
        operation: Operation,
        result: Option<CommandResult>,
    }
    struct Level {
        level: f64 ["minimum": 0, "maximum": 1],
        probability: f64 ["minimum": 0, "maximum": 1],
        threshold: f64 ["minimum": 0, "maximum": 1],
        speech: bool,
        failure: Option<Message>,
    }
    struct LevelChannels {
    } optional {
        own = "self": Level,
        peer: Level,
    }
    struct Levels {
        channels: LevelChannels,
    }
    struct Closing {
        reason: ClosingReason,
    }
    struct LaunchReport ("The line run-headless --attended prints. ready: this process is the core. running: another core already owns these settings. With a port, connect to it there; without one, keep talking on this process's standard input and output.") [private] {
        state: LaunchPhase,
        protocol: i64,
    } optional {
        port: u16,
        token: String,
        instance_id: String,
        reason: String,
        diagnostic_id: String,
    }
}

tagged_union! {
    ClientMessage by "type" {
        Hello(Hello) = "hello",
        Command(CommandMessage) = "command",
        Watch(Watch) = "watch",
        Sync(Resync) = "sync",
        Cancel(Cancel) = "cancel",
        Bye(Bye) = "bye",
    }
}

tagged_union! {
    ServerMessage by "type" {
        Welcome(Welcome) = "welcome",
        Error(ProtocolError) = "error",
        State(StateUpdate) = "state",
        Accepted(Accepted) = "accepted",
        Refused(Refused) = "refused",
        Finished(Finished) = "finished",
        Levels(Levels) = "levels",
        Closing(Closing) = "closing",
    }
}

impl Welcome {
    pub fn new(instance_id: impl Into<String>, session: impl Into<String>) -> Self {
        Self {
            protocol: PROTOCOL_VERSION,
            core_version: CORE_VERSION.to_owned(),
            instance_id: instance_id.into(),
            session: session.into(),
        }
    }
}

impl LaunchReport {
    pub fn ready(instance_id: impl Into<String>) -> Self {
        Self {
            instance_id: Some(instance_id.into()),
            ..Self::empty(LaunchPhase::Ready)
        }
    }

    pub fn running(instance_id: impl Into<String>) -> Self {
        Self {
            instance_id: Some(instance_id.into()),
            ..Self::empty(LaunchPhase::Running)
        }
    }

    pub fn failed(reason: impl Into<String>, diagnostic_id: Option<String>) -> Self {
        Self {
            reason: Some(reason.into()),
            diagnostic_id,
            ..Self::empty(LaunchPhase::Failed)
        }
    }

    fn empty(state: LaunchPhase) -> Self {
        Self {
            state,
            protocol: PROTOCOL_VERSION,
            port: None,
            token: None,
            instance_id: None,
            reason: None,
            diagnostic_id: None,
        }
    }
}

impl ProtocolError {
    pub fn new(code: ProtocolErrorCode) -> Self {
        Self {
            code,
            values: ErrorValues {
                supported: None,
                core_version: None,
                rule: None,
            },
        }
    }

    pub fn incompatible() -> Self {
        let mut error = Self::new(ProtocolErrorCode::IncompatibleProtocol);
        error.values.supported = Some(vec![PROTOCOL_VERSION]);
        error.values.core_version = Some(CORE_VERSION.to_owned());
        error
    }

    pub fn invalid(rule: impl Into<String>) -> Self {
        let mut error = Self::new(ProtocolErrorCode::InvalidMessage);
        error.values.rule = Some(rule.into());
        error
    }
}

impl Refused {
    pub fn new(id: impl Into<String>, code: RefusalCode, detail: Option<String>) -> Self {
        Self {
            id: id.into(),
            error: RefusalError { code, detail },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejected {
    pub id: Option<String>,
    pub rule: String,
}

impl Rejected {
    fn new(value: &Value, invalid: &Invalid) -> Self {
        Self {
            id: value
                .get("id")
                .and_then(Value::as_str)
                .map(|id| id.chars().take(128).collect()),
            rule: invalid.to_string(),
        }
    }
}

impl From<Rejected> for ServerMessage {
    fn from(rejected: Rejected) -> Self {
        match rejected.id {
            Some(id) => Refused::new(id, RefusalCode::InvalidMessage, Some(rejected.rule)).into(),
            None => ProtocolError::invalid(rejected.rule).into(),
        }
    }
}

pub fn decode_client_message(line: impl AsRef<[u8]>) -> Result<ClientMessage, Rejected> {
    let value = serde_json::from_slice(line.as_ref()).map_err(|_| Rejected {
        id: None,
        rule: "not a JSON object".to_owned(),
    })?;
    typed_client_message(value)
}

pub(crate) fn typed_client_message(value: Value) -> Result<ClientMessage, Rejected> {
    check("ClientMessage", &value).map_err(|invalid| Rejected::new(&value, &invalid))?;
    serde_json::from_value(value).map_err(|_| Rejected {
        id: None,
        rule: "$: unexpected value".to_owned(),
    })
}
