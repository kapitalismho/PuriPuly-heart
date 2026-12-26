use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use log::Level;
use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_messages::request::RequestError;
use puripuly_messages::{Map, to_line};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::log_file::{Log, Trouble};
use crate::redact;
use crate::wall;

const SCHEMA_VERSION: u8 = 1;
const LARGEST_RECORD: usize = 4096;
const SEQUENCE_ROOM: usize = 64;
const MOST_RECORDS: usize = 256;
const MOST_BYTES: usize = 512 * 1024;
const MOST_QUERIED: u64 = 100;
const USUALLY_QUERIED: u64 = 50;
const MOST_CAUSES: usize = 8;
const DEEPEST_CAUSE: usize = 3;
const MOST_FIELDS: usize = 32;
const LONGEST_TOKEN: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Disposition {
    Failed,
    Degraded,
    Recovered,
    Cancelled,
    Superseded,
    Disabled,
    Unknown,
    ActionRequired,
}

#[derive(Clone, Copy, Debug)]
pub struct Circumstances<'a> {
    pub severity: Severity,
    pub disposition: Disposition,
    pub stage: Option<&'a str>,
    pub operation_id: Option<&'a str>,
    pub request_id: Option<&'a str>,
    pub channel: Option<Channel>,
    pub turn_id: Option<&'a str>,
}

impl Default for Circumstances<'_> {
    fn default() -> Self {
        Self {
            severity: Severity::Error,
            disposition: Disposition::Failed,
            stage: None,
            operation_id: None,
            request_id: None,
            channel: None,
            turn_id: None,
        }
    }
}

#[derive(Clone)]
pub struct Diagnostics {
    history: Arc<Mutex<History>>,
    instance_id: Arc<str>,
    retained: Option<mpsc::UnboundedSender<Map>>,
}

#[derive(Default)]
struct History {
    kept: VecDeque<Kept>,
    sequence: u64,
    bytes: usize,
    evicted: u64,
    rejected_fields: u64,
    duplicates: u64,
}

struct Kept {
    sequence: u64,
    id: String,
    operation_id: Option<String>,
    size: usize,
    record: Map,
}

#[derive(Serialize)]
struct Record {
    schema_version: u8,
    diagnostic_id: String,
    instance_id: Option<Arc<str>>,
    occurred_at: String,
    component: String,
    operation: Option<String>,
    stage: Option<String>,
    severity: Severity,
    disposition: Disposition,
    code: String,
    category: &'static str,
    visibility: &'static str,
    content_policy: &'static str,
    cause_id: Option<String>,
    operation_id: Option<String>,
    request_id: Option<String>,
    channel: Option<&'static str>,
    turn_id: Option<String>,
    generation: Option<u64>,
    status_code: Option<u16>,
    retry_after_ms: Option<u64>,
    fields: Map,
    causes: Vec<Cause>,
    causes_truncated: bool,
    file_evidence: &'static str,
    detail: Detail,
    #[serde(skip_serializing_if = "Option::is_none")]
    diagnostic_sequence: Option<u64>,
}

#[derive(Serialize)]
struct Detail {
    state: &'static str,
    rejected_fields: u64,
    truncated: bool,
}

#[derive(Serialize)]
struct Cause {
    component: String,
    operation: Option<String>,
    code: String,
    category: &'static str,
    visibility: &'static str,
    content_policy: &'static str,
    status_code: Option<u16>,
    retry_after_ms: Option<u64>,
    fields: Map,
    diagnostic_id: String,
    occurred_at: String,
    cause_id: Option<String>,
    operation_id: Option<String>,
    request_id: Option<String>,
    channel: Option<&'static str>,
    turn_id: Option<String>,
    generation: Option<u64>,
    rejected_fields: u64,
    detail_truncated: bool,
    causes: Vec<Cause>,
    causes_truncated: bool,
}

impl Diagnostics {
    pub(crate) fn new(instance_id: &str, retained: Option<mpsc::UnboundedSender<Map>>) -> Self {
        Self {
            history: Arc::default(),
            instance_id: instance_id.into(),
            retained,
        }
    }

    fn history(&self) -> MutexGuard<'_, History> {
        self.history
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn keep(&self, mut record: Record) -> (Map, bool) {
        let mut history = self.history();
        if let Some(kept) = history
            .kept
            .iter()
            .find(|kept| kept.id == record.diagnostic_id)
        {
            let known = kept.record.clone();
            history.duplicates += 1;
            return (known, false);
        }
        history.sequence += 1;
        history.rejected_fields += record.detail.rejected_fields;
        record.diagnostic_sequence = Some(history.sequence);
        let kept = object(&record);
        let size = to_line(&kept).len();
        while history.kept.len() >= MOST_RECORDS || history.bytes + size > MOST_BYTES {
            let Some(oldest) = history.kept.pop_front() else {
                break;
            };
            history.bytes -= oldest.size;
            history.evicted += 1;
        }
        history.bytes += size;
        let sequence = history.sequence;
        history.kept.push_back(Kept {
            sequence,
            id: record.diagnostic_id,
            operation_id: record.operation_id,
            size,
            record: kept.clone(),
        });
        if let Some(retained) = &self.retained {
            let _ = retained.send(kept.clone());
        }
        (kept, true)
    }

    pub(crate) fn log_trouble(&self, trouble: Trouble, error: Option<i32>) -> String {
        let (operation, code, category, stage) = match trouble {
            Trouble::Write => (
                "write",
                "log_file_delivery_failed",
                FailureCategory::Persistence,
                "file_delivery",
            ),
            Trouble::Overflow => (
                "enqueue",
                "log_queue_overflow",
                FailureCategory::Internal,
                "queue_overflow",
            ),
        };
        let mut failure = Failure::new("runtime_logging", operation, code, category);
        if let Some(error) = error {
            failure = failure.with("winerror", error);
        }
        let circumstances = Circumstances {
            severity: Severity::Warning,
            disposition: Disposition::Degraded,
            stage: Some(stage),
            ..Circumstances::default()
        };
        let mut record = record(&failure, &circumstances, Some(self.instance_id.clone()));
        record.file_evidence = "unavailable";
        self.keep(record);
        failure.id
    }

    pub fn query(&self, arguments: &Map) -> Result<Map, RequestError> {
        let refuse = || RequestError::new("invalid_arguments", "Control arguments are invalid");
        let mut limit = USUALLY_QUERIED;
        let mut after = None;
        let mut identity = [None; 3];
        for (name, value) in arguments {
            match (name.as_str(), value) {
                ("limit", value) => {
                    limit = value
                        .as_u64()
                        .filter(|limit| (1..=MOST_QUERIED).contains(limit))
                        .ok_or_else(refuse)?;
                }
                ("after", value) => after = Some(value.as_u64().ok_or_else(refuse)?),
                ("operation_id", Value::String(id)) if is_identity(id) => identity[0] = Some(id),
                ("diagnostic_id", Value::String(id)) if is_identity(id) => identity[1] = Some(id),
                ("instance_id", Value::String(id)) if is_instance(id) => identity[2] = Some(id),
                _ => return Err(refuse()),
            }
        }
        let [operation_id, diagnostic_id, instance_id] = identity;
        let history = self.history();
        let from = after.unwrap_or(0);
        let oldest = history
            .kept
            .front()
            .map_or(history.sequence + 1, |kept| kept.sequence);
        let foreign = instance_id.is_some_and(|id| **id != *self.instance_id);
        let invalid = from > history.sequence;
        let mut matched = history
            .kept
            .iter()
            .filter(|_| !foreign && !invalid)
            .filter(|kept| kept.sequence > from)
            .filter(|kept| diagnostic_id.is_none_or(|id| *id == kept.id))
            .filter(|kept| operation_id.is_none() || kept.operation_id.as_ref() == operation_id);
        let selected: Vec<_> = matched.by_ref().take(limit as usize).collect();
        let lookup = if foreign {
            "foreign_instance"
        } else if invalid {
            "invalid_cursor"
        } else if !selected.is_empty() {
            "found"
        } else if after == Some(history.sequence)
            && operation_id.is_none()
            && diagnostic_id.is_none()
        {
            "no_new_records"
        } else {
            "not_retained"
        };
        Ok(object(&json!({
            "schema_version": SCHEMA_VERSION,
            "instance_id": self.instance_id,
            "availability": "retained_current_run",
            "lookup": lookup,
            "records": selected.iter().map(|kept| &kept.record).collect::<Vec<_>>(),
            "oldest_sequence": oldest,
            "latest_sequence": history.sequence,
            "next_after": selected.last().map_or(from, |kept| kept.sequence),
            "gap": foreign || invalid || from + 1 < oldest,
            "evicted_records": history.evicted,
            "truncated": matched.next().is_some(),
            "retention": {
                "max_records": MOST_RECORDS,
                "max_bytes": MOST_BYTES,
                "record_max_bytes": LARGEST_RECORD,
                "query_max_records": MOST_QUERIED,
                "durable": false,
                "restart_resets_history": true,
            },
        })))
    }

    fn health(&self) -> Value {
        let history = self.history();
        json!({
            "availability": "retained_current_run",
            "retained_records": history.kept.len(),
            "retained_bytes": history.bytes,
            "evicted_records": history.evicted,
            "rejected_fields": history.rejected_fields,
            "rejected_records": 0,
            "duplicate_projections": history.duplicates,
            "subscriber_delivery_failures": 0,
            "file_projection_failures": 0,
            "durable": false,
            "restart_resets_history": true,
            "subscriber_dispatch_pending": 0,
            "subscriber_dispatch_capacity": MOST_RECORDS,
        })
    }
}

#[derive(Clone)]
pub struct Failures {
    diagnostics: Diagnostics,
    log: Log,
}

impl Failures {
    pub(crate) fn new(diagnostics: Diagnostics, log: Log) -> Self {
        Self { diagnostics, log }
    }

    pub fn report(&self, failure: &Failure) -> Map {
        self.report_as(failure, &Circumstances::default())
    }

    pub fn report_as(&self, failure: &Failure, circumstances: &Circumstances<'_>) -> Map {
        let record = record(
            failure,
            circumstances,
            Some(self.diagnostics.instance_id.clone()),
        );
        let summary = format!(
            "[Failure] {}: {} ({}).",
            record.component,
            record.code,
            json!(record.disposition).as_str().unwrap_or_default()
        );
        let (record, fresh) = self.diagnostics.keep(record);
        if fresh {
            let level = match circumstances.severity {
                Severity::Info => Level::Info,
                Severity::Warning => Level::Warn,
                Severity::Error => Level::Error,
            };
            self.log.failure(level, &to_line(&record), summary);
        }
        record
    }

    pub fn history(&self, arguments: &Map) -> Result<Map, RequestError> {
        self.diagnostics.query(arguments)
    }

    pub fn health(&self) -> Map {
        Map::from_iter([
            ("schema_version".to_owned(), SCHEMA_VERSION.into()),
            (
                "instance_id".to_owned(),
                json!(self.diagnostics.instance_id),
            ),
            ("history".to_owned(), self.diagnostics.health()),
            ("file".to_owned(), self.log.health()),
        ])
    }
}

pub fn failure_json(failure: &Failure) -> Map {
    let circumstances = Circumstances {
        disposition: Disposition::Unknown,
        ..Circumstances::default()
    };
    object(&record(failure, &circumstances, None).into_cause())
}

fn object(value: &impl Serialize) -> Map {
    match json!(value) {
        Value::Object(object) => object,
        _ => unreachable!("the value is a struct"),
    }
}

fn record(
    failure: &Failure,
    circumstances: &Circumstances<'_>,
    instance_id: Option<Arc<str>>,
) -> Record {
    let mut remaining = MOST_CAUSES;
    let mut cause = cause(failure, &wall::utc_iso(), 0, &mut remaining);
    let mut identity = |id: Option<&str>| match id {
        Some(id) if !is_identity(id) => {
            cause.rejected_fields += 1;
            None
        }
        id => id.map(str::to_owned),
    };
    let operation_id = identity(circumstances.operation_id);
    let request_id = identity(circumstances.request_id);
    let turn_id = identity(circumstances.turn_id);
    let stage = circumstances.stage.or_else(|| {
        ["stage", "phase"]
            .iter()
            .find_map(|name| cause.fields.get(*name).and_then(Value::as_str))
    });
    let stage = stage.filter(|stage| is_token(stage)).map(str::to_owned);
    let informative = cause.fields.values().any(|value| !value.is_null())
        || !cause.causes.is_empty()
        || cause.status_code.is_some();
    let state = if cause.detail_truncated {
        "truncated"
    } else if cause.rejected_fields > 0 {
        "rejected"
    } else if informative {
        "available"
    } else {
        "unavailable"
    };
    let mut record = Record {
        schema_version: SCHEMA_VERSION,
        diagnostic_id: cause.diagnostic_id,
        instance_id,
        occurred_at: cause.occurred_at,
        component: cause.component,
        operation: cause.operation,
        stage,
        severity: circumstances.severity,
        disposition: circumstances.disposition,
        code: cause.code,
        category: cause.category,
        visibility: cause.visibility,
        content_policy: cause.content_policy,
        cause_id: None,
        operation_id,
        request_id,
        channel: circumstances.channel.map(Channel::as_str),
        turn_id,
        generation: None,
        status_code: cause.status_code,
        retry_after_ms: cause.retry_after_ms,
        fields: cause.fields,
        causes: cause.causes,
        causes_truncated: cause.causes_truncated,
        file_evidence: "unknown",
        detail: Detail {
            state,
            rejected_fields: cause.rejected_fields,
            truncated: cause.detail_truncated,
        },
        diagnostic_sequence: None,
    };
    record.fit();
    record
}

fn cause(failure: &Failure, at: &str, depth: usize, remaining: &mut usize) -> Cause {
    let mut rejected = 0;
    let mut token = |text: &str| {
        let safe = is_token(text);
        rejected += u64::from(!safe);
        safe.then(|| text.to_owned())
    };
    let component = token(&failure.component).unwrap_or_else(|| "unclassified".to_owned());
    let operation = token(&failure.operation);
    let code = token(&failure.code).unwrap_or_else(|| "unclassified_failure".to_owned());
    let mut fields = Map::new();
    rejected += failure.fields.len().saturating_sub(MOST_FIELDS) as u64;
    for (name, value) in failure.fields.iter().take(MOST_FIELDS) {
        let safe = match value {
            Value::Null | Value::Bool(_) | Value::Number(_) => true,
            Value::String(text) => {
                let line = format!("{name}={text}");
                is_token(text) && redact::secrets(&line) == line
            }
            Value::Array(_) | Value::Object(_) => false,
        };
        if safe && is_token(name) {
            fields.insert(name.clone(), value.clone());
        } else {
            rejected += 1;
        }
    }
    let mut causes = Vec::new();
    let mut truncated = false;
    for child in &failure.causes {
        if depth >= DEEPEST_CAUSE || *remaining == 0 {
            truncated = true;
            break;
        }
        *remaining -= 1;
        causes.push(cause(child, at, depth + 1, remaining));
    }
    let detail_truncated = truncated || causes.iter().any(|cause| cause.detail_truncated);
    let id_known = is_identity(&failure.id);
    Cause {
        component,
        operation,
        code,
        category: category(failure.category),
        visibility: "basic",
        content_policy: "metadata_only",
        status_code: failure.status.filter(|status| (100..=599).contains(status)),
        retry_after_ms: failure.retry_after_ms,
        fields,
        diagnostic_id: if id_known {
            failure.id.clone()
        } else {
            Uuid::new_v4().simple().to_string()
        },
        occurred_at: at.to_owned(),
        cause_id: None,
        operation_id: None,
        request_id: None,
        channel: None,
        turn_id: None,
        generation: None,
        rejected_fields: rejected + u64::from(!id_known),
        detail_truncated,
        causes,
        causes_truncated: truncated,
    }
}

impl Record {
    fn fit(&mut self) {
        while json!(self).to_string().len() + SEQUENCE_ROOM > LARGEST_RECORD {
            let shortened = drop_cause(&mut self.causes, &mut self.causes_truncated)
                || drop_field(&mut self.fields, &mut self.causes)
                || self.causes.pop().is_some_and(|_| {
                    self.causes_truncated = true;
                    true
                });
            if !shortened {
                break;
            }
            self.detail.state = "truncated";
            self.detail.truncated = true;
        }
    }

    fn into_cause(self) -> Cause {
        Cause {
            component: self.component,
            operation: self.operation,
            code: self.code,
            category: self.category,
            visibility: self.visibility,
            content_policy: self.content_policy,
            status_code: self.status_code,
            retry_after_ms: self.retry_after_ms,
            fields: self.fields,
            diagnostic_id: self.diagnostic_id,
            occurred_at: self.occurred_at,
            cause_id: self.cause_id,
            operation_id: self.operation_id,
            request_id: self.request_id,
            channel: self.channel,
            turn_id: self.turn_id,
            generation: self.generation,
            rejected_fields: self.detail.rejected_fields,
            detail_truncated: self.detail.truncated,
            causes: self.causes,
            causes_truncated: self.causes_truncated,
        }
    }
}

fn drop_cause(causes: &mut Vec<Cause>, truncated: &mut bool) -> bool {
    for cause in causes.iter_mut().rev() {
        if drop_cause(&mut cause.causes, &mut cause.causes_truncated) {
            cause.detail_truncated = true;
            return true;
        }
    }
    if causes.len() > 1 {
        causes.pop();
        *truncated = true;
        return true;
    }
    false
}

fn drop_field(fields: &mut Map, causes: &mut [Cause]) -> bool {
    for cause in causes.iter_mut().rev() {
        if drop_field(&mut cause.fields, &mut cause.causes) {
            cause.detail_truncated = true;
            return true;
        }
    }
    let last = fields.keys().next_back().cloned();
    last.is_some_and(|name| fields.shift_remove(&name).is_some())
}

fn category(category: FailureCategory) -> &'static str {
    match category {
        FailureCategory::Authentication | FailureCategory::Authorization => "auth",
        FailureCategory::Connectivity => "network",
        FailureCategory::Timeout => "timeout",
        FailureCategory::Quota => "quota",
        FailureCategory::RateLimit => "rate_limit",
        FailureCategory::Provider => "invalid_response",
        FailureCategory::Unavailable => "service_unavailable",
        FailureCategory::Persistence => "transaction",
        FailureCategory::Configuration
        | FailureCategory::Internal
        | FailureCategory::InvalidInput => "lifecycle",
        FailureCategory::Unknown => "unknown",
    }
}

fn is_token(text: &str) -> bool {
    (1..=LONGEST_TOKEN).contains(&text.len())
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.:-/+".contains(&byte))
}

fn is_instance(text: &str) -> bool {
    (1..=64).contains(&text.len())
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
}

fn is_identity(text: &str) -> bool {
    let hex = |text: &str| text.bytes().all(|byte| byte.is_ascii_hexdigit());
    let plain = |text: &str| {
        ((8..=64).contains(&text.len()) && hex(text))
            || (text.len() == 36
                && text.split('-').map(str::len).eq([8, 4, 4, 4, 12])
                && text.split('-').all(hex))
    };
    if plain(text) {
        return true;
    }
    text.match_indices('-').any(|(at, _)| {
        let (prefix, rest) = (&text[..at], &text[at + 1..]);
        (1..=32).contains(&prefix.len())
            && prefix.starts_with(|first: char| first.is_ascii_lowercase())
            && prefix.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_-".contains(&byte)
            })
            && plain(rest)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostics() -> Diagnostics {
        Diagnostics::new("here", None)
    }

    fn keep(diagnostics: &Diagnostics, failure: &Failure, circumstances: &Circumstances<'_>) {
        diagnostics.keep(record(
            failure,
            circumstances,
            Some(diagnostics.instance_id.clone()),
        ));
    }

    fn failure() -> Failure {
        Failure::new("osc", "send", "send_failed", FailureCategory::Connectivity)
    }

    #[test]
    fn text_and_secrets_never_reach_a_record() {
        let failure = failure()
            .with("spoken", "안녕하세요")
            .with("sentence", "good morning")
            .with("key", "sk-abcdefghijkl")
            .with("refreshToken", "runtime-refresh")
            .with("detail", "D:/Users/alice/captions.exe")
            .with("nested", json!({"text": "hello"}))
            .with("port", 9000)
            .because(Failure::new(
                "os",
                "good morning",
                "10054",
                FailureCategory::Unknown,
            ));
        let text = json!(record(&failure, &Circumstances::default(), None)).to_string();
        for private in ["안녕", "morning", "sk-", "refresh", "alice", "hello"] {
            assert!(!text.contains(private), "{private} in {text}");
        }
        let record: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(record["fields"], json!({"port": 9000}));
        assert_eq!(record["detail"]["rejected_fields"], 6);
        assert_eq!(record["causes"][0]["rejected_fields"], 1);
        assert_eq!(record["category"], "network");
    }

    #[test]
    fn a_large_failure_is_shortened_from_the_end() {
        let mut large = failure();
        for number in 0..40 {
            large = large.with(&format!("field_{number:02}"), "x".repeat(90));
        }
        let record = record(&large.because(failure()), &Circumstances::default(), None);
        let value = json!(record);
        assert!(value.to_string().len() <= LARGEST_RECORD);
        assert_eq!(value["detail"]["state"], "truncated");
        assert!(value["fields"].get("field_00").is_some());
        assert_eq!(value["causes"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn history_answers_by_identity_and_cursor() {
        let diagnostics = diagnostics();
        let first = failure();
        let operation = "0123456789abcdef";
        let circumstances = Circumstances {
            operation_id: Some(operation),
            ..Circumstances::default()
        };
        keep(&diagnostics, &first, &circumstances);
        keep(&diagnostics, &first, &circumstances);
        for _ in 0..300 {
            keep(&diagnostics, &failure(), &Circumstances::default());
        }
        let ask = |arguments: Value| {
            let Value::Object(arguments) = arguments else {
                panic!("an object")
            };
            diagnostics.query(&arguments).map(Value::from)
        };
        let page = ask(json!({"after": 301, "limit": 1})).unwrap();
        assert_eq!(
            (&page["lookup"], &page["gap"]),
            (&json!("no_new_records"), &json!(false))
        );
        let page = ask(json!({"limit": 2})).unwrap();
        assert_eq!(
            (
                &page["records"][0]["diagnostic_sequence"],
                &page["next_after"],
                &page["truncated"]
            ),
            (&json!(46), &json!(47), &json!(true))
        );
        assert_eq!(
            (&page["gap"], &page["evicted_records"]),
            (&json!(true), &json!(45))
        );
        assert_eq!(
            ask(json!({"operation_id": operation})).unwrap()["lookup"],
            "not_retained"
        );
        assert_eq!(
            ask(json!({"instance_id": "there"})).unwrap()["lookup"],
            "foreign_instance"
        );
        assert_eq!(
            ask(json!({"after": 999})).unwrap()["lookup"],
            "invalid_cursor"
        );
        for wrong in [
            json!({"limit": 0}),
            json!({"operation_id": "x"}),
            json!({"other": 1}),
        ] {
            assert_eq!(ask(wrong).unwrap_err().code, "invalid_arguments");
        }
        assert_eq!(diagnostics.health()["duplicate_projections"], 1);
    }
}
