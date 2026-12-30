use std::fs;
use std::path::Path;

use puripuly_network::first_party::{Answer, Evidence};
use puripuly_secrets::{Secret, names};
use puripuly_settings::ManagedConnection;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::Source;
use crate::binding::Binding;
use crate::broker::{Question, read_acknowledgement, read_assertion, read_issue, read_standing};
use crate::hardware;
use crate::machine::{Acknowledged, Goal, Issued, Standing, Trouble};
use crate::owner::{Looked, Refusal, Refused as Outcome, trial};
use crate::refusal::Causes;
use crate::rejection::{Class, Rejection};
use crate::saved::{ack_token_name, binding_name, key_name};
use crate::ticket::Ticket;
use crate::usage::Usage;

fn read<T: DeserializeOwned>(name: &str) -> T {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = folder.join(format!(
        "../../../../../protocol/values/accounts/{name}.json"
    ));
    let text = fs::read_to_string(&path).expect("the exported values");
    serde_json::from_str(&text).expect("the exported values")
}

#[derive(Deserialize)]
struct Given {
    status: u16,
    headers: Map<String, Value>,
    body: String,
    discord: Discord,
    qq: Qq,
    asked: Operation,
    resumed: Operation,
    acknowledged: String,
}

#[derive(Deserialize)]
struct Answers {
    installation_id: String,
    operation_id: String,
    resume_token: String,
    answers: Vec<Given>,
}

#[derive(Deserialize)]
struct Discord {
    rejection: Option<Refused>,
    same_operation: Option<bool>,
    #[serde(default)]
    key: bool,
}

#[derive(Deserialize)]
struct Refused {
    code: String,
    class: String,
    subcode: Option<String>,
    retry_after_ms: Option<u64>,
    before_a_key: bool,
    text: String,
}

#[derive(Deserialize)]
struct Qq {
    key: Option<bool>,
    #[serde(default)]
    before_a_key: bool,
    #[serde(default)]
    unknown: bool,
    retry_after_ms: Option<u64>,
    text: Option<String>,
}

#[derive(Deserialize)]
struct Operation {
    succeeded: bool,
    state: String,
    action: String,
    expired: bool,
    key: bool,
    reference: Option<String>,
    delivery_id: Option<String>,
    before_a_key: bool,
}

impl Answers {
    fn ticket(&self) -> Ticket {
        Ticket {
            operation_id: self.operation_id.clone(),
            installation_id: self.installation_id.clone(),
            token: self.resume_token.clone().into(),
        }
    }
}

impl Given {
    fn answer(&self) -> Answer {
        let headers: HeaderMap = self
            .headers
            .iter()
            .map(|(name, value)| {
                let value = HeaderValue::from_str(value.as_str().expect("a text"));
                let name: HeaderName = name.parse().expect("a header");
                (name, value.expect("a header"))
            })
            .collect();
        let evidence = Evidence::of(&headers, self.body.as_bytes());
        let json = match serde_json::from_str(&self.body) {
            Ok(Value::Object(fields)) if evidence.shape.is_none() => Some(fields),
            _ => None,
        };
        Answer {
            status: self.status,
            headers,
            evidence,
            json,
        }
    }

    fn told(&self) -> String {
        format!("{} {:?} {}", self.status, self.headers, self.body)
    }
}

fn text(source: Source, trouble: Trouble, rejection: Rejection) -> String {
    let causes = Causes {
        request: Some(rejection),
        ..Causes::default()
    };
    let refusal = Refusal::of(Goal::SignIn(source), trouble, causes);
    refusal.message.expect("a text").id
}

#[test]
fn the_broker_is_understood_as_before() {
    let answers: Answers = read("answers");
    let ticket = answers.ticket();
    for given in &answers.answers {
        let told = given.told();
        let (issued, rejection) = read_issue(&given.answer(), &ticket);
        let expected = &given.discord;
        let Some(refused) = &expected.rejection else {
            let becomes = matches!(issued, Issued::Key(_));
            assert_eq!(becomes, expected.key, "{told}");
            assert!(expected.key || issued == Issued::Unusable, "{told}");
            continue;
        };
        let rejection = rejection.unwrap_or_else(|| panic!("accepted: {told}"));
        assert_eq!(rejection.code, refused.code, "{told}");
        assert_eq!(rejection.class.as_str(), refused.class, "{told}");
        assert_eq!(rejection.subcode, refused.subcode, "{told}");
        assert_eq!(rejection.retry_after_ms, refused.retry_after_ms, "{told}");
        if refused.code == "discord_operation_state" {
            let same = expected.same_operation == Some(true);
            assert_eq!(issued == Issued::Failed, same, "{told}");
        } else {
            let settled = matches!(issued, Issued::Refused { .. });
            assert_eq!(settled, refused.before_a_key, "{told}");
            assert_eq!(
                issued == Issued::Lost,
                !settled && rejection.class == Class::Retryable,
                "{told}"
            );
        }
        assert_eq!(
            text(Source::Discord, Trouble::Request, rejection),
            refused.text,
            "{told}"
        );
    }
    for given in &answers.answers {
        let told = given.told();
        let (issued, rejection) = read_assertion(&given.answer(), &ticket);
        let expected = &given.qq;
        if let Some(key) = expected.key {
            assert_eq!(matches!(issued, Issued::Key(_)), key, "{told}");
            continue;
        }
        let rejection = rejection.unwrap_or_else(|| panic!("accepted: {told}"));
        let settled = matches!(issued, Issued::Refused { .. });
        assert_eq!(settled, expected.before_a_key, "{told}");
        assert_eq!(issued == Issued::Lost, expected.unknown, "{told}");
        assert_eq!(rejection.retry_after_ms, expected.retry_after_ms, "{told}");
        let text = text(Source::Qq, Trouble::Request, rejection);
        assert_eq!(Some(text), expected.text, "{told}");
    }
}

fn standing(expected: &Operation) -> Option<Standing> {
    let named = |text: &Option<String>| text.clone().unwrap_or_default();
    Some(match (expected.state.as_str(), expected.action.as_str()) {
        ("UNKNOWN_OPERATION", _) => Standing::Unknown,
        (_, "wait") if expected.before_a_key => Standing::Later,
        _ if expected.before_a_key => return None,
        ("FAILED", _) => Standing::Failed {
            expired: expected.expired,
        },
        (_, "action_required") => Standing::Refused,
        _ if !expected.succeeded => Standing::Unanswered,
        ("ACTIVE", _) => Standing::Active {
            reference: named(&expected.reference),
        },
        ("DELIVERY_PENDING", _) => Standing::Deliverable {
            delivery_id: named(&expected.delivery_id),
            reference: named(&expected.reference),
        },
        (state, "retry_authorized") | (state @ ("AUTHENTICATED" | "ISSUE_READY"), "wait") => {
            Standing::Ready {
                again: state == "RETRY_READY",
            }
        }
        _ => Standing::Waiting,
    })
}

#[test]
fn an_operation_stands_where_it_stood_before() {
    let answers: Answers = read("answers");
    let ticket = answers.ticket();
    for given in &answers.answers {
        for (question, becomes) in [
            (Question::Status, &given.asked),
            (Question::Resume, &given.resumed),
        ] {
            let (stands, _) = read_standing(question, &given.answer(), Source::Discord, &ticket);
            let told = given.told();
            if becomes.key {
                assert!(matches!(stands, Some(Standing::Delivered(_))), "{told}");
                continue;
            }
            let expected = match standing(becomes) {
                Some(Standing::Later) if question == Question::Status => Some(Standing::Unanswered),
                None if question == Question::Status => Some(Standing::Refused),
                expected => expected,
            };
            assert_eq!(stands, expected, "{question:?} {told}");
        }
    }
}

#[test]
fn a_sign_in_that_is_put_off_says_why_and_can_be_resumed() {
    let answers: Answers = read("answers");
    let ticket = answers.ticket();
    let mut told = Vec::new();
    for given in &answers.answers {
        let answer = given.answer();
        let (stands, question) = read_standing(Question::Resume, &answer, Source::Discord, &ticket);
        if stands != Some(Standing::Later) {
            continue;
        }
        let causes = Causes {
            question,
            ..Causes::default()
        };
        let goal = Goal::SignIn(Source::Discord);
        let refusal = Refusal::of(goal, Trouble::Recovering, causes);
        assert_eq!(refusal.refused, Outcome::ActionRequired, "{}", given.told());
        let full = given.body.contains("global_cap_reached");
        let expected = if full {
            "daily_cap"
        } else {
            "recovery_pending"
        };
        let id = refusal.message.expect("a text").id;
        assert_eq!(id, format!("discord_auth.error.{expected}"));
        told.push(full);
    }
    assert!(told.contains(&true) && told.contains(&false));
}

#[test]
fn deliveries_end_as_before() {
    let answers: Answers = read("answers");
    for given in &answers.answers {
        let (acknowledged, _) = read_acknowledgement(&given.answer());
        let named = match acknowledged {
            Acknowledged::Yes => "yes",
            Acknowledged::Later => "later",
            Acknowledged::Void => "void",
        };
        assert_eq!(named, given.acknowledged, "{}", given.told());
    }
}

#[derive(Deserialize)]
struct Bindings {
    whole: Vec<Bound>,
    broken: Vec<String>,
}

#[derive(Deserialize)]
struct Bound {
    source: String,
    installation_id: String,
    operation_id: String,
    delivery_id: String,
    managed_credential_ref: String,
    key: String,
    text: String,
}

#[test]
fn a_binding_is_written_and_read_as_before() {
    let bindings: Bindings = read("bindings");
    for bound in bindings.whole {
        let source = Source::parse(&bound.source).expect("a known account");
        let key = Secret::from(bound.key);
        let binding = Binding::new(
            source,
            &bound.installation_id,
            &bound.operation_id,
            &bound.delivery_id,
            &bound.managed_credential_ref,
            &key,
        );
        let old = Binding::parse(&bound.text).expect("a whole binding");
        assert_eq!(old, binding);
        assert!(old.holds(source, &bound.installation_id, &key));
        assert!(!old.holds(source.other(), &bound.installation_id, &key));
        assert!(!old.holds(source, "another", &key));
        let other = Secret::from("another key".to_owned());
        assert!(!old.holds(source, &bound.installation_id, &other));
        if bound.text.is_ascii() && bound.managed_credential_ref.is_ascii() {
            assert_eq!(binding.text(), bound.text);
        }
    }
    for text in bindings.broken {
        assert_eq!(Binding::parse(&text), None, "{text}");
    }
}

#[derive(Deserialize)]
struct Used {
    data: Value,
    percent: Option<u8>,
    used_up: bool,
}

#[test]
fn the_remaining_percent_is_the_old_one() {
    for used in read::<Vec<Used>>("usages") {
        let payload = serde_json::json!({ "data": used.data });
        let usage = Usage::read(&payload).expect("the data of a key");
        assert_eq!(usage.percent(), used.percent, "{payload}");
        assert_eq!(usage.is_used_up(), used.used_up, "{payload}");
    }
}

#[derive(Deserialize)]
struct Machine {
    salt: String,
    machine: String,
    hash: String,
}

#[test]
fn the_hardware_is_hashed_as_before() {
    for given in read::<Vec<Machine>>("hardware") {
        assert_eq!(hardware::salted(&given.salt, &given.machine), given.hash);
    }
}

#[derive(Deserialize)]
struct Tried {
    pending: Option<String>,
    claims: Vec<puripuly_settings::ClaimSource>,
    selected: Option<String>,
    key: String,
    trial: String,
}

#[test]
fn the_trial_is_told_as_before() {
    for tried in read::<Vec<Tried>>("trials") {
        let pending = |kind: &str| (tried.pending.as_deref() == Some(kind)).then(String::new);
        let saved = ManagedConnection {
            pending_managed_operation_id: pending("operation"),
            pending_delivery_ack_source: pending("acknowledgement"),
            local_managed_claim_sources: tried.claims.clone(),
            ..ManagedConnection::default()
        };
        let selected = tried.selected.as_deref().and_then(Source::parse);
        let looked = match tried.key.as_str() {
            "usable" => Looked::Found,
            "missing" => Looked::Missing,
            _ => Looked::Unreadable,
        };
        let told = format!("{:?}", trial(&saved, selected, looked));
        let expected = tried.trial.replace('_', "");
        assert_eq!(told.to_ascii_lowercase(), expected);
    }
}

#[derive(Deserialize)]
struct SecretNames {
    resume_token: String,
    discord: SourceNames,
    qq: SourceNames,
}

#[derive(Debug, Deserialize, PartialEq)]
struct SourceNames {
    key: String,
    binding: String,
    ack_token: String,
}

#[test]
fn secrets_are_kept_under_the_old_names() {
    let expected: SecretNames = read("names");
    let of = |source| SourceNames {
        key: key_name(source).to_owned(),
        binding: binding_name(source).to_owned(),
        ack_token: ack_token_name(source).to_owned(),
    };
    assert_eq!(of(Source::Discord), expected.discord);
    assert_eq!(of(Source::Qq), expected.qq);
    assert_eq!(
        names::OPENROUTER_MANAGED_RESUME_TOKEN,
        expected.resume_token
    );
}
