use std::path::PathBuf;

use puripuly_messages::request::{Opening, OpeningError, Outcome, Response, decode_opening};
use puripuly_messages::{Command, ServerMessage, decode_client_message};
use serde_json::{Value, json};

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../..")
}

fn read(path: &str) -> Value {
    let text = std::fs::read_to_string(repository().join(path)).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn cases(kind: &str) -> Vec<Value> {
    let values = read("protocol/values/messages/refusals.json");
    values[kind].as_array().unwrap().clone()
}

#[test]
fn tracked_schemas_are_the_ones_these_types_describe() {
    assert_eq!(
        read("src/puripuly_heart/data/protocol/client.schema.json"),
        puripuly_messages::schema::document(),
        "run scripts/protocol/generate.py"
    );
    assert_eq!(
        read("protocol/renderer.schema.json"),
        puripuly_messages::schema::renderer_document(),
        "run scripts/protocol/generate.py"
    );
}

#[test]
fn client_messages_are_refused_as_python_refuses_them() {
    for case in cases("client") {
        let line = case["line"].as_str().unwrap();
        let answer = match decode_client_message(line) {
            Ok(_) => Value::Null,
            Err(rejected) => json!(ServerMessage::from(rejected)),
        };
        assert_eq!(answer, case["answer"], "{line:.200}");
    }
}

#[test]
fn commands_are_refused_as_python_refuses_them() {
    for case in cases("commands") {
        let name = case["name"].as_str().unwrap();
        let arguments = case["arguments"].as_object().unwrap().clone();
        let answer = match Command::decode(name, arguments) {
            Ok(command) => {
                assert_eq!(command.name(), name);
                Value::Null
            }
            Err(error) => json!(error),
        };
        assert_eq!(answer, case["answer"], "{name}");
    }
}

#[test]
fn first_lines_are_refused_as_python_refuses_them() {
    for mut case in cases("openings") {
        if let Some(version) = case["answer"].pointer_mut("/values/core_version") {
            *version = env!("CARGO_PKG_VERSION").into();
        }
        let line = case["line"].as_str().unwrap();
        let answer = match decode_opening(line) {
            Ok(Opening::Client(_) | Opening::Request(_)) => panic!("accepted {line:.200}"),
            Err(OpeningError::Client(error)) => json!(ServerMessage::from(error)),
            Err(OpeningError::Request { request_id, error }) => {
                let response = Response {
                    instance_id: "instance".to_owned(),
                    request_id,
                    outcome: Outcome::Error(*error),
                };
                serde_json::from_str(&response.to_line()).unwrap()
            }
        };
        assert_eq!(answer, case["answer"], "{line:.200}");
    }
}

#[test]
fn private_text_stays_out_of_debug_output() {
    let command = r#"{"type":"command","id":"0123456789abcdef","name":"text.submit","arguments":{"text":"hidden"}}"#;
    let hello = r#"{"type":"hello","protocol":2,"client":{"name":"hidden","version":"1"}}"#;
    for line in [command, hello] {
        let shown = format!("{:?}", decode_client_message(line).unwrap());
        assert!(!shown.contains("hidden"), "{shown}");
    }
    let changes = r#"{"prompt.text":"hidden"}"#;
    let changes: puripuly_messages::SettingsChanges = serde_json::from_str(changes).unwrap();
    let shown = format!(
        "{:?} {changes:?}",
        puripuly_messages::ChatEnterKeyArguments {
            card: "card".to_owned(),
            value: "hidden".to_owned(),
        }
    );
    assert!(!shown.contains("hidden"), "{shown}");
}
