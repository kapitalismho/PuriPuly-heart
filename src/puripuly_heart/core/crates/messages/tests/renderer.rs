use std::fs;
use std::path::Path;

use puripuly_messages::renderer::{FromRenderer, ToRenderer};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

fn unchanged<T: Serialize + DeserializeOwned>(kind: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/messages/renderer.json");
    let lines: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    for line in lines[kind].as_array().unwrap() {
        let message: T = serde_json::from_value(line.clone()).unwrap();
        assert_eq!(serde_json::to_value(&message).unwrap(), *line);
    }
}

#[test]
fn lines_to_a_renderer_keep_their_form() {
    unchanged::<ToRenderer>("to_renderer");
}

#[test]
fn lines_from_a_renderer_keep_their_form() {
    unchanged::<FromRenderer>("from_renderer");
}
