use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{LazyLock, Mutex};

use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{Map, Message};
use puripuly_secrets::Secret;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::app::{App, Checked, Done};

pub static TEXTS: LazyLock<BTreeSet<String>> = LazyLock::new(|| {
    let texts = include_str!("../../../../../../src/puripuly_heart/data/i18n/en.json");
    let texts: BTreeMap<String, Value> = serde_json::from_str(texts).unwrap();
    texts.into_keys().collect()
});

pub static WORLD: LazyLock<Value> = LazyLock::new(|| {
    let world = include_str!("../../../../../../protocol/values/puri/world.json");
    serde_json::from_str(world).unwrap()
});

#[derive(Default)]
pub struct World {
    pub answers: Value,
    pub receipts: VecDeque<Value>,
    pub submitted: Vec<Value>,
    pub operations: Map,
    pub verified: bool,
}

pub struct StandIn(pub Mutex<World>);

pub fn known(message: &Message) -> Option<String> {
    let name = TEXTS.get(&message.id)?;
    match message.values.get("ticket") {
        Some(puripuly_messages::Value::Text(ticket)) => Some(format!("«{name}» {ticket}")),
        _ => Some(format!("«{name}»")),
    }
}

pub fn merge(target: &mut Value, patch: &Value) {
    match (target, patch) {
        (Value::Object(target), Value::Object(patch)) => {
            for (name, given) in patch {
                merge(target.entry(name).or_insert(Value::Null), given);
            }
        }
        (target, patch) => *target = patch.clone(),
    }
}

fn refused() -> RequestError {
    RequestError::new("refused", "Refused")
}

impl StandIn {
    pub fn new() -> Self {
        Self(Mutex::new(World {
            answers: WORLD.clone(),
            verified: true,
            ..World::default()
        }))
    }
}

impl App for StandIn {
    async fn request(&self, method: Method) -> Result<Map, RequestError> {
        let mut world = self.0.lock().unwrap();
        let answer = match method {
            Method::Query { name, .. } => world.answers[&name].clone(),
            Method::Submit {
                name,
                values,
                request_id,
                expected_revision,
            } => {
                world
                    .submitted
                    .push(json!([name, values, expected_revision]));
                let steps = world.receipts.pop_front().unwrap_or_default();
                let mut steps = steps.as_array().cloned().ok_or_else(refused)?;
                for step in &mut steps {
                    step["request_id"] = request_id.as_str().into();
                }
                let id = steps[0]["operation_id"].as_str().unwrap().to_owned();
                world.operations.insert(id, steps.last().unwrap().clone());
                steps[0].clone()
            }
            Method::Wait { operation_id, .. } => {
                let known = world.operations.get(&operation_id);
                known.cloned().ok_or_else(refused)?
            }
            _ => return Err(refused()),
        };
        answer.as_object().cloned().ok_or_else(refused)
    }

    async fn follow(&self, _: Subscription) -> Result<mpsc::Receiver<Map>, RequestError> {
        Err(refused())
    }

    fn text(&self, message: &Message) -> Option<String> {
        known(message)
    }

    fn open_settings(&self, _: &str, _: Option<&str>) -> bool {
        true
    }

    async fn enter_key(&self, _: &str, _: Secret) -> Checked {
        match self.0.lock().unwrap().verified {
            true => Checked::Verified,
            false => Checked::Failed {
                message: Some(Message::new("error.api_key_invalid")),
                failure: None,
            },
        }
    }

    async fn talk(&self, _: bool) -> Done {
        Done::applied()
    }

    async fn log(&self) -> Option<Vec<u8>> {
        Some(b"log".to_vec())
    }
}
