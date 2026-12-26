use serde_json::{Map, Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic(pub Map<String, Value>);

impl Diagnostic {
    pub(crate) fn to_json(&self) -> Value {
        self.0.clone().into()
    }

    pub(crate) fn field(&self, name: &str) -> Value {
        self.0.get(name).cloned().unwrap_or_default()
    }
}

pub fn diagnostics_health(mut recorded: Map<String, Value>, events: Value) -> Value {
    recorded.insert("events".into(), events);
    recorded.insert("output".into(), json!({ "availability": "unavailable" }));
    recorded.into()
}
