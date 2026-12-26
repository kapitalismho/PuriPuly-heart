use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::schema::{Definitions, Described, Object};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub id: String,
    pub values: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Flag(bool),
    Number(serde_json::Number),
    Text(String),
    Message(Message),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Phrase {
    Text(String),
    Message(Message),
}

inline_names! {
    enum NeedKind {
        Credential = "credential",
        Account = "account",
        Model = "model",
        Server = "server",
        Setting = "setting",
        Consent = "consent",
        Extension = "extension",
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Need {
    pub kind: NeedKind,
    pub id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnavailableReason {
    pub message: Message,
    pub text: String,
    pub needs: Option<Need>,
}

impl Message {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            values: BTreeMap::new(),
        }
    }

    pub fn with(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.values.insert(name.into(), value.into());
        self
    }
}

impl Need {
    pub fn new(kind: NeedKind, id: impl Into<String>) -> Self {
        Self {
            kind,
            id: id.into(),
        }
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Flag(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Self::Number(value.into())
    }
}

impl From<String> for Value {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<Message> for Value {
    fn from(value: Message) -> Self {
        Self::Message(value)
    }
}

impl From<Message> for Phrase {
    fn from(value: Message) -> Self {
        Self::Message(value)
    }
}

impl Described for Message {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        definitions.define("Message", |definitions| {
            let mut object = Object::new(Some(
                "A user-facing text by identifier. Values fill its placeholders; a nested message is itself translated first.",
            ));
            object.required("id", String::describe(definitions));
            object.required("values", BTreeMap::<String, Value>::describe(definitions));
            object.finish()
        })
    }
}

impl Described for Value {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        json!({ "anyOf": [
            { "type": "string" },
            { "type": "number" },
            { "type": "boolean" },
            Message::describe(definitions),
        ] })
    }
}

impl Described for Phrase {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        definitions.define("Phrase", |definitions| {
            json!({
                "description": "Text shown as it is, or a message to translate.",
                "anyOf": [{ "type": "string" }, Message::describe(definitions)],
            })
        })
    }
}

impl Described for Need {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        definitions.define("Need", |definitions| {
            let mut object = Object::new(Some("What the person has to provide or change first."));
            object.required("kind", NeedKind::describe(definitions));
            object.required("id", String::describe(definitions));
            object.finish()
        })
    }
}
