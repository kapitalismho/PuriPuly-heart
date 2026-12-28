use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use puripuly_messages::{Message, Verification};
use puripuly_settings::{OverlayTarget, Settings};
use puripuly_view::{
    CaptionsLifecycle, CaptionsStatus, Devices, Evidence, Extension, ExtensionSecret, Gpu,
    KeyCheck, Keys, LOCAL_MODELS, LoopbackName, LoopbackTarget, ManagedKey, ManagedKeys,
    Microphone, ModelAsset, ModelPurpose, ModelState, ModelStatus, SignedIn, Stored,
};
use serde::Serialize;
use serde_json::{Map, Value, json};

const READING: ModelAsset = ModelAsset {
    id: "unidic-lite-1.0.8",
    name: "UniDic-lite 1.0.8",
    description: "unidic_lite",
    purpose: ModelPurpose::Reading,
    size_bytes: 47_356_746,
    importable: false,
    required_files: &[],
};

pub struct Values {
    base: Value,
    pub document: Value,
}

impl Values {
    pub fn open(name: &str) -> Self {
        Self {
            base: read("base"),
            document: read(name),
        }
    }

    pub fn list(&self, name: &str) -> &[Value] {
        self.document[name].as_array().unwrap()
    }

    pub fn base_values(&self) -> Map<String, Value> {
        self.base["values"].as_object().unwrap().clone()
    }

    pub fn document_of(&self, case: &Value) -> Value {
        let mut document = self.base["settings"].clone();
        if case["checked"] == true {
            patch(&mut document, &self.base["checks"]);
        }
        patch(&mut document, &case["settings"]);
        document
    }

    pub fn settings(&self, case: &Value) -> Settings {
        load(&self.document_of(case))
    }
}

fn read(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/view")
        .join(format!("{name}.json"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn load(document: &Value) -> Settings {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let place = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("puripuly-view-{}-{place}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    let file = path.join("settings.json");
    std::fs::write(&file, document.to_string()).unwrap();
    let loaded = puripuly_settings::load(&file);
    std::fs::remove_dir_all(&path).unwrap();
    loaded.unwrap_or_else(|error| panic!("{error:?}")).settings
}

pub fn patch(document: &mut Value, changes: &Value) {
    for (path, value) in changes.as_object().unwrap() {
        let mut held = &mut *document;
        for name in path.split('/') {
            held = held
                .as_object_mut()
                .unwrap()
                .entry(name)
                .or_insert(Value::Null);
        }
        *held = value.clone();
    }
}

pub fn stored(settings: &Settings) -> Value {
    json!({ "intent": settings.intent, "state": settings.state })
}

pub fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

pub fn flag(value: &Value, name: &str) -> bool {
    value[name].as_bool().unwrap()
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn names(value: &Value) -> Vec<String> {
    items(value).iter().filter_map(text).collect()
}

fn gpus(value: &Value) -> Option<Vec<Gpu>> {
    let gpu = |found: &Value| Gpu {
        id: text(&found["id"]).unwrap(),
        name: text(&found["name"]).unwrap(),
        backend: text(&found["backend"]).unwrap(),
    };
    value
        .as_array()
        .map(|found| found.iter().map(gpu).collect())
}

pub fn devices(value: &Value) -> Devices {
    let microphone = |found: &Value| Microphone {
        name: text(&found["name"]).unwrap(),
        host_api: text(&found["host_api"]).unwrap(),
    };
    let loopback = |found: &Value| LoopbackTarget {
        value: text(&found["value"]).unwrap(),
        name: match text(&found["message"]) {
            Some(id) => LoopbackName::Known(id.leak()),
            None => LoopbackName::Plain(text(&found["name"]).unwrap()),
        },
        selectable: flag(found, "selectable"),
        count: found["count"].as_u64().map(|count| count as u32),
    };
    Devices {
        host_apis: names(&value["host_apis"]),
        microphones: items(&value["microphones"])
            .iter()
            .map(microphone)
            .collect(),
        loopback: items(&value["loopback"]).iter().map(loopback).collect(),
        recognition_gpus: gpus(&value["recognition_gpus"]),
        translation_gpus: gpus(&value["translation_gpus"]),
    }
}

pub fn models(statuses: &Value, unknown: ModelStatus) -> Vec<ModelState> {
    LOCAL_MODELS
        .into_iter()
        .filter(|asset| !asset.id.starts_with("tinyasr-"))
        .chain([READING])
        .map(|asset| ModelState {
            asset,
            status: match statuses[asset.id].as_str() {
                None => unknown,
                Some("unchecked") => ModelStatus::Unchecked,
                Some("missing") => ModelStatus::Missing,
                Some("invalid") => ModelStatus::Invalid,
                Some("installed") => ModelStatus::Installed,
                Some("downloading") => ModelStatus::Downloading,
                Some("importing") => ModelStatus::Importing,
                Some("deleting") => ModelStatus::Deleting,
                Some(other) => panic!("{other}"),
            },
            progress_percent: None,
            failure: None,
        })
        .collect()
}

pub fn evidence(value: &Value) -> Evidence {
    let stored = value["keys"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, found)| {
            let present = found == "present";
            (
                name.clone(),
                if present {
                    Stored::Present
                } else {
                    Stored::Unreadable
                },
            )
        });
    let refused = |name| {
        (
            name,
            KeyCheck {
                state: Verification::Failed,
                message: None,
            },
        )
    };
    let managed = |name: &str| match value["managed"][name].as_str() {
        Some("ready") => ManagedKey::Ready,
        Some("conflict") => ManagedKey::Conflict,
        Some("unreadable") => ManagedKey::Unreadable,
        _ => ManagedKey::Missing,
    };
    let secret = |found: &Value| ExtensionSecret {
        key: text(&found["key"]).unwrap(),
        label: text(&found["label"]).unwrap(),
    };
    let extension = |found: &Value| Extension {
        id: text(&found["id"]).unwrap(),
        name: text(&found["name"]).unwrap(),
        description: text(&found["description"]),
        fingerprint: text(&found["fingerprint"]).unwrap(),
        secrets: items(&found["secrets"]).iter().map(secret).collect(),
    };
    let accounts = names(&value["accounts"]);
    let signed_in = |name: &str| accounts.iter().any(|account| account == name);
    Evidence {
        devices: devices(&value["devices"]),
        keys: Keys {
            stored: stored.collect(),
            environment: names(&value["environment"]).into_iter().collect(),
            checks: names(&value["rejected"]).into_iter().map(refused).collect(),
            replacing: BTreeSet::new(),
        },
        managed: ManagedKeys {
            discord: managed("discord"),
            qq: managed("qq"),
        },
        accounts: SignedIn {
            chatgpt: (value["keys"]["chatgpt_refresh_token"] != "unreadable")
                .then(|| signed_in("chatgpt")),
            managed: signed_in("managed"),
        },
        models: models(&value["models"], ModelStatus::Unchecked),
        extensions: match value.get("extensions") {
            Some(Value::Null) => None,
            found => Some(found.map_or(&[][..], items).iter().map(extension).collect()),
        },
    }
}

pub fn checks(value: &Value) -> BTreeMap<String, KeyCheck> {
    let check = |(name, found): (&String, &Value)| {
        let state = serde_json::from_value(found["state"].clone()).unwrap();
        (
            name.clone(),
            KeyCheck {
                state,
                message: text(&found["message"]).map(Message::new),
            },
        )
    };
    value.as_object().unwrap().iter().map(check).collect()
}

pub fn captions(value: &Value) -> CaptionsStatus {
    CaptionsStatus {
        wanted: flag(value, "wanted"),
        lifecycle: match value["lifecycle"].as_str().unwrap() {
            "off" => CaptionsLifecycle::Off,
            "starting" => CaptionsLifecycle::Starting,
            "recovering" => CaptionsLifecycle::Recovering,
            "connected" => CaptionsLifecycle::Connected,
            "stopping" => CaptionsLifecycle::Stopping,
            "failed" => CaptionsLifecycle::Failed,
            other => panic!("{other}"),
        },
        failure: text(&value["failure"]),
        activation_pending: flag(value, "activation_pending"),
        running: flag(value, "running"),
        presented: flag(value, "presented"),
        target: value["target"].as_str().map(OverlayTarget::from),
        desktop_visible: flag(value, "desktop_visible"),
        locked: flag(value, "locked"),
    }
}

#[derive(Default)]
pub struct Differences(Vec<String>);

impl Differences {
    pub fn compare(&mut self, name: &str, actual: impl Serialize, expected: &Value) {
        self.walk(name, &serde_json::to_value(actual).unwrap(), expected);
    }

    fn walk(&mut self, path: &str, actual: &Value, expected: &Value) {
        match (actual, expected) {
            (Value::Object(actual), Value::Object(expected)) => {
                for (name, value) in expected {
                    self.walk(
                        &format!("{path}/{name}"),
                        actual.get(name).unwrap_or(&json!("ABSENT")),
                        value,
                    );
                }
                for (name, value) in actual
                    .iter()
                    .filter(|(name, _)| !expected.contains_key(*name))
                {
                    self.0
                        .push(format!("{path}/{name}: {value} is not expected"));
                }
            }
            (Value::Array(actual), Value::Array(expected)) if actual.len() == expected.len() => {
                for (place, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    self.walk(&format!("{path}/{place}"), actual, expected);
                }
            }
            _ if puripuly_settings::same(actual, expected) => {}
            _ => self
                .0
                .push(format!("{path}: {actual} instead of {expected}")),
        }
    }

    pub fn finish(self) {
        let count = self.0.len();
        assert!(
            count == 0,
            "{count} differences\n{}",
            self.0[..count.min(40)].join("\n")
        );
    }
}
