use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use puripuly_base::{Failure, FailureCategory};
use puripuly_catalog::{Base, Offered, settings_choices};
use puripuly_messages::request::{Method, RequestError, Subscription};
use puripuly_messages::{Map, Message};
use puripuly_puri::{App, Checked, Done};
use puripuly_secrets::Secret;
use puripuly_settings::Settings;
use puripuly_view::{Devices, LoopbackName, LoopbackTarget, Microphone, known, render};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::lines::say;

const MOST_FOLLOWED: usize = 256;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    Result(Map),
    Refused(String),
}

#[derive(Default)]
struct Scene {
    locale: String,
    log: String,
    asked: u64,
    waiting: HashMap<u64, oneshot::Sender<Answer>>,
    follower: Option<mpsc::Sender<Map>>,
}

#[derive(Default)]
pub struct Stage(Mutex<Scene>);

#[derive(Deserialize)]
struct Offer {
    revision: u64,
    settings: Map,
    devices: Heard,
}

#[derive(Deserialize)]
struct Heard {
    host_apis: Vec<String>,
    microphones: Vec<Named>,
    loopback_outputs: Vec<String>,
}

#[derive(Deserialize)]
struct Named {
    name: String,
    host_api: String,
}

impl Stage {
    pub fn set(&self, locale: &str, log: String) {
        let mut scene = self.scene();
        scene.locale = locale.to_owned();
        scene.log = log;
    }

    pub fn answer(&self, id: u64, answer: Answer) {
        if let Some(waiting) = self.scene().waiting.remove(&id) {
            let _ = waiting.send(answer);
        }
    }

    pub fn happen(&self, event: Map) {
        if let Some(follower) = &self.scene().follower {
            let _ = follower.try_send(event);
        }
    }

    fn scene(&self) -> MutexGuard<'_, Scene> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn ask(&self, mut line: Value) -> Result<Map, RequestError> {
        let (told, answer) = oneshot::channel();
        {
            let mut scene = self.scene();
            scene.asked += 1;
            let id = scene.asked;
            scene.waiting.insert(id, told);
            line["event"] = "request".into();
            line["id"] = id.into();
        }
        say(line);
        match answer.await {
            Ok(Answer::Result(result)) => Ok(result),
            Ok(Answer::Refused(code)) => Err(RequestError::new(code, "The pretended app refused")),
            Err(_) => Err(RequestError::new(
                "unavailable",
                "The pretended app is gone",
            )),
        }
    }
}

impl App for Stage {
    async fn request(&self, method: Method) -> Result<Map, RequestError> {
        let line = match &method {
            Method::Query { name, values } => {
                json!({ "ask": "query", "name": name, "values": values })
            }
            Method::Submit {
                name,
                values,
                request_id,
                expected_revision,
            } => json!({
                "ask": "submit",
                "name": name,
                "values": values,
                "request_id": request_id,
                "expected_revision": expected_revision,
            }),
            Method::Wait { operation_id, .. } => {
                json!({ "ask": "wait", "operation_id": operation_id })
            }
            method => {
                let unknown = RequestError::new("unsupported", method.name());
                return Err(unknown);
            }
        };
        let answer = self.ask(line).await?;
        match &method {
            Method::Query { name, .. } if name == "settings.choices" => {
                choices(answer).ok_or_else(|| {
                    RequestError::new("invalid_settings", "The pretended settings are wrong")
                })
            }
            _ => Ok(answer),
        }
    }

    async fn follow(&self, _: Subscription) -> Result<mpsc::Receiver<Map>, RequestError> {
        let (follower, followed) = mpsc::channel(MOST_FOLLOWED);
        self.scene().follower = Some(follower);
        Ok(followed)
    }

    fn text(&self, message: &Message) -> Option<String> {
        known(&message.id).then(|| render(&self.scene().locale, message))
    }

    fn open_settings(&self, section: &str, provider: Option<&str>) -> bool {
        say(json!({ "event": "settings_opened", "section": section, "provider": provider }));
        true
    }

    async fn enter_key(&self, credential: &str, _: Secret) -> Checked {
        let asked = self.ask(json!({ "ask": "check_key", "credential": credential }));
        let answer = asked.await.ok();
        let code = answer.as_ref().map(|answer| answer.get("code"));
        match code {
            Some(None | Some(Value::Null)) => Checked::Verified,
            code => checked(Some(
                code.flatten()
                    .and_then(Value::as_str)
                    .unwrap_or("verification_failed")
                    .to_owned(),
            )),
        }
    }

    async fn talk(&self, _: bool) -> Done {
        Done::applied()
    }

    async fn log(&self) -> Option<Vec<u8>> {
        Some(self.scene().log.clone().into_bytes())
    }
}

pub fn checked(code: Option<String>) -> Checked {
    let Some(code) = code else {
        return Checked::Verified;
    };
    let category = FailureCategory::Authentication;
    let failure = Failure::new("provider_verification", "verify", &code, category);
    Checked::Failed {
        message: None,
        failure: Some(Box::new(failure)),
    }
}

fn choices(answer: Map) -> Option<Map> {
    let offer: Offer = serde_json::from_value(answer.into()).ok()?;
    let settings = Settings::from_json(&offer.settings).ok()?;
    let microphones = offer.devices.microphones.into_iter();
    let outputs = offer.devices.loopback_outputs.into_iter();
    let devices = Devices {
        host_apis: offer.devices.host_apis,
        microphones: microphones
            .map(|found| Microphone {
                name: found.name,
                host_api: found.host_api,
            })
            .collect(),
        loopback: outputs
            .map(|name| LoopbackTarget {
                value: name.clone(),
                name: LoopbackName::Plain(name),
                selectable: true,
                count: None,
            })
            .collect(),
        ..Devices::default()
    };
    let base = Base {
        instance: "rehearsal",
        revision: offer.revision,
    };
    let offered = Offered {
        devices: Some(&devices),
        ..Offered::default()
    };
    match settings_choices(base, &settings, offered) {
        Value::Object(choices) => Some(choices),
        _ => None,
    }
}
