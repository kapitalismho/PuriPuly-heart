use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::paths;
use puripuly_network::{HttpClients, Secret};
use puripuly_photo::{
    AccessTokens, Coordinates, Detail, Exchange, Manner, Model, News, NoToken, Picture, Question,
    Service, Tuning, Wording,
};
use puripuly_secrets::{SecretStore, names};
use puripuly_settings::{PhotoCoordinates, Settings};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use crate::{SignIn, Teller};

const OWN_SERVER_KEY: &str = "photo_api_key";

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Provider {
    Gemini,
    Openai,
    Luna,
    Custom,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Thinking {
    Minimal,
    Low,
    Medium,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum Resolution {
    MediaResolutionHigh,
    MediaResolutionUltraHigh,
}

#[derive(Deserialize)]
pub struct Arm {
    arm: String,
    provider: Provider,
    model: Option<String>,
    key_env: Option<String>,
    base_url: Option<String>,
    extra_body: Option<Map<String, Value>>,
    coordinates: Option<String>,
    layout: bool,
    font: bool,
    instructions: Option<String>,
    schema: Option<Value>,
    thinking_level: Option<Thinking>,
    media_resolution: Option<Resolution>,
}

#[derive(Deserialize)]
pub struct Photo {
    arm: String,
    jpeg: Arc<str>,
    size: [u32; 2],
    language: Arc<str>,
}

pub struct Services {
    settings: PathBuf,
    sign_in: SignIn,
    http: HttpClients,
    ready: HashMap<String, (Service, Manner)>,
}

pub fn coordinates<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Coordinates>, D::Error> {
    let Some(name) = Option::<String>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let known = Coordinates::parse(&name);
    known
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom("unknown coordinates"))
}

fn from_environment(name: &str) -> Option<Secret> {
    let key = std::env::var(name).ok()?;
    let key = key.trim();
    (!key.is_empty()).then(|| Secret::new(key))
}

impl Arm {
    fn manner(&mut self) -> Manner {
        let detail = match (self.instructions.take(), self.layout, self.font) {
            (Some(instructions), ..) => Detail::Other(Box::leak(Box::new(Wording {
                instructions,
                schema: self.schema.take(),
            }))),
            (None, true, true) => Detail::LayoutAndFont,
            (None, true, false) => Detail::Layout,
            (None, false, _) => Detail::Plain,
        };
        let tuning = Tuning {
            thinking: self.thinking_level.map(|level| match level {
                Thinking::Minimal => "MINIMAL",
                Thinking::Low => "LOW",
                Thinking::Medium => "MEDIUM",
            }),
            resolution: self.media_resolution.map(|resolution| match resolution {
                Resolution::MediaResolutionHigh => "MEDIA_RESOLUTION_HIGH",
                Resolution::MediaResolutionUltraHigh => "MEDIA_RESOLUTION_ULTRA_HIGH",
            }),
        };
        Manner { detail, tuning }
    }
}

impl Services {
    pub fn new(settings: Option<PathBuf>, sign_in: SignIn) -> Self {
        Self {
            settings: settings.unwrap_or_else(paths::default_settings),
            sign_in,
            http: HttpClients::new(),
            ready: HashMap::new(),
        }
    }

    pub async fn prepare(&mut self, mut arm: Arm) -> Result<Value, &'static str> {
        let manner = arm.manner();
        let settings = self.read_settings()?;
        let location = &settings.intent.secrets;
        let secrets = SecretStore::open(
            &self.settings,
            location.backend.as_str(),
            &location.encrypted_file_path,
        );
        let named = arm.key_env.clone();
        let key = async |name| match &named {
            Some(variable) => from_environment(variable).ok_or("photo_key_missing"),
            None => {
                let key = secrets.usable(name).await;
                key.map_err(|_| "photo_key_unreadable")?
                    .map(|key| Secret::new(key.expose()))
                    .ok_or("photo_key_missing")
            }
        };
        let is = |known: Model| {
            let model = arm.model.as_deref();
            model.is_none_or(|model| model == known.as_str())
        };
        let mut stated = None;
        let (service, model) = match arm.provider {
            Provider::Gemini => {
                let known = [Model::Helium, Model::FlashLite].into_iter();
                let model = known.into_iter().find(|model| is(*model));
                let model = model.ok_or("photo_model_unknown")?;
                let service = Service::Google(key(names::GEMINI).await?, model);
                (service, model.as_str().to_owned())
            }
            Provider::Openai | Provider::Luna if !is(Model::Luna) => {
                return Err("photo_model_unknown");
            }
            Provider::Openai => {
                let service = Service::OpenAi(key(names::OPENAI).await?);
                (service, Model::Luna.as_str().to_owned())
            }
            Provider::Luna => {
                let tokens: Arc<dyn AccessTokens> = (self.sign_in)(secrets, self.http.clone());
                tokens.access().await.map_err(|missing| match missing {
                    NoToken::SignInRequired => "photo_sign_in_required",
                    NoToken::Unavailable => "photo_sign_in_unavailable",
                })?;
                (Service::ChatGpt(tokens), Model::Luna.as_str().to_owned())
            }
            Provider::Custom => {
                let mut own = settings.intent.photo;
                own.model = arm.model.unwrap_or(own.model);
                own.base_url = arm.base_url.unwrap_or(own.base_url);
                own.extra_body = arm.extra_body.unwrap_or(own.extra_body);
                if let Some(coordinates) = &arm.coordinates {
                    own.coordinates = PhotoCoordinates::from(coordinates.as_str());
                }
                let key = secrets.get(OWN_SERVER_KEY).await;
                let key = key.map_err(|_| "photo_key_unreadable")?;
                let key = key.as_ref().map_or("", |key| key.expose());
                let service = Service::own_server(&own, key).ok_or("photo_server_invalid")?;
                let Service::Custom(_, Some(coordinates)) = &service else {
                    return Err("photo_coordinates_unknown");
                };
                stated = Some(coordinates.as_str());
                (service, own.model)
            }
        };
        let ready = json!({
            "event": "ready",
            "arm": arm.arm,
            "model": model,
            "coordinates": stated,
        });
        self.ready.insert(arm.arm, (service, manner));
        Ok(ready)
    }

    fn read_settings(&self) -> Result<Settings, &'static str> {
        const UNREADABLE: &str = "photo_settings_unreadable";
        let text = match std::fs::read(&self.settings) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Settings::default());
            }
            Err(_) => return Err(UNREADABLE),
        };
        let raw = serde_json::from_slice(&text).map_err(|_| UNREADABLE)?;
        Settings::from_json(&raw).map_err(|_| UNREADABLE)
    }

    pub async fn ask(&self, photo: Photo, teller: &Teller) {
        let Some((service, manner)) = self.ready.get(&photo.arm) else {
            return teller.failed("photo_arm_unknown");
        };
        let mut question = Some(Question {
            picture: Arc::new(Picture {
                path: PathBuf::new(),
                jpeg_base64: photo.jpeg,
                size: photo.size,
                scale: 1.0,
                offset: [0, 0],
                preparation_ms: 0.0,
            }),
            language: photo.language,
        });
        let mut exchange = Exchange::open(service.clone(), self.http.clone(), *manner);
        while let Some(news) = exchange.next().await {
            match news {
                News::Opened { took_ms } => {
                    teller.say(json!({ "event": "opened", "took_ms": took_ms }));
                    if let Some(question) = question.take() {
                        exchange.ask(question);
                    }
                }
                News::Learned(_) => {}
                News::Sent(coordinates) => teller.say(json!({
                    "event": "sent",
                    "coordinates": coordinates.map(Coordinates::as_str),
                })),
                News::Text(text) => teller.say(json!({ "event": "text", "text": text })),
                News::Finished { model, usage } => {
                    return teller.say(json!({
                        "event": "finished",
                        "model": model,
                        "usage": usage,
                    }));
                }
                News::Failed(problem) => return teller.failed(problem.code),
            }
        }
        teller.failed("photo_request_failed");
    }
}
