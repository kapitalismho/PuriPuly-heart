use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use puripuly_base::Failure;
use puripuly_network::Secret;
use puripuly_secrets::{SecretStore, names};
use puripuly_settings::{
    Photo, PhotoCoordinates, PhotoFallback, PhotoRoute, inferred_coordinates, photo_endpoint,
    validate_photo_extra_body,
};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::coordinates::Coordinates;
use crate::machine::Plan;
use crate::service::custom::Server;
use crate::wire::Written;

const OWN_SERVER_KEY: &str = "photo_api_key";

#[derive(Clone)]
pub(crate) enum Way {
    Managed,
    ChatGpt,
    OpenAi(Secret),
    Gemini { key: Secret, managed_fallback: bool },
    Custom(Arc<Server>),
}

impl Way {
    pub(crate) fn plan(&self) -> Plan {
        match self {
            Self::Managed => Plan::Managed,
            Self::ChatGpt => Plan::ChatGpt,
            Self::OpenAi(_) => Plan::OpenAi,
            Self::Custom(_) => Plan::Custom,
            Self::Gemini {
                managed_fallback, ..
            } => Plan::Gemini {
                managed_fallback: *managed_fallback,
            },
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Managed => "managed",
            Self::ChatGpt => "chatgpt",
            Self::OpenAi(_) => "openai",
            Self::Gemini { .. } => "gemini",
            Self::Custom(_) => "custom",
        }
    }

    pub(crate) fn is(&self, other: &Self) -> bool {
        self.plan() == other.plan()
            && match (self, other) {
                (Self::OpenAi(key), Self::OpenAi(other))
                | (Self::Gemini { key, .. }, Self::Gemini { key: other, .. }) => key == other,
                (Self::Custom(server), Self::Custom(other)) => server.identity == other.identity,
                _ => true,
            }
    }
}

pub(crate) async fn find(
    settings: Photo,
    managed: bool,
    signed_in: bool,
    secrets: SecretStore,
) -> Result<Option<Way>, Failure> {
    let key = async |name| {
        let key = secrets.usable(name).await?;
        Ok::<_, Failure>(key.map(|key| Secret::new(key.expose())))
    };
    Ok(match settings.route {
        PhotoRoute::Managed => managed.then_some(Way::Managed),
        PhotoRoute::Chatgpt => signed_in.then_some(Way::ChatGpt),
        PhotoRoute::Openai => key(names::OPENAI).await?.map(Way::OpenAi),
        PhotoRoute::Gemini => key(names::GEMINI).await?.map(|key| Way::Gemini {
            key,
            managed_fallback: settings.gemini_fallback == PhotoFallback::Managed,
        }),
        PhotoRoute::Custom => {
            let key = secrets.get(OWN_SERVER_KEY).await?;
            let key = key.as_ref().map_or("", |key| key.expose());
            server(&settings, key).map(|server| Way::Custom(Arc::new(server)))
        }
    })
}

pub(crate) fn server(settings: &Photo, key: &str) -> Option<Server> {
    let model = settings.model.trim();
    let key = key.trim();
    let printable = key.bytes().all(|byte| (b' '..=b'~').contains(&byte));
    let known = settings.coordinates == PhotoCoordinates::Auto
        || Coordinates::of(&settings.coordinates).is_some();
    if model.is_empty()
        || !printable
        || !known
        || validate_photo_extra_body(&settings.extra_body).is_err()
    {
        return None;
    }
    Some(Server {
        identity: identity(settings, key),
        endpoint: photo_endpoint(&settings.base_url).ok()?,
        model: model.to_owned(),
        key: (!key.is_empty()).then(|| Secret::new(key)),
        options: settings.extra_body.clone(),
        without_schema: AtomicBool::new(false),
    })
}

pub(crate) fn identity(settings: &Photo, key: &str) -> String {
    let mut told = json!([
        settings.base_url,
        settings.model,
        key,
        settings.coordinates,
        settings.extra_body,
    ]);
    told.sort_all_objects();
    let digest = Sha256::digest(Written::SpacedAscii.write(&told));
    let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("custom-{digest}")
}

pub(crate) fn stated(settings: &Photo) -> Option<Coordinates> {
    match &settings.coordinates {
        PhotoCoordinates::Auto => Coordinates::of(&inferred_coordinates(settings.model.trim())?),
        stated => Coordinates::of(stated),
    }
}
