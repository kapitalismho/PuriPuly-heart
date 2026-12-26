use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_gemma::Selection;
use puripuly_network::Secret;
use serde_json::{Map, Value};

use crate::body::Route;
use crate::extension::Extension;
use crate::race::{self, Plan};
use crate::text;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenRouterKey {
    Own(Secret),
    Managed { key: Secret, user: Option<String> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpenRouterModel {
    Gemma,
    GemmaKorea,
    DeepSeek,
    Gpt6Luna,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexModel {
    Large,
    Small,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ServiceConfig {
    IndexTranslate(IndexModel),
    ChatGpt,
    OpenRouter {
        key: OpenRouterKey,
        model: OpenRouterModel,
    },
    OpenAi {
        api_key: Secret,
    },
    DeepSeek {
        api_key: Secret,
        model: String,
    },
    Qwen {
        api_key: Secret,
        model: String,
        base_url: String,
    },
    Compatible(CompatibleServer),
    Gemma(Selection),
    Extension {
        extension: Arc<Extension>,
        secrets: BTreeMap<String, Secret>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompatibleServer {
    pub(crate) base_url: String,
    pub(crate) model: String,
    pub(crate) api_key: Option<Secret>,
    pub(crate) extra_body: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InvalidServer {
    BaseUrl,
    Model,
    ReservedField(String),
    SensitiveField(String),
}

const RESERVED_FIELDS: [&str; 8] = [
    "model",
    "messages",
    "stream",
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "max_tokens",
];
const SENSITIVE_FIELDS: [&str; 6] = [
    "api_key",
    "authorization",
    "headers",
    "token",
    "secret",
    "password",
];

impl CompatibleServer {
    pub fn new(
        base_url: &str,
        model: &str,
        api_key: Option<&str>,
        extra_body: Map<String, Value>,
    ) -> Result<Self, InvalidServer> {
        let base_url = Self::normalize_base_url(base_url)?;
        if text::strip(model).is_empty() {
            return Err(InvalidServer::Model);
        }
        for field in extra_body.keys() {
            let name = field.to_lowercase();
            if RESERVED_FIELDS.contains(&name.as_str()) {
                return Err(InvalidServer::ReservedField(field.clone()));
            }
            if SENSITIVE_FIELDS.contains(&name.as_str()) {
                return Err(InvalidServer::SensitiveField(field.clone()));
            }
        }
        let api_key = api_key
            .map(text::strip)
            .filter(|key| !key.is_empty())
            .map(Secret::new);
        Ok(Self {
            base_url,
            model: model.to_owned(),
            api_key,
            extra_body,
        })
    }

    pub(crate) fn normalize_base_url(value: &str) -> Result<String, InvalidServer> {
        let url = text::SplitUrl::parse(text::strip(value)).ok_or(InvalidServer::BaseUrl)?;
        if !url.is_http()
            || url.has_credentials()
            || !url.query.is_empty()
            || !url.fragment.is_empty()
        {
            return Err(InvalidServer::BaseUrl);
        }
        Ok(format!(
            "{}://{}{}",
            url.scheme,
            url.authority,
            url.path.trim_end_matches('/')
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Provider {
    IndexTranslate,
    ChatGpt,
    OpenRouter,
    OpenAi,
    DeepSeek,
    Qwen,
    Compatible,
    Gemma,
    Extension,
}

impl Provider {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::IndexTranslate => "index_translate",
            Self::ChatGpt => "chatgpt",
            Self::OpenRouter => "openrouter",
            Self::OpenAi => "openai",
            Self::DeepSeek => "deepseek",
            Self::Qwen => "qwen",
            Self::Compatible => "local_llm",
            Self::Gemma => "managed_gemma",
            Self::Extension => "custom_http",
        }
    }
}

const INDEX_LARGE: &str = "Index-Translate-35B-A3B";
const INDEX_SMALL: &str = "Index-Translate-9B";
pub(crate) const OPENAI_LUNA: &str = "gpt-6-luna";

impl ServiceConfig {
    pub(crate) fn provider(&self) -> Provider {
        match self {
            Self::IndexTranslate(_) => Provider::IndexTranslate,
            Self::ChatGpt => Provider::ChatGpt,
            Self::OpenRouter { .. } => Provider::OpenRouter,
            Self::OpenAi { .. } => Provider::OpenAi,
            Self::DeepSeek { .. } => Provider::DeepSeek,
            Self::Qwen { .. } => Provider::Qwen,
            Self::Compatible(_) => Provider::Compatible,
            Self::Gemma(_) => Provider::Gemma,
            Self::Extension { .. } => Provider::Extension,
        }
    }

    pub(crate) fn plan(&self) -> Plan {
        match self {
            Self::IndexTranslate(IndexModel::Large) => race::LARGE_THEN_SMALL_INDEX,
            Self::IndexTranslate(IndexModel::Small) => race::PATIENT,
            Self::ChatGpt => race::TOGETHER,
            Self::OpenRouter { model, .. } => match model {
                OpenRouterModel::Gemma | OpenRouterModel::GemmaKorea => race::TWO_ROUTES,
                OpenRouterModel::DeepSeek => race::THREE_ROUTES,
                OpenRouterModel::Gpt6Luna => race::HEDGED_WITH_LAST_RESORT,
            },
            Self::OpenAi { .. } | Self::DeepSeek { .. } | Self::Qwen { .. } => race::HEDGED,
            Self::Compatible(_) | Self::Gemma(_) | Self::Extension { .. } => race::SINGLE,
        }
    }

    pub(crate) fn uses_luna(&self) -> bool {
        matches!(
            self,
            Self::ChatGpt
                | Self::OpenAi { .. }
                | Self::OpenRouter {
                    model: OpenRouterModel::Gpt6Luna,
                    ..
                }
        )
    }

    pub(crate) fn credential_source(&self) -> &'static str {
        match self {
            Self::OpenRouter {
                key: OpenRouterKey::Managed { .. },
                ..
            } => "managed",
            Self::ChatGpt
            | Self::OpenRouter { .. }
            | Self::OpenAi { .. }
            | Self::DeepSeek { .. }
            | Self::Qwen { .. } => "secret_store",
            Self::IndexTranslate(_)
            | Self::Compatible(_)
            | Self::Gemma(_)
            | Self::Extension { .. } => "none",
        }
    }

    pub(crate) fn model(&self, endpoint: usize) -> &str {
        match self {
            Self::IndexTranslate(IndexModel::Large) => [INDEX_LARGE, INDEX_SMALL][endpoint],
            Self::IndexTranslate(IndexModel::Small) => INDEX_SMALL,
            Self::OpenRouter { model, .. } => model.route(endpoint).models[0],
            Self::ChatGpt | Self::OpenAi { .. } => OPENAI_LUNA,
            Self::DeepSeek { model, .. } | Self::Qwen { model, .. } => model,
            Self::Compatible(server) => &server.model,
            Self::Gemma(selection) => selection.model().alias(),
            Self::Extension { .. } => "none",
        }
    }
}

impl OpenRouterModel {
    pub(crate) fn route(self, endpoint: usize) -> Route {
        let routes: &[Route] = match self {
            Self::Gemma => &[Route::GEMMA, Route::GEMMA, Route::GEMMA_ALTERNATE],
            Self::GemmaKorea => &[Route::GEMMA_KOREA, Route::GEMMA, Route::GEMMA_ALTERNATE],
            Self::DeepSeek => &[
                Route::DEEPSEEK,
                Route::DEEPSEEK_WAFER,
                Route::DEEPSEEK_OFFICIAL,
            ],
            Self::Gpt6Luna => &[Route::LUNA, Route::GEMMA_LAST_RESORT],
        };
        routes[endpoint]
    }
}
