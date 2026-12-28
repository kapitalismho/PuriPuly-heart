use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::{Channel, Failure, Text};
use puripuly_gemma::{Completion, Prefix};
use serde_json::{Map, Value, json};

use crate::extension::Extension;
use crate::http::{Outgoing, Reach};
use crate::service::{OPENAI_LUNA, OpenRouterKey, ServiceConfig};
use crate::translator::{Kind, Request};
use crate::{context, prompt, text};
use puripuly_network::Secret;

const INDEX_TRANSLATE_URL: &str = "https://index-translate.bilibili.com/v1/chat/completions";
const INDEX_TRANSLATE_TOKENS: u32 = 2048;
const INDEX_TRANSLATE_DEADLINE: Duration = Duration::from_secs(20);
const CHECK_PROMPT: &str = "Translate English into Korean. Output only the translation.";
const CHECK_LINE: &str = "Hello";
const CHECK_TOKENS: u32 = 32;
const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const OPENROUTER_TOKENS: u32 = 100;
const OPENROUTER_USER_LIMIT: usize = 256;
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
const DEEPSEEK_URL: &str = "https://api.deepseek.com/chat/completions";
const TEMPERATURE: f64 = 0.6;

pub(crate) enum Prepared {
    Chat {
        system: String,
        user: String,
    },
    Gemma {
        prefix: Arc<Prefix>,
        user: String,
        completion: Completion,
    },
    Extension(Outgoing),
    Check,
}

impl Prepared {
    pub(crate) fn new(service: &ServiceConfig, request: Request) -> Result<Self, Failure> {
        if let ServiceConfig::Extension { extension, secrets } = service {
            return extension
                .outgoing(&request.source, &request.target_language, secrets)
                .map(Self::Extension);
        }
        let rendered = prompt::render(
            request.prompt.as_deref(),
            service.uses_luna(),
            &prompt::Asked {
                channel: request.channel,
                kind: request.kind,
                neighbours: !request.neighbours.parts.is_empty(),
                source: &request.source.language,
                target: &request.target_language,
            },
        )?;
        let system = match service {
            ServiceConfig::IndexTranslate(_) => rendered,
            _ => prompt::fill_languages(
                rendered,
                matches!(service, ServiceConfig::Gemma(_)),
                &request.source.language,
                &request.target_language,
            )?,
        };
        let mut context = context::render(&request.context, &request.target_language);
        context::add_neighbours(&mut context, &request.neighbours);
        context::add_speaker(&mut context, request.speaker.as_deref());
        let user = context::user_message(&request.source.text, &context, request.participants);
        Ok(match service {
            ServiceConfig::Gemma(_) => Self::Gemma {
                prefix: Arc::new(Prefix {
                    source: request.source.language,
                    target: request.target_language,
                    system: system.into(),
                }),
                user,
                completion: match (request.channel, request.kind) {
                    (Channel::Own, Kind::Preview) => Completion::Early,
                    (Channel::Peer, Kind::Preview) => Completion::Preview,
                    _ => Completion::Final,
                },
            },
            _ => Self::Chat { system, user },
        })
    }
}

pub(crate) fn outgoing(
    service: &ServiceConfig,
    endpoint: usize,
    prepared: &Prepared,
) -> Result<Outgoing, Failure> {
    let check;
    let (system, user, index_tokens) = match prepared {
        Prepared::Extension(outgoing) => return Ok(outgoing.clone()),
        Prepared::Chat { system, user } => (system.as_str(), user.as_str(), INDEX_TRANSLATE_TOKENS),
        Prepared::Gemma { .. } => unreachable!("Gemma runs on this computer"),
        Prepared::Check => {
            check = context::user_message(CHECK_LINE, "", None);
            (CHECK_PROMPT, check.as_str(), CHECK_TOKENS)
        }
    };
    match service {
        ServiceConfig::IndexTranslate(_) => Ok(Outgoing::json(
            INDEX_TRANSLATE_URL,
            None,
            &json!({
                "model": service.model(endpoint),
                "messages": messages(system.into(), user),
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": false},
                "max_tokens": index_tokens,
                "stream": false,
            }),
        )?
        .with_header("user-agent", "PuriPulyHeart")?
        .within(INDEX_TRANSLATE_DEADLINE)),
        ServiceConfig::OpenRouter { key, model } => {
            let route = model.route(endpoint);
            let (key, user_id) = match key {
                OpenRouterKey::Own(key) => (key, None),
                OpenRouterKey::Managed { key, user } => (key, user.as_deref()),
            };
            let luna = route == Route::LUNA;
            let mut body = json!({
                "messages": messages(if luna { cached(system) } else { system.into() }, user),
                "reasoning": {"effort": "none"},
                "temperature": TEMPERATURE,
                "provider": route.preferences.json(),
                "max_tokens": OPENROUTER_TOKENS,
            });
            if luna {
                body["prompt_cache_options"] = cache_options();
            }
            match route.models {
                [model] => body["model"] = (*model).into(),
                models => body["models"] = json!(models),
            }
            let user_id = user_id
                .map(text::strip)
                .filter(|user| !user.is_empty() && user.chars().count() <= OPENROUTER_USER_LIMIT);
            if let Some(user) = user_id {
                body["user"] = user.into();
            }
            Outgoing::json(OPENROUTER_URL, Some(key), &body)?
                .with_header("http-referer", "https://puripulyheart.salee.sarl")?
                .with_header("x-openrouter-title", "PuriPuly-heart")
        }
        ServiceConfig::OpenAi { api_key } => Outgoing::json(
            OPENAI_URL,
            Some(api_key),
            &json!({
                "model": OPENAI_LUNA,
                "messages": messages(cached(system), user),
                "reasoning_effort": "none",
                "temperature": TEMPERATURE,
                "prompt_cache_options": cache_options(),
            }),
        ),
        ServiceConfig::DeepSeek { api_key, model } => Outgoing::json(
            DEEPSEEK_URL,
            Some(api_key),
            &json!({
                "model": model,
                "messages": messages(system.into(), user),
                "thinking": {"type": "disabled"},
                "temperature": TEMPERATURE,
            }),
        ),
        ServiceConfig::Qwen {
            api_key,
            model,
            base_url,
        } => Outgoing::json(
            &format!("{base_url}/chat/completions"),
            Some(api_key),
            &json!({
                "model": model,
                "messages": messages(system.into(), user),
                "enable_thinking": false,
                "temperature": TEMPERATURE,
            }),
        ),
        ServiceConfig::Compatible(server) => {
            let mut body = Map::from_iter([
                ("model".to_owned(), server.model.as_str().into()),
                ("messages".to_owned(), messages(system.into(), user)),
                ("stream".to_owned(), false.into()),
            ]);
            body.extend(server.extra_body.clone());
            Ok(Outgoing::json(
                &format!("{}/chat/completions", server.base_url),
                server.api_key.as_ref(),
                &Value::Object(body),
            )?
            .through(Reach::Nearby))
        }
        ServiceConfig::ChatGpt | ServiceConfig::Gemma(_) | ServiceConfig::Extension { .. } => {
            unreachable!("none of them is asked over HTTP as a chat service")
        }
    }
}

fn messages(system: Value, user: &str) -> Value {
    json!([{"role": "system", "content": system}, {"role": "user", "content": user}])
}

fn cached(system: &str) -> Value {
    json!([{"type": "text", "text": system, "prompt_cache_breakpoint": {"mode": "explicit"}}])
}

fn cache_options() -> Value {
    json!({"mode": "explicit", "ttl": "30m"})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Route {
    pub(crate) models: &'static [&'static str],
    preferences: Preferences,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preferences {
    Only(&'static str),
    Fastest {
        of: &'static [&'static str],
        completion_price: &'static str,
    },
    Any,
}

const GEMMA_26B: &str = "google/gemma-4-26b-a4b-it";
const GEMMA_31B: &str = "google/gemma-4-31b-it";
const DEEPSEEK_FLASH: &str = "deepseek/deepseek-v4.1-flash-1214";

impl Route {
    pub(crate) const GEMMA: Self = Self {
        models: &[GEMMA_26B, GEMMA_31B],
        preferences: Preferences::Fastest {
            of: &["makora", "deepinfra/fp8", "kt"],
            completion_price: "0.39",
        },
    };
    pub(crate) const GEMMA_KOREA: Self = Self {
        models: &[GEMMA_31B],
        preferences: Preferences::Only("kt"),
    };
    pub(crate) const GEMMA_ALTERNATE: Self = Self {
        models: &[GEMMA_31B, GEMMA_26B],
        preferences: Preferences::Fastest {
            of: &["friendli", "akashml/fp4"],
            completion_price: "0.41",
        },
    };
    pub(crate) const GEMMA_LAST_RESORT: Self = Self {
        models: &[GEMMA_31B],
        preferences: Preferences::Only("modelrun"),
    };
    pub(crate) const DEEPSEEK: Self = Self {
        models: &[DEEPSEEK_FLASH],
        preferences: Preferences::Only("inference-net/fp8"),
    };
    pub(crate) const DEEPSEEK_WAFER: Self = Self {
        models: &[DEEPSEEK_FLASH],
        preferences: Preferences::Only("wafer/us"),
    };
    pub(crate) const DEEPSEEK_OFFICIAL: Self = Self {
        models: &[DEEPSEEK_FLASH],
        preferences: Preferences::Only("deepseek"),
    };
    pub(crate) const LUNA: Self = Self {
        models: &["openai/gpt-6-luna"],
        preferences: Preferences::Any,
    };
}

impl Preferences {
    fn json(self) -> Value {
        match self {
            Self::Only(provider) => json!({"only": [provider], "allow_fallbacks": false}),
            Self::Fastest {
                of,
                completion_price,
            } => json!({
                "only": of,
                "max_price": {
                    "prompt": 0.19,
                    "completion": completion_price.parse::<f64>().expect("a constant price"),
                },
                "sort": {"by": "latency", "partition": "none"},
                "allow_fallbacks": true,
            }),
            Self::Any => json!({
                "sort": "latency",
                "allow_fallbacks": true,
                "ignore": ["venice", "deepinfra", "google-vertex"],
            }),
        }
    }
}

impl Extension {
    fn outgoing(
        &self,
        source: &Text,
        target_language: &str,
        secrets: &BTreeMap<String, Secret>,
    ) -> Result<Outgoing, Failure> {
        let rendered = self.render(source, target_language, secrets)?;
        let query = text::form(rendered.query);
        let base = self.url.split(['?', '#']).next().unwrap_or(&self.url);
        let url = if query.is_empty() {
            base.to_owned()
        } else {
            format!("{base}?{query}")
        };
        let mut outgoing = Outgoing::post(&url)?.through(Reach::Extension);
        for (name, value) in &rendered.headers {
            outgoing = outgoing.with_header(name, value)?;
        }
        match rendered.body {
            Some(body) => outgoing.with_body(body.content_type, body.bytes),
            None => Ok(outgoing),
        }
    }
}
