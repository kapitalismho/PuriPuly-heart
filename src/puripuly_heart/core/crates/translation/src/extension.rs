use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use puripuly_base::{Failure, Text};
use regex::{Captures, Regex};
use reqwest::header::{CONTENT_TYPE, HeaderMap};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::failure;
use crate::service::Provider;
use crate::text::{self, SplitUrl, strip};
use puripuly_network::Secret;

static IDENTIFIER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9._-]{0,63}$").expect("a constant pattern"));
static PLACEHOLDER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{\{([^{}]*)\}\}").expect("a constant pattern"));

const TRANSPORT_HEADERS: [&str; 4] = ["connection", "content-length", "host", "transfer-encoding"];

type Pairs = Vec<(String, String)>;

#[derive(Clone, Debug, PartialEq)]
pub struct Extension {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub url: String,
    pub secrets: Vec<ExtensionSecret>,
    headers: Pairs,
    query: Pairs,
    body: Body,
    response: Response,
    source_languages: Pairs,
    target_languages: Pairs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionSecret {
    pub id: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
enum Body {
    Json(Value),
    Form(Pairs),
    None,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Response {
    Json { pointer: String },
    Text,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extensions {
    pub loaded: Vec<Arc<Extension>>,
    pub refused: Vec<Refused>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub path: PathBuf,
    pub reason: String,
}

pub(crate) fn secret_key(extension: &str, secret: &str) -> String {
    format!("http_extension.{}.{}", escape(extension), escape(secret))
}

fn escape(segment: &str) -> String {
    segment.replace('%', "%25").replace('.', "%2E")
}

pub fn default_directory() -> PathBuf {
    puripuly_base::paths::user_data().join("http_extensions")
}

impl Extensions {
    pub fn load(directory: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(directory)?;
        let mut files: Vec<(String, PathBuf)> = std::fs::read_dir(directory)?
            .filter_map(Result::ok)
            .map(|entry| {
                (
                    entry.file_name().to_string_lossy().to_lowercase(),
                    entry.path(),
                )
            })
            .filter(|(_, path)| {
                path.is_file() && path.extension().is_some_and(|kind| kind == "json")
            })
            .collect();
        files.sort();

        let mut accepted = Vec::new();
        let mut refused = Vec::new();
        for (_, path) in files {
            match read(&path) {
                Ok(extension) => accepted.push((path, extension)),
                Err(reason) => refused.push(Refused { path, reason }),
            }
        }
        let mut uses: HashMap<String, usize> = HashMap::new();
        for (_, extension) in &accepted {
            *uses.entry(extension.id.clone()).or_default() += 1;
        }
        let mut loaded = Vec::with_capacity(accepted.len());
        for (path, extension) in accepted {
            if uses[&extension.id] > 1 {
                refused.push(Refused {
                    path,
                    reason: format!("duplicate extension id: {}", extension.id),
                });
            } else {
                loaded.push(Arc::new(extension));
            }
        }
        loaded.sort_by(|left, right| left.id.cmp(&right.id));
        refused.sort_by_key(|refused| {
            refused
                .path
                .file_name()
                .map(|name| name.to_string_lossy().to_lowercase())
        });
        Ok(Self { loaded, refused })
    }

    pub fn get(&self, id: &str) -> Option<&Arc<Extension>> {
        self.loaded.iter().find(|extension| extension.id == id)
    }
}

fn read(path: &Path) -> Result<Extension, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let content = std::str::from_utf8(&bytes)
        .map_err(|error| format!("invalid UTF-8 at byte {}", error.valid_up_to()))?;
    let value: Value = serde_json::from_str(content).map_err(|error| {
        format!(
            "invalid JSON at line {}, column {}",
            error.line(),
            error.column()
        )
    })?;
    Extension::parse(&value).map_err(|reason| format!("{}: {reason}", path.display()))
}

impl Extension {
    pub fn parse(value: &Value) -> Result<Self, String> {
        let data = object(value, "extension must be a JSON object")?;
        only(
            data,
            "extension",
            &[
                "schema_version",
                "id",
                "name",
                "description",
                "url",
                "headers",
                "request",
                "response",
                "secrets",
                "language_map",
            ],
        )?;
        if data.get("schema_version").and_then(Value::as_i64) != Some(1) {
            return Err("schema_version must be 1".into());
        }
        let id = required_text(data, "id")?;
        identifier(&id, "id")?;
        let name = required_text(data, "name")?;
        let description = match data.get("description") {
            None | Some(Value::Null) => None,
            Some(Value::String(description)) => Some(description.clone()),
            Some(_) => return Err("description must be a string".into()),
        };
        let url = required_text(data, "url")?;
        valid_url(&url)?;
        let headers = pairs(data.get("headers"), "headers")?;
        if headers
            .iter()
            .any(|(name, _)| TRANSPORT_HEADERS.contains(&strip(name).to_lowercase().as_str()))
        {
            return Err("header is transport-managed".into());
        }

        let request = required_object(data, "request")?;
        only(request, "request", &["query", "body"])?;
        let query = pairs(request.get("query"), "request.query")?;
        let body = required_object(request, "body")?;
        only(body, "request.body", &["type", "value"])?;
        let body = match (body.get("type").and_then(Value::as_str), body.get("value")) {
            (Some("none"), _) => Body::None,
            (Some(kind @ ("json" | "form")), None) => {
                return Err(format!("request.body.value is required for {kind}"));
            }
            (Some("json"), Some(value)) => Body::Json(value.clone()),
            (Some("form"), value) => Body::Form(pairs(value, "request.body.value")?),
            _ => return Err("request.body.type must be json, form, or none".into()),
        };

        let response = required_object(data, "response")?;
        only(response, "response", &["type", "pointer"])?;
        let response = match (
            response.get("type").and_then(Value::as_str),
            response.get("pointer"),
        ) {
            (Some("json"), Some(Value::String(pointer))) => {
                valid_pointer(pointer)?;
                Response::Json {
                    pointer: pointer.clone(),
                }
            }
            (Some("json"), _) => {
                return Err("response.pointer is required for json responses".into());
            }
            (Some("text"), None | Some(Value::Null)) => Response::Text,
            (Some("text"), Some(_)) => {
                return Err("response.pointer is not used for text responses".into());
            }
            _ => return Err("response.type must be json or text".into()),
        };

        let secrets = secrets(data.get("secrets"))?;
        let empty = Map::new();
        let languages = match data.get("language_map") {
            None | Some(Value::Null) => &empty,
            Some(value) => object(value, "language_map must be an object")?,
        };
        only(languages, "language_map", &["source", "target"])?;
        let extension = Self {
            id,
            name,
            description,
            url,
            headers,
            query,
            body,
            response,
            secrets,
            source_languages: pairs(languages.get("source"), "language_map.source")?,
            target_languages: pairs(languages.get("target"), "language_map.target")?,
        };
        extension.check_placeholders()?;
        Ok(extension)
    }

    pub fn secret_keys(&self) -> impl Iterator<Item = (&ExtensionSecret, String)> {
        self.secrets
            .iter()
            .map(|secret| (secret, secret_key(&self.id, &secret.id)))
    }

    pub fn fingerprint(&self) -> String {
        let (body_type, body) = match &self.body {
            Body::Json(value) => ("json", value.clone()),
            Body::Form(fields) => ("form", fields_json(fields)),
            Body::None => ("none", Value::Null),
        };
        let (response_type, pointer) = match &self.response {
            Response::Json { pointer } => ("json", Some(pointer)),
            Response::Text => ("text", None),
        };
        let secrets: Vec<Value> = self
            .secrets
            .iter()
            .map(|secret| json!({"id": secret.id, "label": secret.label}))
            .collect();
        let mut document = json!({
            "schema_version": 1,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "headers": fields_json(&self.headers),
            "request": {
                "query": fields_json(&self.query),
                "body": {"type": body_type, "value": body},
            },
            "response": {"type": response_type, "pointer": pointer},
            "secrets": secrets,
            "language_map": {
                "source": fields_json(&self.source_languages),
                "target": fields_json(&self.target_languages),
            },
        });
        document.sort_all_objects();
        Sha256::digest(text::json(&document))
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn check_placeholders(&self) -> Result<(), String> {
        let mut texts: Vec<&str> = self
            .headers
            .iter()
            .chain(&self.query)
            .map(|(_, value)| value.as_str())
            .collect();
        match &self.body {
            Body::Json(value) => strings(value, &mut texts),
            Body::Form(fields) => texts.extend(fields.iter().map(|(_, value)| value.as_str())),
            Body::None => {}
        }
        let mut unused: BTreeSet<&str> = self
            .secrets
            .iter()
            .map(|secret| secret.id.as_str())
            .collect();
        for text in texts {
            let found: Vec<_> = PLACEHOLDER.find_iter(text).collect();
            let stray = |token: &str, belongs: &dyn Fn(usize) -> bool| {
                let bytes = text.as_bytes();
                bytes
                    .windows(2)
                    .enumerate()
                    .any(|(at, pair)| pair == token.as_bytes() && !belongs(at))
            };
            if stray("{{", &|at| found.iter().any(|found| found.start() == at))
                || stray("}}", &|at| found.iter().any(|found| found.end() == at + 2))
            {
                return Err("invalid placeholder syntax".into());
            }
            for found in PLACEHOLDER.captures_iter(text) {
                let token = &found[1];
                if matches!(token, "text" | "source_language" | "target_language") {
                    continue;
                }
                let secret = token
                    .strip_prefix("secret:")
                    .ok_or("unsupported placeholder")?;
                if !IDENTIFIER.is_match(secret) {
                    return Err("invalid secret placeholder".into());
                }
                if !self.secrets.iter().any(|declared| declared.id == secret) {
                    return Err("secret placeholder is not declared".into());
                }
                unused.remove(secret);
            }
        }
        match unused.first() {
            Some(secret) => Err(format!("declared secret is unused: {secret}")),
            None => Ok(()),
        }
    }

    pub(crate) fn render(
        &self,
        source: &Text,
        target_language: &str,
        secrets: &BTreeMap<String, Secret>,
    ) -> Result<Rendered<'_>, Failure> {
        for secret in &self.secrets {
            if secrets
                .get(&secret.id)
                .is_none_or(|value| strip(value.expose()).is_empty())
            {
                return Err(failure::missing_credential(Provider::Extension, &secret.id));
            }
        }
        let fill = |template: &str| {
            PLACEHOLDER
                .replace_all(template, |found: &Captures| match &found[1] {
                    "text" => source.text.to_string(),
                    "source_language" => {
                        mapped(&self.source_languages, &source.language).to_owned()
                    }
                    "target_language" => mapped(&self.target_languages, target_language).to_owned(),
                    token => token
                        .strip_prefix("secret:")
                        .and_then(|secret| secrets.get(secret))
                        .map(|secret| secret.expose().to_owned())
                        .unwrap_or_default(),
                })
                .into_owned()
        };
        let body = match &self.body {
            Body::Json(Value::Null) | Body::None => None,
            Body::Form(fields) if fields.is_empty() => None,
            Body::Json(value) => Some(RenderedBody {
                content_type: "application/json",
                bytes: text::json(&fill_value(value, &fill)),
            }),
            Body::Form(fields) => {
                let form = text::form(
                    fields
                        .iter()
                        .map(|(name, value)| (name.as_str(), fill(value))),
                );
                Some(RenderedBody {
                    content_type: "application/x-www-form-urlencoded",
                    bytes: form.into_bytes(),
                })
            }
        };
        Ok(Rendered {
            headers: self
                .headers
                .iter()
                .map(|(name, value)| (name.as_str(), fill(value)))
                .collect(),
            query: self
                .query
                .iter()
                .map(|(name, value)| (name.as_str(), fill(value)))
                .collect(),
            body,
        })
    }

    pub(crate) fn read(&self, headers: &HeaderMap, body: &[u8]) -> Result<String, &'static str> {
        let content = decode(headers, body);
        let selected;
        let text = match &self.response {
            Response::Text => content.as_str(),
            Response::Json { pointer } => {
                let value: Value = serde_json::from_str(&content).map_err(|_| "invalid_json")?;
                selected = value.pointer(pointer).cloned().ok_or("pointer_missing")?;
                selected.as_str().ok_or("pointer_not_text")?
            }
        };
        match strip(text) {
            "" => Err("empty_content"),
            text => Ok(text.to_owned()),
        }
    }
}

pub(crate) struct Rendered<'a> {
    pub(crate) headers: Vec<(&'a str, String)>,
    pub(crate) query: Vec<(&'a str, String)>,
    pub(crate) body: Option<RenderedBody>,
}

pub(crate) struct RenderedBody {
    pub(crate) content_type: &'static str,
    pub(crate) bytes: Vec<u8>,
}

fn decode(headers: &HeaderMap, body: &[u8]) -> String {
    let encoding = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value.split(';').skip(1).find_map(|parameter| {
                let (name, value) = parameter.split_once('=')?;
                name.trim()
                    .eq_ignore_ascii_case("charset")
                    .then(|| value.trim().trim_matches('"'))
            })
        })
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    encoding.decode_without_bom_handling(body).0.into_owned()
}

fn mapped<'a>(languages: &'a Pairs, language: &'a str) -> &'a str {
    languages
        .iter()
        .find(|(from, _)| from == language)
        .map_or(language, |(_, to)| to)
}

fn fill_value(value: &Value, fill: &impl Fn(&str) -> String) -> Value {
    match value {
        Value::String(text) => fill(text).into(),
        Value::Array(items) => items.iter().map(|item| fill_value(item, fill)).collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(name, value)| (name.clone(), fill_value(value, fill)))
            .collect(),
        other => other.clone(),
    }
}

fn strings<'a>(value: &'a Value, found: &mut Vec<&'a str>) {
    match value {
        Value::String(text) => found.push(text),
        Value::Array(items) => items.iter().for_each(|item| strings(item, found)),
        Value::Object(fields) => fields.values().for_each(|field| strings(field, found)),
        _ => {}
    }
}

fn fields_json(pairs: &Pairs) -> Value {
    pairs
        .iter()
        .map(|(name, value)| (name.clone(), Value::from(value.as_str())))
        .collect()
}

fn object<'a>(value: &'a Value, reason: &str) -> Result<&'a Map<String, Value>, String> {
    value.as_object().ok_or_else(|| reason.to_owned())
}

fn required_object<'a>(
    data: &'a Map<String, Value>,
    name: &str,
) -> Result<&'a Map<String, Value>, String> {
    let value = data
        .get(name)
        .ok_or_else(|| format!("{name} is required"))?;
    object(value, &format!("{name} must be an object"))
}

fn required_text(data: &Map<String, Value>, name: &str) -> Result<String, String> {
    data.get(name)
        .and_then(Value::as_str)
        .filter(|value| !strip(value).is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("{name} must be a non-empty string"))
}

fn only(data: &Map<String, Value>, what: &str, allowed: &[&str]) -> Result<(), String> {
    match data
        .keys()
        .filter(|name| !allowed.contains(&name.as_str()))
        .min()
    {
        Some(name) => Err(format!("unsupported {what} field: {name}")),
        None => Ok(()),
    }
}

fn pairs(value: Option<&Value>, what: &str) -> Result<Pairs, String> {
    let Some(value) = value else {
        return Ok(Pairs::new());
    };
    object(value, &format!("{what} must be an object"))?
        .iter()
        .map(|(name, value)| {
            Some((
                name.clone(),
                value.as_str().filter(|_| !name.is_empty())?.to_owned(),
            ))
        })
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{what} must be a string-to-string map"))
}

fn identifier(value: &str, what: &str) -> Result<(), String> {
    if IDENTIFIER.is_match(value) {
        Ok(())
    } else {
        Err(format!("{what} has an invalid identifier"))
    }
}

fn secrets(value: Option<&Value>) -> Result<Vec<ExtensionSecret>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let mut secrets: Vec<ExtensionSecret> = Vec::new();
    for (index, item) in value
        .as_array()
        .ok_or("secrets must be an array")?
        .iter()
        .enumerate()
    {
        let what = format!("secrets[{index}]");
        let data = object(item, &format!("{what} must be an object"))?;
        if data.len() != 2 || !data.contains_key("id") || !data.contains_key("label") {
            return Err(format!("{what} must contain only id and label"));
        }
        let id = data["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or(format!("{what}.id must be a string"))?;
        identifier(id, &format!("{what}.id"))?;
        if secrets.iter().any(|secret| secret.id == id) {
            return Err("duplicate secret id".into());
        }
        let label = data["label"]
            .as_str()
            .filter(|label| !strip(label).is_empty())
            .ok_or(format!("{what}.label must be a non-empty string"))?;
        secrets.push(ExtensionSecret {
            id: id.to_owned(),
            label: label.to_owned(),
        });
    }
    Ok(secrets)
}

fn valid_url(value: &str) -> Result<(), String> {
    let url = SplitUrl::parse(value)
        .filter(SplitUrl::is_http)
        .ok_or("url must be an absolute HTTP(S) URL")?;
    if url.has_credentials() {
        return Err("url must not contain credentials".into());
    }
    if value.contains("{{") || value.contains("}}") {
        return Err("url cannot contain placeholders".into());
    }
    Ok(())
}

fn valid_pointer(value: &str) -> Result<(), String> {
    if !value.is_empty() && !value.starts_with('/') {
        return Err("response.pointer must start with / or be empty".into());
    }
    let valid = |token: &str| {
        token
            .split('~')
            .skip(1)
            .all(|rest| rest.starts_with(['0', '1']))
    };
    if value.split('/').all(valid) {
        Ok(())
    } else {
        Err("response.pointer contains invalid escape".into())
    }
}
