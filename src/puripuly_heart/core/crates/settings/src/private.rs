use std::net::Ipv6Addr;
use std::sync::LazyLock;

use base64::Engine;
use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use regex::Regex;
use serde_json::{Map, Value};
use unicode_normalization::UnicodeNormalization;

use crate::Invalid;

const SECRET_MARKERS: [&str; 15] = [
    "apikey",
    "credential",
    "authorization",
    "authentication",
    "password",
    "passwd",
    "secret",
    "privkey",
    "privatekey",
    "cookie",
    "session",
    "bearer",
    "refresh",
    "signature",
    "headers",
];

const PRIVATE_SUFFIXES: [&str; 10] = [
    "token",
    "accesskey",
    "accountkey",
    "authkey",
    "clientkey",
    "consumerkey",
    "licensekey",
    "servicekey",
    "signingkey",
    "subscriptionkey",
];

const BASIC: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_allow_trailing_bits(true)
        .with_decode_padding_mode(DecodePaddingMode::RequireNone),
);

static AUTH_SCHEME: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?i)^(?:bearer|digest|negotiate|aws4-hmac-sha256)\s+\S"));
static BASIC_AUTH: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?i)^basic\s+([a-z0-9+/]+={0,2})$"));
static KNOWN_KEY: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{35})\b"));
static ASSIGNMENT: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?i)^([a-z0-9_.%-]+)\s*[:=]\s*\S"));

fn pattern(text: &str) -> Regex {
    Regex::new(text).expect("fixed pattern")
}

fn is_private_name(name: &str) -> bool {
    let compact: String = caseless::default_case_fold_str(name)
        .chars()
        .filter(|character| matches!(character, 'a'..='z' | '0'..='9'))
        .collect();
    matches!(compact.as_str(), "auth" | "key" | "sig" | "jwt")
        || PRIVATE_SUFFIXES
            .iter()
            .any(|suffix| compact.ends_with(suffix))
        || SECRET_MARKERS.iter().any(|marker| compact.contains(marker))
}

pub(crate) fn contains_auth_literal(text: &str) -> bool {
    let text = text.trim();
    if AUTH_SCHEME.is_match(text)
        || KNOWN_KEY.is_match(text)
        || ASSIGNMENT
            .captures(text)
            .is_some_and(|found| is_private_name(&found[1]))
    {
        return true;
    }
    BASIC_AUTH.captures(text).is_some_and(|found| {
        BASIC
            .decode(found[1].trim_end_matches('='))
            .is_ok_and(|plain| plain.contains(&b':'))
    })
}

pub(crate) fn contains_private_url(text: &str) -> bool {
    let Some(url) = Url::split(text) else {
        return true;
    };
    url.netloc.contains('@')
        || [&url.query, &url.fragment].into_iter().any(|fields| {
            form_urlencoded::parse(fields.replace(';', "&").as_bytes()).any(|(name, value)| {
                is_private_name(&name) || contains_private_transport_value(&value)
            })
        })
}

pub fn contains_private_transport_value(text: &str) -> bool {
    contains_auth_literal(text) || (text.contains("://") && contains_private_url(text))
}

pub fn private_options(values: &Map<String, Value>) -> bool {
    let names_private_value = values.contains_key("value")
        && ["name", "parameter"].iter().any(|key| {
            values
                .get(*key)
                .and_then(Value::as_str)
                .is_some_and(is_private_name)
        });
    names_private_value
        || values
            .iter()
            .any(|(name, value)| is_private_name(name) || contains_private_provider_options(value))
}

pub fn contains_private_provider_options(value: &Value) -> bool {
    match value {
        Value::Object(values) => private_options(values),
        Value::Array(values) => {
            matches!(values.as_slice(), [Value::String(name), _] if is_private_name(name))
                || values.iter().any(contains_private_provider_options)
        }
        Value::String(text) => contains_private_transport_value(text),
        _ => false,
    }
}

#[derive(Debug)]
pub struct Url {
    pub scheme: String,
    pub netloc: String,
    pub path: String,
    pub query: String,
    pub fragment: String,
}

impl Url {
    pub fn split(text: &str) -> Option<Self> {
        let text: String = text
            .trim_start_matches(|character| character <= ' ')
            .chars()
            .filter(|character| !matches!(character, '\t' | '\r' | '\n'))
            .collect();
        let (scheme, rest) = match text.split_once(':') {
            Some((scheme, rest))
                if scheme.starts_with(|first: char| first.is_ascii_alphabetic())
                    && scheme.chars().all(|next| {
                        next.is_ascii_alphanumeric() || matches!(next, '+' | '-' | '.')
                    }) =>
            {
                (scheme.to_ascii_lowercase(), rest)
            }
            _ => (String::new(), text.as_str()),
        };
        let (netloc, rest) = match rest.strip_prefix("//") {
            Some(rest) => rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len())),
            None => ("", rest),
        };
        if !valid_netloc(netloc) {
            return None;
        }
        let (rest, fragment) = rest.split_once('#').unwrap_or((rest, ""));
        let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
        Some(Self {
            scheme,
            netloc: netloc.to_owned(),
            path: path.to_owned(),
            query: query.to_owned(),
            fragment: fragment.to_owned(),
        })
    }

    pub fn sign_in(&self) -> (&str, &str) {
        let user = self.netloc.rsplit_once('@').map_or("", |(user, _)| user);
        user.split_once(':').unwrap_or((user, ""))
    }

    fn address(&self) -> (&str, &str) {
        let address = self.netloc.rsplit('@').next().unwrap_or_default();
        match address.split_once('[') {
            Some((_, bracketed)) => {
                let (host, port) = bracketed.split_once(']').unwrap_or((bracketed, ""));
                (host, port.strip_prefix(':').unwrap_or_default())
            }
            None => address.split_once(':').unwrap_or((address, "")),
        }
    }

    pub fn host(&self) -> Option<String> {
        let host = self.address().0;
        (!host.is_empty()).then(|| host.to_lowercase())
    }

    pub fn port(&self) -> Result<Option<u16>, Invalid> {
        const INVALID: Invalid = Invalid("port");
        match self.address().1 {
            "" => Ok(None),
            port if port.bytes().all(|byte| byte.is_ascii_digit()) => {
                port.parse().map(Some).map_err(|_| INVALID)
            }
            _ => Err(INVALID),
        }
    }
}

fn valid_netloc(netloc: &str) -> bool {
    if netloc.contains('[') != netloc.contains(']') {
        return false;
    }
    if netloc.contains('[') && !valid_bracketed(netloc.rsplit('@').next().unwrap_or_default()) {
        return false;
    }
    if netloc.is_ascii() {
        return true;
    }
    let plain: String = netloc
        .chars()
        .filter(|next| !matches!(next, '@' | ':' | '#' | '?'))
        .collect();
    let composed: String = plain.nfkc().collect();
    plain == composed || !composed.contains(['/', '?', '#', '@', ':'])
}

fn valid_bracketed(address: &str) -> bool {
    static FUTURE: LazyLock<Regex> = LazyLock::new(|| pattern(r"^v[a-fA-F0-9]+\..+$"));
    let host = match address.split_once('[') {
        Some(("", bracketed)) => match bracketed.split_once(']') {
            Some((host, port)) if port.is_empty() || port.starts_with(':') => host,
            _ => return false,
        },
        Some(_) => return false,
        None => address.split(':').next().unwrap_or_default(),
    };
    if host.starts_with('v') {
        return FUTURE.is_match(host);
    }
    host.split('%')
        .next()
        .is_some_and(|host| host.parse::<Ipv6Addr>().is_ok())
}
