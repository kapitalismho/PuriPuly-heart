use std::net::Ipv4Addr;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::Invalid;
use crate::ids::QwenRegion;
use crate::private::{Url, private_options};

const RESERVED_PHOTO_OPTIONS: [&str; 22] = [
    "model",
    "messages",
    "stream",
    "streamoptions",
    "n",
    "tools",
    "toolchoice",
    "functions",
    "functioncall",
    "input",
    "image",
    "images",
    "imageurl",
    "modalities",
    "extrabody",
    "extraquery",
    "baseurl",
    "proxy",
    "maxtokens",
    "maxcompletiontokens",
    "store",
    "websearchoptions",
];

pub fn normalize_api_host(text: &str, region: QwenRegion) -> Result<String, Invalid> {
    const INVALID: Invalid = Invalid("intent.translation.qwen.api_host");
    static WORKSPACE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new("^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$").expect("fixed pattern")
    });
    let text = text.trim();
    if text.is_empty() {
        return Ok(String::new());
    }
    let host = if text.contains("://") {
        let url = Url::split(text).ok_or(INVALID)?;
        if url.scheme != "https"
            || !matches!(
                url.path.as_str(),
                "" | "/" | "/api/v1" | "/compatible-mode/v1"
            )
            || !url.query.is_empty()
            || !url.fragment.is_empty()
        {
            return Err(INVALID);
        }
        url.netloc.to_lowercase()
    } else {
        text.to_lowercase()
    };
    let suffix = match region {
        QwenRegion::Beijing => ".cn-beijing.maas.aliyuncs.com",
        QwenRegion::Singapore => ".ap-southeast-1.maas.aliyuncs.com",
    };
    match host.strip_suffix(suffix) {
        Some(workspace) if WORKSPACE.is_match(workspace) => Ok(host),
        _ => Err(INVALID),
    }
}

pub fn workspace_api_host_region(text: &str) -> Option<(QwenRegion, String)> {
    QwenRegion::ALL.iter().find_map(|region| {
        let host = normalize_api_host(text, *region).ok()?;
        (!host.is_empty()).then_some((*region, host))
    })
}

pub fn normalize_local_llm_base_url(text: &str) -> Result<String, Invalid> {
    const INVALID: Invalid = Invalid("intent.local_llm.base_url");
    let url = Url::split(text.trim()).ok_or(INVALID)?;
    if url.port().is_err()
        || !matches!(url.scheme.as_str(), "http" | "https")
        || url.host().is_none()
        || url.netloc.contains('@')
        || !url.query.is_empty()
        || !url.fragment.is_empty()
    {
        return Err(INVALID);
    }
    Ok(format!(
        "{}://{}{}",
        url.scheme,
        url.netloc,
        url.path.trim_end_matches('/')
    ))
}

pub fn photo_endpoint(text: &str) -> Result<String, Invalid> {
    const INVALID: Invalid = Invalid("intent.photo.base_url");
    static BRACKETED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\[[^\]]+\](?::\d+)?$").expect("fixed pattern"));
    let text = text.trim().trim_end_matches('/');
    let url = Url::split(text).ok_or(INVALID)?;
    let host = url.host().ok_or(INVALID)?;
    let unsafe_character = |next: char| {
        next.is_whitespace() || next <= '\x1f' || matches!(next, '\x7f' | '\\' | '?' | '#')
    };
    if !matches!(url.scheme.as_str(), "http" | "https")
        || matches!(url.port(), Err(_) | Ok(Some(0)))
        || url.netloc.ends_with(':')
        || url.netloc.contains(['@', '%'])
        || text.contains(unsafe_character)
        || (url.netloc.contains('[') && !BRACKETED.is_match(&url.netloc))
    {
        return Err(INVALID);
    }
    let numbers = host.split('.').collect::<Vec<_>>();
    if numbers.len() == 4
        && numbers
            .iter()
            .all(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
        && host.parse::<Ipv4Addr>().is_err()
    {
        return Err(INVALID);
    }
    if url.path.ends_with("/chat/completions") {
        return Ok(text.to_owned());
    }
    let version = if url.path.is_empty() { "/v1" } else { "" };
    Ok(format!("{text}{version}/chat/completions"))
}

pub fn validate_photo_extra_body(body: &Map<String, Value>) -> Result<(), Invalid> {
    fn allowed(value: &Value, schema: bool) -> bool {
        match value {
            Value::Object(values) => values
                .iter()
                .all(|(name, value)| allowed_name(name, schema) && allowed(value, schema)),
            Value::Array(values) => values.iter().all(|value| allowed(value, schema)),
            _ => true,
        }
    }
    fn allowed_name(name: &str, schema: bool) -> bool {
        let name: String = name
            .to_lowercase()
            .chars()
            .filter(|next| matches!(next, 'a'..='z' | '0'..='9'))
            .collect();
        (schema || !RESERVED_PHOTO_OPTIONS.contains(&name.as_str()))
            && !name.contains("header")
            && !name.ends_with("auth")
    }
    let safe = !private_options(body)
        && body.iter().all(|(name, value)| {
            allowed_name(name, false) && allowed(value, name == "response_format")
        });
    if safe {
        Ok(())
    } else {
        Err(Invalid("intent.photo.extra_body"))
    }
}

pub fn parse_photo_extra_body(text: &str) -> Result<Map<String, Value>, Invalid> {
    let text = text.trim();
    let body = serde_json::from_str(if text.is_empty() { "{}" } else { text })
        .map_err(|_| Invalid("intent.photo.extra_body"))?;
    validate_photo_extra_body(&body)?;
    Ok(body)
}
