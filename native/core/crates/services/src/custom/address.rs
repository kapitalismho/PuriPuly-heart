use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::{Map, Value};
use url::Url;

const QUOTED: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'_')
    .remove(b'.')
    .remove(b'-')
    .remove(b'~');
const SENSITIVE: [&str; 6] = [
    "api_key",
    "authorization",
    "headers",
    "token",
    "secret",
    "password",
];
const RESERVED: [&str; 6] = [
    "file",
    "type",
    "session",
    "audio",
    "input_audio_format",
    "input_audio_transcription",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unusable;

pub(super) fn extra(stored: &Map<String, Value>) -> Result<Map<String, Value>, Unusable> {
    let mut extra = Map::new();
    for (key, value) in stored {
        let key = key.trim();
        let lower = key.to_lowercase();
        if key.is_empty()
            || SENSITIVE.contains(&lower.as_str())
            || RESERVED.contains(&lower.as_str())
        {
            return Err(Unusable);
        }
        if lower != "turn_detection" {
            extra.insert(key.to_owned(), value.clone());
        }
    }
    Ok(extra)
}

pub(super) fn transcription(endpoint: &str) -> Result<Url, Unusable> {
    let url = checked(endpoint, &["http", "https"])?;
    Ok(ending(url, "/audio/transcriptions"))
}

pub(super) fn realtime(endpoint: &str) -> Result<Url, Unusable> {
    let mut url = checked(endpoint, &["http", "https", "ws", "wss"])?;
    let scheme = match url.scheme() {
        "http" | "ws" => "ws",
        _ => "wss",
    };
    url.set_scheme(scheme).map_err(|()| Unusable)?;
    Ok(ending(url, "/realtime"))
}

fn checked(endpoint: &str, schemes: &[&str]) -> Result<Url, Unusable> {
    let url = Url::parse(endpoint.trim()).map_err(|_| Unusable)?;
    let plain = schemes.contains(&url.scheme())
        && url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none_or(str::is_empty)
        && url.fragment().is_none_or(str::is_empty);
    plain.then_some(url).ok_or(Unusable)
}

fn ending(mut url: Url, operation: &str) -> Url {
    let path = url.path().trim_end_matches('/').to_owned();
    let path = if path.ends_with(operation) {
        path
    } else if path.ends_with("/v1") {
        path + operation
    } else {
        path + "/v1" + operation
    };
    url.set_path(&path);
    url.set_query(None);
    url.set_fragment(None);
    url
}

pub(super) fn with_query<'a>(url: &mut Url, pairs: impl IntoIterator<Item = (&'a str, &'a Value)>) {
    let added = pairs.into_iter().map(|(key, value)| {
        let value = match value {
            Value::String(text) => text.clone(),
            value => value.to_string(),
        };
        format!(
            "{}={}",
            utf8_percent_encode(key, QUOTED),
            utf8_percent_encode(&value, QUOTED)
        )
    });
    let query = url
        .query()
        .map(str::to_owned)
        .into_iter()
        .chain(added)
        .collect::<Vec<_>>()
        .join("&");
    url.set_query((!query.is_empty()).then_some(&query));
}
