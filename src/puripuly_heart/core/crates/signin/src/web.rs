use std::time::Duration;

use puripuly_network::{Answer, HttpClients, TransportError, proxy_for};
use reqwest::header::CONTENT_TYPE;
use reqwest::{Client, RequestBuilder};
use serde_json::{Map, Value};
use url::Url;

pub(crate) fn object(answer: &Answer) -> Option<Map<String, Value>> {
    serde_json::from_slice(&answer.body).ok()
}

pub(crate) async fn get(
    http: &HttpClients,
    url: &str,
    within: Duration,
) -> Result<Answer, TransportError> {
    send(http, url, within, |client, url| client.get(url)).await
}

pub(crate) async fn post(
    http: &HttpClients,
    url: &str,
    within: Duration,
    kind: &'static str,
    body: String,
) -> Result<Answer, TransportError> {
    send(http, url, within, |client, url| {
        client.post(url).header(CONTENT_TYPE, kind).body(body)
    })
    .await
}

async fn send(
    http: &HttpClients,
    url: &str,
    within: Duration,
    request: impl FnOnce(&Client, Url) -> RequestBuilder,
) -> Result<Answer, TransportError> {
    let url = Url::parse(url).expect("a constant address");
    let proxied = proxy_for(&url)?.is_some();
    Answer::of(request(http.outside()?, url), proxied, Some(within)).await
}
