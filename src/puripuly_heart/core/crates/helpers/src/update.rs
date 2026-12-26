use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{HttpClients, TransportError, proxy_for};
use reqwest::header::{ACCEPT, LOCATION};
use serde::Deserialize;
use url::Url;

const LATEST: &str = "https://api.github.com/repos/kapitalismho/PuriPuly-heart/releases/latest";
const PAGE: &str = "https://github.com/kapitalismho/PuriPuly-heart/releases/latest";
const TIMEOUT: Duration = Duration::from_secs(5);
const MOST_REDIRECTS: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    pub version: String,
    pub url: String,
    pub notes: String,
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    body: Option<String>,
    #[serde(default)]
    assets: Vec<Asset>,
}

#[derive(Deserialize)]
struct Asset {
    #[serde(default)]
    name: String,
    browser_download_url: Option<String>,
}

pub async fn look_for_update(clients: &HttpClients) -> Result<Option<Update>, Failure> {
    look_at(clients, LATEST, env!("CARGO_PKG_VERSION")).await
}

async fn look_at(
    clients: &HttpClients,
    address: &str,
    current: &str,
) -> Result<Option<Update>, Failure> {
    let mut url = Url::parse(address).map_err(|_| unchecked(FailureCategory::Configuration))?;
    let client = clients.outside().map_err(unreached)?;
    for _ in 0..=MOST_REDIRECTS {
        let proxied = proxy_for(&url).map_err(unreached)?.is_some();
        let lost = |error: reqwest::Error| unreached(TransportError::of(&error, proxied));
        let answer = client
            .get(url.clone())
            .header(ACCEPT, "application/vnd.github.v3+json")
            .timeout(TIMEOUT)
            .send()
            .await
            .map_err(lost)?;
        let status = answer.status();
        let moved = answer
            .headers()
            .get(LOCATION)
            .filter(|_| status.is_redirection())
            .and_then(|to| url.join(to.to_str().ok()?).ok());
        if let Some(moved) = moved {
            url = moved;
            continue;
        }
        let refused = || Failure {
            status: Some(status.as_u16()),
            ..unchecked(FailureCategory::Provider)
        };
        if status != 200 {
            return Err(refused());
        }
        let answer = answer.bytes().await.map_err(lost)?;
        return newer(current, &answer).ok_or_else(refused);
    }
    Err(unchecked(FailureCategory::Provider))
}

fn newer(current: &str, answer: &[u8]) -> Option<Option<Update>> {
    let release: Release = serde_json::from_slice(answer).ok()?;
    let version = release.tag_name.trim_start_matches('v');
    if !is_version(version) {
        return None;
    }
    if numbers(version).le(numbers(current)) {
        return Some(None);
    }
    let download = release
        .assets
        .into_iter()
        .find(|asset| asset.name.ends_with(".exe") || asset.name.ends_with(".zip"))
        .and_then(|asset| asset.browser_download_url);
    Some(Some(Update {
        version: version.to_owned(),
        url: download.unwrap_or_else(|| PAGE.to_owned()),
        notes: release.body.unwrap_or_default(),
    }))
}

fn is_version(text: &str) -> bool {
    let (numbers, label) = match text.split_once('-') {
        Some((numbers, label)) => (numbers, Some(label)),
        None => (text, None),
    };
    numbers
        .split('.')
        .all(|number| !number.is_empty() && number.bytes().all(|digit| digit.is_ascii_digit()))
        && label.is_none_or(|label| {
            !label.is_empty()
                && label
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        })
}

fn numbers(version: &str) -> impl Iterator<Item = u128> {
    version.split('.').map(|part| {
        let number = part.split('-').next().unwrap_or_default();
        number.parse().unwrap_or(0)
    })
}

fn unreached(error: TransportError) -> Failure {
    unchecked(match error {
        TransportError::Timeout => FailureCategory::Timeout,
        TransportError::Misconfigured(_) => FailureCategory::Configuration,
        _ => FailureCategory::Connectivity,
    })
    .with("network_error_kind", error.reason())
}

fn unchecked(category: FailureCategory) -> Failure {
    Failure::new("updater", "update_check", "updater_check_failed", category)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stand_in::{Server, answer, exported};

    #[derive(Deserialize)]
    struct Case {
        status: u16,
        body: String,
        update: Option<Expected>,
        failure: Option<Logged>,
    }

    #[derive(Deserialize)]
    struct Expected {
        version: String,
        download_url: String,
        release_notes: String,
    }

    #[derive(Deserialize)]
    struct Logged {
        operation: String,
        code: String,
        status: Option<u16>,
    }

    #[tokio::test]
    async fn an_answer_of_github_means_what_it_means_in_python() {
        let clients = HttpClients::new();
        for case in exported::<Vec<Case>>("update.json") {
            let server = Server::start(vec![answer(case.status, &case.body)]).await;
            let found = look_at(&clients, &server.address, "2.14.0").await;
            match (found, case.failure) {
                (Ok(found), None) => assert_eq!(
                    found,
                    case.update.map(|update| Update {
                        version: update.version,
                        url: update.download_url,
                        notes: update.release_notes,
                    }),
                    "{}",
                    case.body
                ),
                (Err(failure), Some(logged)) => assert_eq!(
                    (failure.operation, failure.code, failure.status),
                    (logged.operation, logged.code, logged.status)
                ),
                (found, _) => panic!("{found:?} for {}", case.body),
            }
            let asked = server.asked().remove(0).to_lowercase();
            assert!(asked.contains("\r\naccept: application/vnd.github.v3+json\r\n"));
        }
    }

    #[tokio::test]
    async fn a_renamed_repository_is_followed_and_a_silent_one_is_a_failure() {
        let clients = HttpClients::new();
        let release = "{\"tag_name\":\"v99.0.0\"}";
        let there = Server::start(vec![answer(200, release)]).await;
        let to = &there.address;
        let moved = format!(
            "HTTP/1.1 301 Moved\r\nconnection: close\r\nlocation: {to}/new\r\ncontent-length: 0\r\n\r\n"
        );
        let here = Server::start(vec![moved]).await;
        let found = look_at(&clients, &here.address, "2.14.0")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (found.version.as_str(), found.url.as_str()),
            ("99.0.0", PAGE)
        );
        assert!(there.asked()[0].starts_with("GET /new "));

        let gone = look_at(&clients, "http://127.0.0.1:1", "2.14.0")
            .await
            .unwrap_err();
        assert_eq!(gone.category, FailureCategory::Connectivity);
        assert_eq!(gone.status, None);
    }
}
