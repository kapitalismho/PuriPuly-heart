use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{HttpClients, TransportError};
use puripuly_settings::{Keeper, Settings};
use reqwest::header::CONTENT_TYPE;
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio::time::sleep;
use url::Url;

pub const SENDS_TELEMETRY: bool = match option_env!("PURIPULY_HEART_TELEMETRY_BUILD") {
    Some(value) => matches!(value.as_bytes(), b"1"),
    None => false,
};

const PATH: &str = "/v1/telemetry/app-active-day";
const TIMEOUT: Duration = Duration::from_secs(10);
const SECOND_TRY: Duration = Duration::from_secs(60);

pub struct Telemetry {
    pub clients: HttpClients,
    pub keeper: Keeper,
    pub settings: watch::Receiver<Arc<Settings>>,
}

enum Trouble {
    Sending(Failure),
    Saving(Failure),
}

impl Telemetry {
    pub async fn report_day(&self, failed: impl Fn(Failure)) {
        if SENDS_TELEMETRY {
            self.report(today, SECOND_TRY, failed).await;
        }
    }

    async fn report(
        &self,
        today: impl Fn() -> String,
        second_try: Duration,
        failed: impl Fn(Failure),
    ) {
        let day = today();
        let failure = match self.send(&day).await {
            Ok(()) => return,
            Err(Trouble::Saving(failure)) => return failed(failure),
            Err(Trouble::Sending(failure)) => failure,
        };
        failed(failure);
        sleep(second_try).await;
        if today() == day
            && let Err(Trouble::Sending(failure) | Trouble::Saving(failure)) = self.send(&day).await
        {
            failed(failure);
        }
    }

    async fn send(&self, day: &str) -> Result<(), Trouble> {
        let settings = self.settings.borrow().clone();
        let saved = &settings.state.telemetry;
        let Some(id) = &saved.anonymous_id else {
            return Ok(());
        };
        if !settings.intent.telemetry.enabled || saved.last_sent_date_utc.as_deref() == Some(day) {
            return Ok(());
        }
        let broker = &settings.intent.translation.openrouter_broker_base_url;
        self.ask(broker, id, day).await.map_err(Trouble::Sending)?;
        let sent = day.to_owned();
        let saving = self
            .keeper
            .keep(move |state| state.telemetry.last_sent_date_utc = Some(sent));
        match saving.await {
            Ok(_) => Ok(()),
            Err(cause) => Err(Trouble::Saving(
                Failure::new(
                    "telemetry",
                    "telemetry_persist",
                    "telemetry_persist_failed",
                    FailureCategory::Persistence,
                )
                .because(cause),
            )),
        }
    }

    async fn ask(&self, broker: &str, id: &str, day: &str) -> Result<(), Failure> {
        let url = Url::parse(broker.trim())
            .ok()
            .filter(|url| url.has_host() && url.path() == "/")
            .and_then(|url| url.join(PATH).ok())
            .ok_or_else(|| not_sent(FailureCategory::Configuration))?;
        let party = self.clients.first_party(&url).map_err(unreached)?;
        let lost = |error: reqwest::Error| unreached(party.error(&error));
        let body = json!({ "anonymous_id": id, "active_date_utc": day });
        let answer = party
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(TIMEOUT)
            .send()
            .await
            .map_err(lost)?;
        let status = answer.status();
        if !status.is_success() {
            return Err(Failure {
                status: Some(status.as_u16()),
                ..not_sent(FailureCategory::Provider)
            });
        }
        let answer = answer.bytes().await.map_err(lost)?;
        let accepted = serde_json::from_slice(&answer)
            .is_ok_and(|answer: Value| answer.get("ok") == Some(&Value::Bool(true)));
        if accepted {
            Ok(())
        } else {
            Err(not_sent(FailureCategory::Provider))
        }
    }
}

fn today() -> String {
    Timestamp::now().strftime("%Y-%m-%d").to_string()
}

fn unreached(error: TransportError) -> Failure {
    not_sent(match error {
        TransportError::Timeout => FailureCategory::Timeout,
        TransportError::Misconfigured(_) => FailureCategory::Configuration,
        _ => FailureCategory::Connectivity,
    })
    .with("network_error_kind", error.reason())
}

fn not_sent(category: FailureCategory) -> Failure {
    Failure::new(
        "telemetry",
        "telemetry_send",
        "telemetry_send_failed",
        category,
    )
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use serde::Deserialize;

    use super::*;
    use crate::stand_in::{Server, answer, exported, keeping};

    #[derive(Deserialize)]
    struct Case {
        enabled: bool,
        anonymous_id: Option<String>,
        last_sent: Option<String>,
        answers: Vec<(u16, String)>,
        asked: Vec<Asked>,
        waits: Vec<f64>,
        saved: Option<String>,
        failures: Vec<Logged>,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Asked {
        method: String,
        path: String,
        body: Value,
        agent: String,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Logged {
        operation: String,
        code: String,
        status: Option<u16>,
    }

    impl Asked {
        fn read(request: &str) -> Self {
            let (head, body) = request.split_once("\r\n\r\n").unwrap();
            let mut words = head.split(' ');
            let mut word = || words.next().unwrap().to_owned();
            let agent = head
                .lines()
                .find_map(|line| line.strip_prefix("user-agent: "));
            Self {
                method: word(),
                path: word(),
                body: serde_json::from_str(body).unwrap(),
                agent: agent.unwrap().split('/').next().unwrap().to_owned(),
            }
        }
    }

    async fn part(case: &Case) -> (Telemetry, watch::Receiver<Arc<Settings>>, Server) {
        let answers = case.answers.iter();
        let server = Server::start(
            answers
                .map(|(status, body)| answer(*status, body))
                .collect(),
        );
        let server = server.await;
        let mut settings = Settings::default();
        settings.intent.telemetry.enabled = case.enabled;
        settings.intent.translation.openrouter_broker_base_url = server.address.clone();
        settings.state.telemetry.anonymous_id = case.anonymous_id.clone();
        settings.state.telemetry.last_sent_date_utc = case.last_sent.clone();
        let (keeper, settings) = keeping(settings);
        let part = Telemetry {
            clients: HttpClients::new(),
            keeper,
            settings: settings.clone(),
        };
        (part, settings, server)
    }

    #[tokio::test]
    async fn a_day_is_reported_like_in_python() {
        for case in exported::<Vec<Case>>("telemetry.json") {
            let (part, settings, server) = part(&case).await;
            let failures = RefCell::new(Vec::new());
            let looked = RefCell::new(0);
            let today = || {
                *looked.borrow_mut() += 1;
                "2026-08-05".to_owned()
            };
            let failed = |failure: Failure| {
                failures.borrow_mut().push(Logged {
                    operation: failure.operation,
                    code: failure.code,
                    status: failure.status,
                });
            };
            part.report(today, Duration::ZERO, failed).await;
            let asked: Vec<Asked> = server
                .asked()
                .iter()
                .map(|text| Asked::read(text))
                .collect();
            assert_eq!(asked, case.asked);
            assert_eq!(looked.into_inner() - 1, case.waits.len());
            assert!(
                case.waits
                    .iter()
                    .all(|wait| *wait == SECOND_TRY.as_secs_f64())
            );
            assert_eq!(failures.into_inner(), case.failures);
            let saved = settings.borrow().state.telemetry.clone();
            assert_eq!(saved.last_sent_date_utc, case.saved);
            assert_eq!(saved.anonymous_id, case.anonymous_id);
        }
    }

    #[tokio::test]
    async fn the_second_try_is_dropped_on_the_next_day_and_after_an_opt_out() {
        for opts_out in [false, true] {
            let case = Case {
                enabled: true,
                anonymous_id: Some("id-1".to_owned()),
                last_sent: None,
                answers: vec![(503, String::new()), (200, "{\"ok\":true}".to_owned())],
                asked: Vec::new(),
                waits: Vec::new(),
                saved: None,
                failures: Vec::new(),
            };
            let (part, settings, server) = part(&case).await;
            let days = RefCell::new(vec!["2026-08-06", "2026-08-05"]);
            let today = || {
                let next = days.borrow_mut().pop().unwrap();
                if opts_out { "2026-08-05" } else { next }.to_owned()
            };
            let keeper = part.keeper.clone();
            let reporting = part.report(today, Duration::from_millis(300), |_| {});
            let opting = async {
                tokio::time::sleep(Duration::from_millis(100)).await;
                if opts_out {
                    let off = keeper.keep(|state| state.telemetry.anonymous_id = None);
                    off.await.unwrap();
                }
            };
            tokio::join!(reporting, opting);
            assert_eq!(server.asked().len(), 1);
            assert_eq!(settings.borrow().state.telemetry.last_sent_date_utc, None);
        }
    }

    #[tokio::test]
    async fn only_a_release_build_sends() {
        let mut cases = exported::<Vec<Case>>("telemetry.json");
        let case = cases.swap_remove(0);
        assert!(case.enabled && case.anonymous_id.is_some());
        let (part, settings, server) = part(&case).await;
        part.report_day(|failure| panic!("{failure}")).await;
        let released = option_env!("PURIPULY_HEART_TELEMETRY_BUILD") == Some("1");
        assert_eq!(server.asked().len(), usize::from(released));
        let saved = settings.borrow().state.telemetry.last_sent_date_utc.clone();
        assert_eq!(saved.is_some(), released);
    }
}
