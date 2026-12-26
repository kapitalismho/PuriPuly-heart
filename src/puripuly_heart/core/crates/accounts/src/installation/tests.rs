use puripuly_secrets::Secret;
use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::binding::Binding;
use crate::saved::binding_name;
use crate::stand_in::{Call, StandIn, keeper, old_identity, receipt, secrets};

const OLD_KEY: &str = "managed_device_private_key";

struct Home {
    broker: StandIn,
    installation: Installation,
    saved: Saved,
    configuration: watch::Sender<Configuration>,
    _folder: TempDir,
}

impl Home {
    async fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let secrets = secrets(&folder);
        let connection = ManagedConnection {
            installation_id: old_identity(&secrets).await,
            ..ManagedConnection::default()
        };
        let broker = StandIn::new().await;
        let configuration = watch::Sender::new(Configuration {
            broker: broker.origin.clone(),
            selected: None,
            model: String::new(),
            locale: "en".to_owned(),
        });
        let saved = Saved::new(keeper(connection.clone()).0, connection, secrets);
        Self {
            installation: Installation::new(
                saved.clone(),
                HttpClients::new(),
                configuration.clone(),
                true,
            ),
            broker,
            saved,
            configuration,
            _folder: folder,
        }
    }

    fn configure(&self, broker: &str) {
        self.configuration
            .send_modify(|configuration| configuration.broker = broker.to_owned());
    }

    async fn identity(&self) -> Result<Arc<ManagedIdentity>, Failure> {
        let origin = self.configuration.borrow().broker.clone();
        self.installation.identity(&origin).await
    }

    async fn rotated(
        &self,
        broker: &StandIn,
        status: &str,
    ) -> (Result<Arc<ManagedIdentity>, Failure>, Value) {
        tokio::join!(self.identity(), async {
            let call = broker.called().await;
            assert_eq!(call.path, "/v1/installation/rotate");
            let asked = call.body.clone();
            call.answer(200, &receipt(&asked, status)).await;
            asked
        })
    }

    async fn holds_the_old_key(&self) -> bool {
        let found = self.saved.secrets().get(OLD_KEY).await;
        found.unwrap().is_some()
    }
}

fn same_transition(asked: &[Value]) {
    for (index, one) in asked.iter().enumerate() {
        assert_eq!(one["operation_id"], asked[0]["operation_id"]);
        assert_eq!(one["new_public_key"], asked[0]["new_public_key"]);
        for other in &asked[..index] {
            assert_ne!(one["nonce"], other["nonce"]);
        }
    }
}

#[tokio::test]
async fn the_old_key_serves_only_the_configured_broker_until_it_is_replaced() {
    for provisional in ["unregistered", "replacement_bound"] {
        let home = Home::new().await;
        let other = StandIn::new().await;
        let refused = home.installation.identity(&other.origin).await;
        assert_eq!(refused.unwrap_err().code, REQUIRED);
        other.nobody_calls().await;
        home.broker.nobody_calls().await;

        let (identity, first) = home.rotated(&home.broker, provisional).await;
        let identity = identity.unwrap();
        assert_eq!(identity.algorithm(), "ml-dsa-44");
        assert_eq!(identity.public_key(), first["new_public_key"]);
        home.identity().await.unwrap();
        home.broker.nobody_calls().await;

        home.configure(&other.origin);
        let (busy, second) = home.rotated(&other, "legacy_busy").await;
        assert_eq!(busy.unwrap_err().code, BUSY);
        let (moved, third) = home.rotated(&other, "committed").await;
        assert_eq!(moved.unwrap().public_key(), identity.public_key());
        same_transition(&[first, second, third]);
        for origin in [&other.origin, &home.broker.origin] {
            home.configure(origin);
            home.identity().await.unwrap();
        }
        other.nobody_calls().await;
        home.broker.nobody_calls().await;
    }
}

#[tokio::test]
async fn only_an_exact_receipt_replaces_the_old_key() {
    let home = Home::new().await;
    type Spoiled = fn(&mut Value);
    let spoiled: [Spoiled; 7] = [
        |receipt| receipt["note"] = json!("more"),
        |receipt| receipt["note"] = json!("x".repeat(LONGEST_ANSWER)),
        |receipt| drop(receipt.as_object_mut().unwrap().remove("operation_id")),
        |receipt| receipt["operation_id"] = json!("different"),
        |receipt| receipt["installation_id"] = json!("different"),
        |receipt| receipt["device_public_key"] = json!("different"),
        |receipt| receipt["status"] = json!("done"),
    ];
    for (index, spoil) in spoiled.into_iter().enumerate() {
        let asking = home.identity();
        let (refused, ()) = tokio::join!(asking, async {
            let call = home.broker.called().await;
            let mut receipt = receipt(&call.body, "committed");
            spoil(&mut receipt);
            call.answer(200, &receipt).await;
        });
        assert_eq!(refused.unwrap_err().code, FAILED, "{index}");
        home.broker.nobody_calls().await;
    }
    for (headers, body, code, ray) in [
        (
            "cf-mitigated: challenge\r\ncf-ray: 1234567890abcdef-ICN\r\n",
            "",
            "edge_challenge",
            true,
        ),
        (
            "content-type: text/plain\r\n",
            "<html>private</html>",
            "unexpected_html",
            false,
        ),
        ("", "{\"error\":\"private\"}", FAILED, false),
    ] {
        let (refused, ()) = tokio::join!(home.identity(), async {
            home.broker
                .called()
                .await
                .answer_with(403, headers, body)
                .await;
        });
        let refused = refused.unwrap_err();
        assert_eq!((refused.code.as_str(), refused.status), (code, Some(403)));
        assert_eq!(refused.fields.contains_key("cf_ray"), ray);
        assert!(!format!("{refused:?}").contains("private"));
        home.broker.nobody_calls().await;
    }
    assert!(home.holds_the_old_key().await);
}

#[tokio::test]
async fn a_lost_answer_is_asked_for_once_more_with_the_same_operation() {
    let home = Home::new().await;
    let ask_twice = async |second: &str| {
        tokio::join!(home.identity(), async {
            let lost = home.broker.called().await;
            let mut asked = vec![lost.body.clone()];
            lost.break_off().await;
            let call = home.broker.called().await;
            asked.push(call.body.clone());
            let receipt = receipt(&asked[0], second);
            let status = if second.is_empty() { 503 } else { 200 };
            call.answer(status, &receipt).await;
            asked
        })
    };
    let (unknown, mut asked) = ask_twice("").await;
    assert_eq!(unknown.unwrap_err().code, UNAVAILABLE);
    home.broker.nobody_calls().await;
    assert!(home.holds_the_old_key().await);
    let (identity, again) = ask_twice("committed").await;
    asked.extend(again);
    same_transition(&asked);
    assert_eq!(identity.unwrap().public_key(), asked[0]["new_public_key"]);
    assert!(!home.holds_the_old_key().await);
}

#[tokio::test]
async fn an_answer_is_awaited_for_ten_seconds_and_a_missing_broker_not_at_all() {
    let home = Home::new().await;
    let asking = tokio::spawn({
        let (installation, origin) = (home.installation.clone(), home.broker.origin.clone());
        async move { installation.identity(&origin).await }
    });
    let _first: Call = home.broker.called().await;
    tokio::time::pause();
    let since = tokio::time::Instant::now();
    let unknown = asking.await.unwrap();
    let waited = since.elapsed();
    tokio::time::resume();
    assert_eq!(unknown.unwrap_err().code, UNAVAILABLE);
    assert_eq!(waited.as_secs().div_ceil(5) * 5, 20);

    home.configure("http://127.0.0.1:9");
    let missing = home.identity().await.unwrap_err();
    assert_eq!(missing.code, "installation_rotation_network_failure");
    assert_eq!(missing.fields["network_error_kind"], "network");
    assert!(home.holds_the_old_key().await);
}

#[tokio::test]
async fn an_old_key_may_be_busy_only_for_the_release_it_was_verified_for() {
    let home = Home::new().await;
    let retained = |saved: &mut ManagedConnection| saved.release_token = Some("release".to_owned());
    home.saved.change(retained).await.unwrap();
    for (token, code) in [("another", Some(BUSY)), ("release", None)] {
        let asking = home.installation.for_release(token);
        let (prepared, ()) = tokio::join!(asking, async {
            let call = home.broker.called().await;
            let receipt = receipt(&call.body, "legacy_busy");
            call.answer(200, &receipt).await;
        });
        match (prepared, code) {
            (Err(failure), Some(code)) => assert_eq!(failure.code, code),
            (Ok((_, identity)), None) => assert_eq!(identity.algorithm(), "ed25519"),
            _ => panic!("{token}"),
        }
    }
}

#[tokio::test]
async fn everyone_waits_as_long_as_the_broker_asked_one_to() {
    let home = Home::new().await;
    let (limited, ()) = tokio::join!(home.identity(), async {
        let call = home.broker.called().await;
        let error = json!({"error": {
            "code": "rate_limited",
            "class": "retryable",
            "retry_after_ms": 7000,
            "message": "private",
        }});
        call.answer_with(429, "retry-after: 99\r\n", &error.to_string())
            .await;
    });
    let limited = limited.unwrap_err();
    assert_eq!(
        (limited.status, limited.retry_after_ms),
        (Some(429), Some(7000))
    );
    let shared = home.installation.for_release("release").await;
    let left = shared.err().unwrap().retry_after_ms.unwrap();
    assert!((5000..=7000).contains(&left), "{left}");
    home.broker.nobody_calls().await;

    let until = |ms| Instant::now() + Duration::from_millis(ms);
    home.installation
        .0
        .turn
        .lock()
        .await
        .as_mut()
        .unwrap()
        .until = until(1000);
    let left = home.identity().await.unwrap_err().retry_after_ms.unwrap();
    assert!((1..=1000).contains(&left), "{left}");
    home.installation
        .0
        .turn
        .lock()
        .await
        .as_mut()
        .unwrap()
        .until = until(0);
    let (identity, _) = home.rotated(&home.broker, "committed").await;
    identity.unwrap();
}

#[tokio::test]
async fn an_unregistered_key_is_replaced_only_where_nothing_was_ever_claimed_with_it() {
    const KEY: &str = "sk-qq";
    let home = Home::new().await;
    let id = home.saved.connection().installation_id;
    let qq = |id: &str, reference: &str, key: &str| {
        let key = Secret::from(key.to_owned());
        Binding::new(Source::Qq, id, "operation", "delivery", reference, &key).text()
    };
    let exact = [
        (names::OPENROUTER_MANAGED_QQ, KEY.to_owned()),
        (binding_name(Source::Qq), qq(&id, "ref", KEY)),
    ];
    fn active(saved: &mut ManagedConnection) {
        saved.active_managed_credential_ref = Some("ref".to_owned());
    }
    type Edited = fn(&mut ManagedConnection);
    let mut cases: Vec<(_, Edited, Vec<_>, _)> = vec![
        ("nothing", |_| {}, vec![], false),
        ("exact", active, exact.to_vec(), false),
        (
            "claimed",
            |saved| {
                active(saved);
                saved.local_managed_claim_sources = vec![ClaimSource::Qq];
            },
            vec![],
            false,
        ),
        (
            "both claimed",
            |saved| {
                saved.local_managed_claim_sources = vec![ClaimSource::Discord, ClaimSource::Qq];
            },
            vec![],
            true,
        ),
        (
            "release",
            |saved| saved.release_token = Some("old".to_owned()),
            vec![],
            true,
        ),
        (
            "operation",
            |saved| {
                saved.pending_managed_operation_id = Some("operation".to_owned());
                saved.pending_managed_operation_source = Some("discord".to_owned());
            },
            vec![],
            true,
        ),
        (
            "operation at QQ",
            |saved| {
                saved.pending_managed_operation_id = Some("operation".to_owned());
                saved.pending_managed_operation_source = Some("qq".to_owned());
            },
            vec![],
            false,
        ),
        (
            "receipt",
            |saved| {
                saved.pending_delivery_ack_delivery_id = Some("delivery".to_owned());
            },
            vec![],
            true,
        ),
        (
            "receipt at QQ",
            |saved| {
                active(saved);
                saved.pending_delivery_ack_source = Some("qq".to_owned());
            },
            exact.to_vec(),
            true,
        ),
        ("unbound", active, exact[..1].to_vec(), true),
        (
            "letter of another",
            |saved| {
                active(saved);
                saved.founder_letter_seen_credential_ref = Some("older".to_owned());
            },
            exact.to_vec(),
            true,
        ),
    ];
    for (told, binding) in [
        ("older reference", qq(&id, "older", KEY)),
        ("another installation", qq("another", "ref", KEY)),
        ("another key", qq(&id, "ref", "sk-other")),
    ] {
        let secrets = vec![exact[0].clone(), (exact[1].0, binding)];
        cases.push((told, active, secrets, true));
    }
    for name in [
        names::OPENROUTER_MANAGED,
        names::OPENROUTER_MANAGED_BINDING,
        names::OPENROUTER_MANAGED_USER,
        names::OPENROUTER_MANAGED_USER_INSTALLATION,
    ] {
        cases.push((name, |_| {}, vec![(name, "kept".to_owned())], true));
    }
    for (told, edit, secrets, owns) in cases {
        let mut wanted = ManagedConnection {
            installation_id: id.clone(),
            ..ManagedConnection::default()
        };
        edit(&mut wanted);
        home.saved.change(|saved| *saved = wanted).await.unwrap();
        for (name, value) in &secrets {
            let value = Secret::from(value.clone());
            home.saved.secrets().set(name, value).await.unwrap();
        }
        let found = home.installation.0.owns_a_key().await.unwrap();
        for (name, _) in &secrets {
            home.saved.secrets().delete(name).await.unwrap();
        }
        assert_eq!(found, owns, "{told}");
    }

    let claimed = |saved: &mut ManagedConnection| {
        saved.local_managed_claim_sources = vec![ClaimSource::Discord];
    };
    home.saved.change(claimed).await.unwrap();
    let (refused, _) = home.rotated(&home.broker, "unregistered").await;
    assert_eq!(refused.unwrap_err().code, FAILED);
    assert!(home.holds_the_old_key().await);
}
