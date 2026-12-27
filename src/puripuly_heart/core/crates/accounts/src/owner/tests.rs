use std::sync::atomic::{AtomicBool, Ordering};

use puripuly_signin::loopback::{Loopback, Service};
use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::stand_in::{Call, StandIn, keeper, old_identity, receipt, secrets};

const NOBODY: &str = "http://127.0.0.1:9";

struct Home {
    accounts: AccountsHandle,
    reports: mpsc::UnboundedReceiver<Report>,
    secrets: SecretStore,
    refusing: Arc<AtomicBool>,
    _folder: TempDir,
}

impl Home {
    async fn new(
        selected: Source,
        broker: &str,
        openrouter: &str,
        kept: &[(&'static str, &str)],
        mut connection: ManagedConnection,
    ) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let secrets = secrets(&folder);
        connection.installation_id = old_identity(&secrets).await;
        for (name, value) in kept {
            let value = Secret::from((*value).to_owned());
            secrets.set(name, value).await.unwrap();
        }
        let (keeper, refusing) = keeper(connection.clone());
        let setup = Setup {
            configuration: configuration(broker, selected),
            connection,
            keeper,
            secrets: secrets.clone(),
            clients: HttpClients::new(),
            loopback_broker: true,
            open_page: |_| false,
        };
        let (accounts, reports) = start_with(setup, format!("{openrouter}/api/v1/key"));
        Self {
            accounts,
            reports,
            secrets,
            refusing,
            _folder: folder,
        }
    }

    async fn change(&self, edit: impl FnOnce(&mut ManagedConnection) + Send + 'static) {
        self.accounts.0.saved.change(edit).await.unwrap();
    }

    fn told(&mut self) -> Vec<&'static str> {
        std::iter::from_fn(|| self.reports.try_recv().ok())
            .map(|report| match report {
                Report::KeyChanged => "key changed",
                Report::TrialUsedUp => "used up",
                Report::Failed(_) => "failed",
            })
            .collect()
    }

    async fn holds(&self, name: &str) -> bool {
        self.secrets.get(name).await.unwrap().is_some()
    }
}

fn configuration(broker: &str, selected: Source) -> Configuration {
    Configuration {
        broker: broker.to_owned(),
        selected: Some(selected),
        model: "model".to_owned(),
        locale: "en".to_owned(),
    }
}

fn active(reference: &str) -> ManagedConnection {
    ManagedConnection {
        active_managed_credential_ref: Some(reference.to_owned()),
        ..ManagedConnection::default()
    }
}

async fn remaining(call: Call, usd: f64) {
    assert_eq!(call.path, "/api/v1/key");
    let body = json!({"data": {"limit": 0.07, "limit_remaining": usd}});
    call.answer(200, &body).await;
}

const QQ_KEY: [(&str, &str); 1] = [(names::OPENROUTER_MANAGED_QQ, "sk-qq")];

#[tokio::test]
async fn a_used_up_trial_is_announced_once_for_every_key() {
    let openrouter = StandIn::new().await;
    let mut home = Home::new(
        Source::Qq,
        NOBODY,
        &openrouter.origin,
        &QQ_KEY,
        active("one"),
    )
    .await;
    remaining(openrouter.called().await, 0.0007).await;
    assert!(home.accounts.first_check().await);
    assert_eq!(home.told(), ["used up"]);
    let status = home.accounts.watch().borrow().clone();
    assert_eq!(
        (status.trial, status.remaining_percent),
        (Trial::Exhausted, Some(1))
    );

    for (reference, told) in [("one", &[][..]), ("two", &["used up"])] {
        home.change(move |saved| {
            saved.active_managed_credential_ref = Some(reference.to_owned());
        })
        .await;
        let check = home.accounts.0.check_usage(true);
        let (usage, ()) = tokio::join!(check, async {
            remaining(openrouter.called().await, 0.0).await;
        });
        assert!(usage.unwrap().is_used_up());
        assert_eq!(home.told(), told, "{reference}");
    }
}

#[tokio::test]
async fn an_answer_about_a_key_that_is_no_longer_in_use_is_dropped() {
    for changed in ["reference", "installation", "account"] {
        let openrouter = StandIn::new().await;
        let mut home = Home::new(
            Source::Qq,
            NOBODY,
            &openrouter.origin,
            &QQ_KEY,
            active("old"),
        )
        .await;
        let call = openrouter.called().await;
        if changed == "account" {
            let other = configuration(NOBODY, Source::Discord);
            home.accounts.0.configuration.send_replace(other);
        } else {
            home.change(move |saved| match changed {
                "reference" => saved.active_managed_credential_ref = Some("new".to_owned()),
                _ => saved.installation_id = "new".to_owned(),
            })
            .await;
        }
        remaining(call, 0.0).await;
        assert!(!home.accounts.first_check().await, "{changed}");
        assert!(!home.told().contains(&"used up"), "{changed}");
        let status = home.accounts.watch().borrow().clone();
        assert_ne!(status.trial, Trial::Exhausted, "{changed}");
        assert_eq!(status.remaining_percent, None, "{changed}");
        assert!(!status.percent_is_stale, "{changed}");
    }
}

#[tokio::test]
async fn a_failed_check_never_uses_up_a_trial() {
    let openrouter = StandIn::new().await;
    let mut home = Home::new(
        Source::Qq,
        NOBODY,
        &openrouter.origin,
        &QQ_KEY,
        active("one"),
    )
    .await;
    openrouter.called().await.answer(401, &json!({})).await;
    assert!(!home.accounts.first_check().await);
    assert_eq!(home.told(), ["failed"]);
    let status = home.accounts.watch().borrow().clone();
    assert_eq!(status.trial, Trial::Active);
    assert_eq!(status.usage_failure.unwrap().code, "provider_auth_failed");
    let (refused, ()) = tokio::join!(home.accounts.refresh(), async {
        openrouter.called().await.break_off().await;
    });
    let failure = refused.unwrap_err().failure.unwrap();
    assert_eq!(failure.code, "provider_network_error");
    assert!(home.told().is_empty());
}

#[tokio::test]
async fn a_sign_out_that_cannot_be_saved_keeps_every_key() {
    let kept = [
        (names::OPENROUTER_MANAGED, "sk-discord"),
        (names::OPENROUTER_MANAGED_USER, "user"),
        (names::OPENROUTER_MANAGED_USER_INSTALLATION, "installation"),
    ];
    let home = Home::new(Source::Discord, NOBODY, NOBODY, &kept, active("one")).await;
    home.refusing.store(true, Ordering::Relaxed);
    let refused = home.accounts.sign_out(Source::Discord).await.unwrap_err();
    assert_eq!(refused.code, "persistence_failed");
    let reference = || {
        home.accounts
            .0
            .saved
            .connection()
            .active_managed_credential_ref
    };
    assert_eq!(reference().as_deref(), Some("one"));
    for (name, value) in kept {
        let found = home.secrets.get(name).await.unwrap();
        assert_eq!(found, Some(Secret::from(value.to_owned())), "{name}");
    }
    home.refusing.store(false, Ordering::Relaxed);
    home.accounts.sign_out(Source::Discord).await.unwrap();
    assert_eq!(reference(), None);
    for (name, _) in kept {
        assert!(!home.holds(name).await, "{name}");
    }
}

#[tokio::test]
async fn signing_out_of_the_other_account_leaves_the_one_in_use() {
    let discord = (names::OPENROUTER_MANAGED, "sk-discord");
    let kept = [discord, QQ_KEY[0]];
    let connection = ManagedConnection {
        active_managed_expires_at: Some("2100-01-01T00:00:00Z".to_owned()),
        founder_letter_seen_credential_ref: Some("one".to_owned()),
        ..active("one")
    };
    let home = Home::new(Source::Discord, NOBODY, NOBODY, &kept, connection).await;
    let before = home.accounts.0.saved.connection();
    home.accounts.sign_out(Source::Qq).await.unwrap();
    assert!(home.holds(discord.0).await && !home.holds(QQ_KEY[0].0).await);
    assert!(home.accounts.0.saved.connection() == before);

    home.change(|saved| saved.pending_delivery_ack_source = Some("discord".to_owned()))
        .await;
    let refused = home.accounts.sign_out(Source::Discord).await.unwrap_err();
    assert_eq!(refused.code, "resolve_pending_managed_authorization");
    assert!(home.holds(discord.0).await);
}

#[tokio::test]
async fn a_lost_qq_answer_is_still_a_network_failure_when_the_broker_never_heard_of_it() {
    let broker = StandIn::new().await;
    let none = ManagedConnection::default();
    let home = Home::new(Source::Qq, &broker.origin, NOBODY, &[], none).await;
    let signing = home.accounts.sign_in(SignIn::Qq {
        identity: "identity".to_owned(),
        credential: "credential".to_owned(),
    });
    let (refused, ()) = tokio::join!(signing, async {
        let asked = broker.called().await;
        assert_eq!(asked.path, "/v1/auth/qq/assert");
        asked.break_off().await;
        let asked = broker.called().await;
        assert_eq!(
            asked.path,
            "/v1/providers/openrouter/managed-operation/status"
        );
        let unknown = json!({"ok": false, "code": "invalid_request"});
        asked.answer(404, &unknown).await;
    });
    let refused = refused.unwrap_err();
    assert_eq!(refused.message.unwrap().id, "qq_auth.error.network_network");
    let saved = home.accounts.0.saved.connection();
    assert_eq!(saved.pending_managed_operation_id, None);
    assert!(!home.holds(names::OPENROUTER_MANAGED_RESUME_TOKEN).await);
}

#[tokio::test]
async fn discord_cannot_sign_in_while_other_programs_hold_every_port() {
    let _held: Vec<_> = (0..3)
        .map_while(|_| Loopback::bind(Service::Discord, "en").ok())
        .collect();
    let broker = StandIn::new().await;
    let none = ManagedConnection::default();
    let home = Home::new(Source::Discord, &broker.origin, NOBODY, &[], none).await;
    let signing = home.accounts.sign_in(SignIn::Discord {
        open_browser: false,
    });
    let (refused, ()) = tokio::join!(signing, async {
        let asked = broker.called().await;
        assert_eq!(asked.path, "/v1/installation/rotate");
        let receipt = receipt(&asked.body, "committed");
        asked.answer(200, &receipt).await;
    });
    let id = refused.unwrap_err().message.unwrap().id;
    assert_eq!(id, "discord_auth.error.loopback_unavailable");
    broker.nobody_calls().await;
}

#[tokio::test]
async fn an_old_release_ends_and_a_new_sign_in_is_asked_for() {
    let broker = StandIn::new().await;
    let old = ManagedConnection {
        release_token: Some("release".to_owned()),
        release_token_expires_at: Some("2026-04-08T06:15:00.000Z".to_owned()),
        verified_hardware_hash: Some("hardware".to_owned()),
        verified_hardware_hash_salt_version: Some(1),
        ..ManagedConnection::default()
    };
    let home = Home::new(Source::Discord, &broker.origin, NOBODY, &[], old).await;
    let installation_id = home.accounts.0.saved.connection().installation_id;
    for text in [
        "managed_release.restart",
        "discord_auth.error.action_required",
    ] {
        let refused = home.accounts.prepare().await.unwrap_err();
        assert_eq!(refused.message.unwrap().id, text);
        let left = ManagedConnection {
            installation_id: installation_id.clone(),
            ..ManagedConnection::default()
        };
        assert!(home.accounts.0.saved.connection() == left, "{text}");
    }
    broker.nobody_calls().await;
}
