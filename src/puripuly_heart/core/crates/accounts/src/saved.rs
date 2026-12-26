use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Failure, FailureCategory};
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_settings::{Keeper, ManagedConnection};

use crate::Source;
use crate::binding::Binding;
use crate::machine::{Kept, Reading, Slot, Write};

const LETTER_SEEN: &str = "managed_letter_save_failed";

#[derive(Clone)]
pub struct Saved(Arc<Shared>);

struct Shared {
    keeper: Keeper,
    connection: Mutex<ManagedConnection>,
    order: tokio::sync::Mutex<()>,
    secrets: SecretStore,
}

pub fn key_name(source: Source) -> &'static str {
    match source {
        Source::Discord => names::OPENROUTER_MANAGED,
        Source::Qq => names::OPENROUTER_MANAGED_QQ,
    }
}

pub fn binding_name(source: Source) -> &'static str {
    match source {
        Source::Discord => names::OPENROUTER_MANAGED_BINDING,
        Source::Qq => names::OPENROUTER_MANAGED_QQ_BINDING,
    }
}

pub fn ack_token_name(source: Source) -> &'static str {
    match source {
        Source::Discord => names::OPENROUTER_MANAGED_DELIVERY_ACK,
        Source::Qq => names::OPENROUTER_MANAGED_QQ_DELIVERY_ACK,
    }
}

impl Saved {
    pub fn new(keeper: Keeper, connection: ManagedConnection, secrets: SecretStore) -> Self {
        Self(Arc::new(Shared {
            keeper,
            connection: Mutex::new(connection),
            order: tokio::sync::Mutex::new(()),
            secrets,
        }))
    }

    pub fn secrets(&self) -> &SecretStore {
        &self.0.secrets
    }

    pub fn connection(&self) -> ManagedConnection {
        let connection = self.0.connection.lock();
        connection.unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub async fn change(
        &self,
        edit: impl FnOnce(&mut ManagedConnection) + Send + 'static,
    ) -> Result<(), Failure> {
        let shared = Arc::clone(&self.0);
        let saving = tokio::spawn(async move {
            let _order = shared.order.lock().await;
            let kept = shared
                .keeper
                .keep(|state| edit(&mut state.managed_connection))
                .await?;
            let mut connection = shared
                .connection
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            connection.clone_from(&kept.state.managed_connection);
            Ok(())
        });
        saving.await.unwrap_or_else(|_| Err(stopped()))
    }

    pub async fn mark_letter_seen(&self) -> Result<(), Failure> {
        self.change(|saved| {
            saved
                .founder_letter_seen_credential_ref
                .clone_from(&saved.active_managed_credential_ref);
        })
        .await
        .map_err(|cause| {
            let category = FailureCategory::Persistence;
            Failure::new("managed_usage", "mark_letter_seen", LETTER_SEEN, category).because(cause)
        })
    }

    pub async fn find(&self, name: &str) -> Result<Option<Secret>, Failure> {
        let found = self.0.secrets.get(name).await?;
        Ok(found.filter(|secret| !secret.is_blank()))
    }

    pub async fn read(&self) -> (Kept, Option<Failure>) {
        let mut unreadable = None;
        let kept = Kept {
            saved: self.connection(),
            resume_token: filled(
                self.reading(names::OPENROUTER_MANAGED_RESUME_TOKEN, &mut unreadable)
                    .await,
            ),
            discord: self.slot(Source::Discord, &mut unreadable).await,
            qq: self.slot(Source::Qq, &mut unreadable).await,
        };
        (kept, unreadable)
    }

    async fn slot(&self, source: Source, unreadable: &mut Option<Failure>) -> Slot {
        Slot {
            key: filled(self.reading(key_name(source), unreadable).await),
            binding: match self.reading(binding_name(source), unreadable).await {
                Reading::Found(text) => Reading::Found(Binding::parse(text.expose())),
                Reading::Missing => Reading::Missing,
                Reading::Unreadable => Reading::Unreadable,
            },
            ack_token: filled(self.reading(ack_token_name(source), unreadable).await),
        }
    }

    async fn reading(&self, name: &str, unreadable: &mut Option<Failure>) -> Reading<Secret> {
        self.0.secrets.get(name).await.map_or_else(
            |failure| {
                *unreadable = Some(failure.with("secret_key", name));
                Reading::Unreadable
            },
            Reading::from,
        )
    }

    pub async fn write(&self, write: Write) -> Result<(), Failure> {
        let (name, value) = match write {
            Write::Settings(edit) => return self.change(|saved| edit.apply(saved)).await,
            Write::ResumeToken(token) => (names::OPENROUTER_MANAGED_RESUME_TOKEN, token),
            Write::Key(source, key) => (key_name(source), key),
            Write::Binding(source, binding) => (
                binding_name(source),
                binding.map(|binding| Secret::from(binding.text())),
            ),
            Write::AckToken(source, token) => (ack_token_name(source), token),
            Write::User {
                user,
                installation_id,
            } => {
                self.put(names::OPENROUTER_MANAGED_USER, Some(user.into()))
                    .await?;
                let installation = Some(installation_id.into());
                return self
                    .put(names::OPENROUTER_MANAGED_USER_INSTALLATION, installation)
                    .await;
            }
        };
        self.put(name, value).await
    }

    async fn put(&self, name: &str, value: Option<Secret>) -> Result<(), Failure> {
        let secrets = &self.0.secrets;
        let Some(value) = value else {
            return secrets.delete(name).await;
        };
        secrets.set(name, value.clone()).await?;
        if secrets.get(name).await?.as_ref() == Some(&value) {
            return Ok(());
        }
        let category = FailureCategory::Persistence;
        let failure = Failure::new("secret_store", "set", "secret_write_unverified", category);
        Err(failure.with("secret_key", name))
    }
}

fn filled(reading: Reading<Secret>) -> Reading<Secret> {
    match reading {
        Reading::Found(secret) if secret.is_blank() => Reading::Missing,
        reading => reading,
    }
}

pub fn stopped() -> Failure {
    let category = FailureCategory::Internal;
    Failure::new("managed_auth", "run", "managed_auth_stopped", category)
}
