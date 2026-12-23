use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use puripuly_catalog::{Diagnostic, Event as Happened};
use puripuly_host::{Claim, Failures, State};
use puripuly_messages::Map;
use puripuly_secrets::SecretStore;
use puripuly_settings::Settings;
use puripuly_translation::extension::Extensions;
use puripuly_view::{Evidence, ManagedKey, ManagedKeys, Stored, environment_names, stored_names};

use crate::core::{Begin, Shared};
use crate::edits;
use crate::publish::{avatar, models};
use crate::runtime::{Notice, Runtime};
use crate::service::{self, Account};
use crate::work::Managed;

pub struct Opening {
    pub instance_id: String,
    pub attended: bool,
    pub first_run: bool,
    pub settings_path: PathBuf,
    pub log_directory: PathBuf,
    pub extensions_directory: PathBuf,
    pub settings: Settings,
    pub secrets: SecretStore,
    pub state: State,
    pub failures: Failures,
}

pub struct Control<R> {
    pub(crate) shared: Arc<Shared<R>>,
}

impl<R> Clone for Control<R> {
    fn clone(&self) -> Self {
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl Opening {
    pub fn of(
        claim: &Claim,
        settings: Settings,
        first_run: bool,
        secrets: SecretStore,
        extensions_directory: PathBuf,
    ) -> Self {
        Self {
            instance_id: claim.instance_id().to_owned(),
            attended: claim.attended(),
            first_run,
            settings_path: claim.settings().to_owned(),
            log_directory: claim.log().directory().to_owned(),
            extensions_directory,
            settings,
            secrets,
            state: claim.state(),
            failures: claim.failures(),
        }
    }
}

impl<R: Runtime> Control<R> {
    pub async fn start(opening: Opening, runtime: R) -> Self {
        let Opening {
            instance_id,
            attended,
            first_run,
            settings_path,
            log_directory,
            extensions_directory,
            mut settings,
            secrets,
            state,
            failures,
        } = opening;
        if let Some(avatar) = avatar(&settings, (false, false), false, false) {
            runtime.show_avatar(avatar);
        }
        let directory = extensions_directory.clone();
        let extensions =
            match tokio::task::spawn_blocking(move || Extensions::load(&directory)).await {
                Ok(Ok(extensions)) => extensions,
                Ok(Err(_)) | Err(_) => {
                    failures.report(&Failure::new(
                        "extensions",
                        "load",
                        "extensions_unreadable",
                        FailureCategory::Persistence,
                    ));
                    Extensions::default()
                }
            };
        let evidence = inspect(&settings, &secrets, &extensions, &failures).await;
        if let Some(seeded) = edits::seeded(&settings, &evidence) {
            let (path, written) = (settings_path.clone(), seeded.clone());
            let saved =
                tokio::task::spawn_blocking(move || puripuly_settings::save(&path, &written)).await;
            match saved {
                Ok(Ok(())) => settings = seeded,
                Ok(Err(error)) => {
                    failures.report(&error.failure());
                }
                Err(_) => {}
            }
        }
        let begin = Begin {
            instance: instance_id,
            attended,
            first_run,
            log_directory: log_directory.display().to_string(),
            settings_path,
            extensions_directory,
            settings,
            evidence,
            extensions,
            secrets,
            published: state,
            failures,
        };
        let shared = Shared::new(begin, runtime);
        for failure in shared.activate(true).await.failures {
            shared.failures.report(&failure);
        }
        shared.publish_first();
        let looking = shared.clone();
        shared.spawn(async move { looking.look_for_devices().await });
        shared.spawn(shared.clone().keep_published());
        Self { shared }
    }

    pub fn notice(&self, notice: Notice) {
        self.shared.heard(notice);
    }

    pub fn failure_recorded(&self, record: Map) {
        let failure = Diagnostic(record);
        self.shared
            .change(|core| core.events.publish(Happened::Log { failure: &failure }));
    }

    pub async fn stop_requested(&self) {
        let mut asked = self.shared.stop_asked.subscribe();
        let _ = asked.wait_for(|asked| *asked).await;
    }

    pub async fn close(&self) {
        self.shared.close().await;
    }
}

async fn inspect(
    settings: &Settings,
    secrets: &SecretStore,
    extensions: &Extensions,
    failures: &Failures,
) -> Evidence {
    let mut evidence = Evidence {
        extensions: Some(edits::extensions(&extensions.loaded)),
        models: models(&Default::default(), &Default::default()),
        ..Evidence::default()
    };
    let names = stored_names().map(str::to_owned).chain(
        extensions
            .loaded
            .iter()
            .flat_map(|extension| extension.secret_keys().map(|(_, name)| name)),
    );
    for (name, presence) in secrets.presence(names).await {
        match presence {
            Ok(presence) if presence.stored => {
                evidence.keys.stored.insert(name, Stored::Present);
            }
            Ok(_) => {}
            Err(failure) => {
                failures.report(&failure);
                evidence.keys.stored.insert(name, Stored::Unreadable);
            }
        }
    }
    let given = |name: &&str| std::env::var(name).is_ok_and(|value| !value.trim().is_empty());
    evidence.keys.environment = environment_names()
        .filter(given)
        .map(str::to_owned)
        .collect();
    evidence.managed = ManagedKeys {
        discord: service::managed_key(settings, secrets, Account::Discord).await,
        qq: service::managed_key(settings, secrets, Account::Qq).await,
    };
    evidence.accounts.managed = Account::of(&settings.intent.translation.connection)
        .is_some_and(|account| evidence.managed_key(account) == ManagedKey::Ready);
    evidence
}

pub(crate) fn time_of_day() -> String {
    let now = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    format!("{:02}:{:02}", now.wHour, now.wMinute)
}
