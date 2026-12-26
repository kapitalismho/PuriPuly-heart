use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
};

use puripuly_base::{Failure, FailureCategory};
use tokio::sync::oneshot;

use crate::{
    IdentityState, ManagedIdentity, Rotation, SavedIdentity, Secret,
    credentials::{CredentialManager, ServiceLock},
    encrypted_file::{EncryptedFile, FileLock},
    entries::{self, Entries},
    failure,
    identity::{self, rotation},
    names,
};

const SERVICE: &str = "puripuly-heart";
const PASSPHRASE: &str = "PURIPULY_HEART_SECRETS_PASSPHRASE";

#[derive(Clone, Debug)]
pub enum Backend {
    CredentialManager { service: String },
    EncryptedFile { path: PathBuf, passphrase: Secret },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Presence {
    pub stored: bool,
}

#[derive(Debug)]
#[must_use = "the earlier secret is lost once this is dropped"]
pub struct Previous {
    name: String,
    value: Option<Secret>,
    written: Option<Secret>,
}

#[derive(Clone)]
pub struct SecretStore {
    jobs: mpsc::Sender<Job>,
}

type Job = Box<dyn FnOnce(&mut Keeper) + Send>;

struct Keeper {
    backend: Result<Backend, Failure>,
    vault: Option<Vault>,
}

enum Vault {
    Credentials(CredentialManager),
    File(EncryptedFile),
}

enum IdentityLock {
    Credentials { _lock: ServiceLock },
    File { _lock: FileLock },
}

impl Backend {
    pub fn from_settings(
        settings: &Path,
        backend: &str,
        encrypted_file: &str,
    ) -> Result<Self, Failure> {
        let unusable = |code| Err(failure("open", code, FailureCategory::Configuration));
        match backend {
            "keyring" => Ok(Self::CredentialManager {
                service: SERVICE.to_owned(),
            }),
            "encrypted_file" => match std::env::var(PASSPHRASE) {
                Ok(passphrase) if !passphrase.is_empty() => Ok(Self::EncryptedFile {
                    path: settings
                        .parent()
                        .unwrap_or(Path::new(""))
                        .join(encrypted_file),
                    passphrase: passphrase.into(),
                }),
                _ => unusable("secret_store_passphrase_missing"),
            },
            _ => unusable("secret_store_backend_unsupported"),
        }
    }
}

impl SecretStore {
    pub fn open(settings: &Path, backend: &str, encrypted_file: &str) -> Self {
        Self::start(Backend::from_settings(settings, backend, encrypted_file))
    }

    pub fn with_backend(backend: Backend) -> Self {
        Self::start(Ok(backend))
    }

    fn start(backend: Result<Backend, Failure>) -> Self {
        let (jobs, waiting) = mpsc::channel::<Job>();
        thread::Builder::new()
            .name("secrets".to_owned())
            .spawn(move || {
                let mut keeper = Keeper {
                    backend,
                    vault: None,
                };
                while let Ok(job) = waiting.recv() {
                    job(&mut keeper);
                }
            })
            .expect("Windows starts a thread");
        Self { jobs }
    }

    pub async fn get(&self, name: &str) -> Result<Option<Secret>, Failure> {
        let name = name.to_owned();
        self.run(move |keeper| keeper.with(|entries| entries::find(entries, &name)))
            .await
    }

    pub async fn usable(&self, name: &str) -> Result<Option<Secret>, Failure> {
        Ok(self.get(name).await?.or_else(|| from_environment(name)))
    }

    pub async fn presence(
        &self,
        names: impl IntoIterator<Item = String>,
    ) -> BTreeMap<String, Result<Presence, Failure>> {
        let names: Vec<String> = names.into_iter().collect();
        let asked = names.clone();
        let read = self
            .run(move |keeper| {
                keeper
                    .with(|entries| Ok(asked.iter().map(|name| presence(entries, name)).collect()))
            })
            .await;
        match read {
            Ok(found) => names.into_iter().zip::<Vec<_>>(found).collect(),
            Err(failure) => names
                .into_iter()
                .map(|name| (name, Err(failure.clone())))
                .collect(),
        }
    }

    pub async fn set(&self, name: &str, value: Secret) -> Result<(), Failure> {
        let name = name.to_owned();
        self.run(move |keeper| keeper.with(|entries| entries.set(&name, &value)))
            .await
    }

    pub async fn delete(&self, name: &str) -> Result<(), Failure> {
        let name = name.to_owned();
        self.run(move |keeper| keeper.with(|entries| entries.delete(&name)))
            .await
    }

    pub async fn replace(&self, name: &str, value: Option<Secret>) -> Result<Previous, Failure> {
        let name = name.to_owned();
        self.run(move |keeper| {
            keeper.with(|entries| {
                let previous = entries.get(&name)?;
                replace(entries, name, value, previous)
            })
        })
        .await
    }

    pub async fn replace_if_current(
        &self,
        name: &str,
        value: Option<Secret>,
        expected: Option<Secret>,
    ) -> Result<Option<Previous>, Failure> {
        let name = name.to_owned();
        self.run(move |keeper| {
            keeper.with(|entries| {
                let previous = entries::find(entries, &name)?;
                if previous != expected {
                    return Ok(None);
                }
                replace(entries, name, value, previous).map(Some)
            })
        })
        .await
    }

    pub async fn restore(&self, previous: Previous) -> Result<(), Failure> {
        let Previous {
            name,
            value,
            written,
        } = previous;
        self.run(move |keeper| {
            keeper.with(|entries| {
                if entries.get(&name)? != written {
                    return Err(failure(
                        "restore",
                        "secret_changed",
                        FailureCategory::Persistence,
                    ));
                }
                entries::put(entries, &name, value.as_ref())
            })
        })
        .await
    }

    pub async fn identity(&self, saved: SavedIdentity) -> Result<IdentityState, Failure> {
        self.run(move |keeper| keeper.with_identity(|entries| identity::read(&saved, entries)))
            .await
    }

    pub async fn create_identity(&self, saved: SavedIdentity) -> Result<ManagedIdentity, Failure> {
        self.run(move |keeper| keeper.with_identity(|entries| identity::create(&saved, entries)))
            .await
    }

    pub async fn begin_rotation(
        &self,
        saved: SavedIdentity,
        broker: &str,
    ) -> Result<Option<Rotation>, Failure> {
        let broker = broker.to_owned();
        self.run(move |keeper| {
            keeper.with_identity(|entries| Ok(rotation::begin(&saved, &broker, entries)?))
        })
        .await
    }

    pub async fn finish_rotation(
        &self,
        saved: SavedIdentity,
        rotation: Rotation,
        provisional_for: Option<&str>,
    ) -> Result<ManagedIdentity, Failure> {
        let broker = provisional_for.map(str::to_owned);
        self.run(move |keeper| {
            keeper.with_identity(|entries| {
                Ok(rotation::finish(
                    &saved,
                    rotation,
                    broker.as_deref(),
                    entries,
                )?)
            })
        })
        .await
    }

    async fn run<R: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Keeper) -> Result<R, Failure> + Send + 'static,
    ) -> Result<R, Failure> {
        let stopped = || failure("run", "secret_store_stopped", FailureCategory::Internal);
        let (answer, answered) = oneshot::channel();
        self.jobs
            .send(Box::new(move |keeper| {
                let _ = answer.send(work(keeper));
            }))
            .map_err(|_| stopped())?;
        answered.await.map_err(|_| stopped())?
    }
}

impl Keeper {
    fn vault(&mut self) -> Result<&mut Vault, Failure> {
        let vault = match self.vault.take() {
            Some(vault) => vault,
            None => {
                let mut vault = Vault::open(self.backend.clone()?)?;
                vault.with(entries::unify_gemini)?;
                vault
            }
        };
        Ok(self.vault.insert(vault))
    }

    fn with<R>(
        &mut self,
        work: impl FnOnce(&mut dyn Entries) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        self.vault()?.with(work)
    }

    fn with_identity<R>(
        &mut self,
        work: impl FnOnce(&mut dyn Entries) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        let vault = self.vault()?;
        let _lock = vault.lock_identity()?;
        vault.with(work)
    }
}

impl Vault {
    fn open(backend: Backend) -> Result<Self, Failure> {
        Ok(match backend {
            Backend::CredentialManager { service } => {
                Self::Credentials(CredentialManager::open(&service)?)
            }
            Backend::EncryptedFile { path, passphrase } => {
                Self::File(EncryptedFile::open(path, passphrase)?)
            }
        })
    }

    fn with<R>(
        &mut self,
        work: impl FnOnce(&mut dyn Entries) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        match self {
            Self::Credentials(manager) => work(&mut manager.lock()?),
            Self::File(file) => work(&mut file.lock()?),
        }
    }

    fn lock_identity(&self) -> Result<IdentityLock, Failure> {
        Ok(match self {
            Self::Credentials(manager) => IdentityLock::Credentials {
                _lock: manager.lock_identity()?,
            },
            Self::File(file) => IdentityLock::File {
                _lock: file.lock_identity()?,
            },
        })
    }
}

fn presence(entries: &mut dyn Entries, name: &str) -> Result<Presence, Failure> {
    Ok(Presence {
        stored: entries::filled(entries, name)?.is_some(),
    })
}

fn replace(
    entries: &mut dyn Entries,
    name: String,
    value: Option<Secret>,
    previous: Option<Secret>,
) -> Result<Previous, Failure> {
    if let Err(failure) = entries::put(entries, &name, value.as_ref()) {
        return Err(match entries::put(entries, &name, previous.as_ref()) {
            Ok(()) => failure,
            Err(lost) => failure.because(lost),
        });
    }
    Ok(Previous {
        name,
        value: previous,
        written: value,
    })
}

fn from_environment(name: &str) -> Option<Secret> {
    names::environment(name)
        .iter()
        .filter_map(|variable| std::env::var(variable).ok())
        .find(|value| !value.is_empty())
        .map(Secret::from)
}
