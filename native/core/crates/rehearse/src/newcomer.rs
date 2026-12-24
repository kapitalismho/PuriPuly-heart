use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use puripuly_relay::{Answering, Installation};
use puripuly_secrets::{Backend, ManagedIdentity, SavedIdentity, SecretStore};
use url::Url;

pub struct Newcomer(Arc<ManagedIdentity>);

impl Newcomer {
    pub async fn arrive() -> Result<Self, Failure> {
        let homeless = |_| {
            let category = FailureCategory::Internal;
            Failure::new("rehearse", "open", "no_temporary_folder", category)
        };
        let folder = tempfile::tempdir().map_err(homeless)?;
        let store = SecretStore::with_backend(Backend::EncryptedFile {
            path: folder.path().join("secrets.json"),
            passphrase: "rehearsal".to_owned().into(),
        });
        let identity = store.create_identity(SavedIdentity::default()).await?;
        Ok(Self(Arc::new(identity)))
    }

    pub fn id(&self) -> String {
        self.0.installation_id().to_owned()
    }
}

impl Installation for Newcomer {
    fn identity<'a>(&'a self, _: &'a Url) -> Answering<'a, Arc<ManagedIdentity>> {
        Box::pin(async { Ok(self.0.clone()) })
    }
}
