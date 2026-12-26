use puripuly_secrets::{Backend, SavedIdentity, Secret, SecretStore, names};

fn secret(value: &str) -> Secret {
    Secret::from(value.to_owned())
}

fn store(directory: &tempfile::TempDir) -> SecretStore {
    SecretStore::with_backend(Backend::EncryptedFile {
        path: directory.path().join("secrets.json"),
        passphrase: secret("test"),
    })
}

async fn read(store: &SecretStore, name: &str) -> Option<String> {
    store
        .get(name)
        .await
        .unwrap()
        .map(|value| value.expose().to_owned())
}

#[tokio::test]
async fn a_replaced_key_returns() {
    let directory = tempfile::tempdir().unwrap();
    let store = store(&directory);
    let added = store
        .replace(names::OPENAI, Some(secret("new")))
        .await
        .unwrap();
    store.restore(added).await.unwrap();
    assert_eq!(read(&store, names::OPENAI).await, None);

    store.set(names::OPENAI, secret("old")).await.unwrap();
    for value in [Some(secret("new")), None] {
        let previous = store.replace(names::OPENAI, value.clone()).await.unwrap();
        assert_eq!(store.get(names::OPENAI).await.unwrap(), value);
        store.restore(previous).await.unwrap();
        assert_eq!(read(&store, names::OPENAI).await.as_deref(), Some("old"));
    }
}

#[tokio::test]
async fn a_newer_value_survives_a_stale_write_and_a_late_rollback() {
    let directory = tempfile::tempdir().unwrap();
    let (first, second) = (store(&directory), store(&directory));
    for pending in [Some(secret("proposed")), None] {
        first.set(names::OPENAI, secret("original")).await.unwrap();
        let rollback = first.replace(names::OPENAI, pending.clone()).await.unwrap();
        second.set(names::OPENAI, secret("newer")).await.unwrap();
        assert!(
            first
                .replace_if_current(names::OPENAI, Some(secret("stale")), pending)
                .await
                .unwrap()
                .is_none()
        );
        assert!(first.restore(rollback).await.is_err());
        assert_eq!(read(&second, names::OPENAI).await.as_deref(), Some("newer"));
    }
}

#[tokio::test]
async fn keys_under_earlier_names_are_found() {
    let directory = tempfile::tempdir().unwrap();
    let earlier = store(&directory);
    earlier
        .set("alibaba_api_key", secret("alibaba"))
        .await
        .unwrap();
    earlier
        .set("gemini_transcribe_api_key", secret("gemini"))
        .await
        .unwrap();
    earlier
        .set("google_api_key", secret("retired"))
        .await
        .unwrap();

    let store = store(&directory);
    let presence = store.presence([names::ALIBABA_BEIJING.to_owned()]).await;
    assert!(!presence[names::ALIBABA_BEIJING].as_ref().unwrap().stored);
    assert_eq!(
        read(&store, names::ALIBABA_BEIJING).await.as_deref(),
        Some("alibaba")
    );
    assert_eq!(read(&store, names::GEMINI).await.as_deref(), Some("gemini"));
    assert_eq!(read(&store, "gemini_transcribe_api_key").await, None);
    assert_eq!(read(&store, "google_api_key").await, None);
}

#[tokio::test]
async fn an_unreadable_key_is_reported_and_kept() {
    let directory = tempfile::tempdir().unwrap();
    store(&directory)
        .set(names::OPENAI, secret("kept"))
        .await
        .unwrap();
    let wrong = SecretStore::with_backend(Backend::EncryptedFile {
        path: directory.path().join("secrets.json"),
        passphrase: secret("wrong"),
    });
    assert!(wrong.presence([names::OPENAI.to_owned()]).await[names::OPENAI].is_err());
    assert!(
        wrong
            .replace(names::OPENAI, Some(secret("new")))
            .await
            .is_err()
    );
    assert_eq!(
        read(&store(&directory), names::OPENAI).await.as_deref(),
        Some("kept")
    );
}

async fn write_at_once(open: impl Fn() -> SecretStore) {
    let names = |writer: usize| (0..8).map(move |index| format!("writer-{writer}-{index}"));
    let writers: Vec<_> = (0..4)
        .map(|writer| {
            let store = open();
            tokio::spawn(async move {
                for name in names(writer) {
                    store.set(&name, secret(&name)).await.unwrap();
                }
            })
        })
        .collect();
    for writer in writers {
        writer.await.unwrap();
    }
    let (first, second) = (open(), open());
    let (first, second) = tokio::join!(
        first.create_identity(SavedIdentity::default()),
        second.create_identity(SavedIdentity::default())
    );
    let store = open();
    store
        .delete("managed_identity_ml_dsa_44_active")
        .await
        .unwrap();
    assert_eq!(first.unwrap().public_key(), second.unwrap().public_key());
    let mut lost = Vec::new();
    for name in (0..4).flat_map(names) {
        if read(&store, &name).await.as_deref() != Some(&*name) {
            lost.push(name.clone());
        }
        store.delete(&name).await.unwrap();
    }
    assert_eq!(lost, [""; 0]);
}

#[tokio::test]
async fn nothing_is_lost_when_several_programs_write_at_once() {
    let directory = tempfile::tempdir().unwrap();
    write_at_once(|| store(&directory)).await;
    let service = format!("puripuly-test-{}", std::process::id());
    write_at_once(|| {
        let service = service.clone();
        SecretStore::with_backend(Backend::CredentialManager { service })
    })
    .await;
}
