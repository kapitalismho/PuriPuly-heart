use puripuly_secrets::{Backend, Secret, SecretStore, names};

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
