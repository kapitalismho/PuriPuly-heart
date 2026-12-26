use std::path::Path;

use puripuly_secrets::{Backend, Secret, SecretStore, names};
use serde_json::Value;

const PASSPHRASE: &str = "PURIPULY_HEART_SECRETS_PASSPHRASE";

fn vary(name: &str, value: Option<&str>) {
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}

async fn usable(store: &SecretStore, name: &str) -> Option<String> {
    let found = store.usable(name).await.unwrap();
    found.map(|value| value.expose().to_owned())
}

#[tokio::test]
async fn keys_are_found_where_settings_and_environment_place_them() {
    let directory = tempfile::tempdir().unwrap();
    let settings = directory.path().join("settings.json");
    let relative = directory.path().join("keys").join("secrets.json");
    let absolute = directory.path().join("elsewhere.json");

    let keyring = Backend::from_settings(&settings, "keyring", "secrets.json");
    assert!(matches!(
        keyring,
        Ok(Backend::CredentialManager { service }) if service == "puripuly-heart"
    ));
    for (passphrase, backend, code) in [
        (None, "encrypted_file", "secret_store_passphrase_missing"),
        (
            Some(""),
            "encrypted_file",
            "secret_store_passphrase_missing",
        ),
        (Some("test"), "plain", "secret_store_backend_unsupported"),
    ] {
        vary(PASSPHRASE, passphrase);
        let store = SecretStore::open(&settings, backend, "keys/secrets.json");
        assert_eq!(store.get(names::OPENAI).await.unwrap_err().code, code);
        assert_eq!(directory.path().read_dir().unwrap().count(), 0);
    }

    for (path, file) in [
        ("keys/secrets.json", &relative),
        (absolute.to_str().unwrap(), &absolute),
    ] {
        let store = SecretStore::open(&settings, "encrypted_file", path);
        let value = Secret::from("kept".to_owned());
        store.set(names::DEEPGRAM, value).await.unwrap();
        is_as_python_wrote_it(file);
    }

    let store = SecretStore::open(&settings, "encrypted_file", "keys/secrets.json");
    for name in ["DEEPGRAM_API_KEY", "LOCAL_LLM_API_KEY"] {
        vary(name, Some("environment"));
    }
    assert_eq!(usable(&store, names::DEEPGRAM).await.unwrap(), "kept");
    store.delete(names::DEEPGRAM).await.unwrap();
    assert_eq!(
        usable(&store, names::DEEPGRAM).await.unwrap(),
        "environment"
    );
    assert_eq!(usable(&store, names::LOCAL_LLM).await, None);
    for (name, region) in [
        (names::ALIBABA_BEIJING, "ALIBABA_API_KEY_BEIJING"),
        (names::ALIBABA_SINGAPORE, "ALIBABA_API_KEY_SINGAPORE"),
    ] {
        let variables = [region, "ALIBABA_API_KEY", "DASHSCOPE_API_KEY"];
        for variable in variables {
            vary(variable, Some(variable));
        }
        for variable in variables {
            assert_eq!(usable(&store, name).await.unwrap(), variable);
            vary(variable, None);
        }
        assert_eq!(usable(&store, name).await, None);
    }
}

fn is_as_python_wrote_it(file: &Path) {
    let document: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let fields: Vec<&String> = document.as_object().unwrap().keys().collect();
    assert_eq!(fields, ["version", "salt", "items"]);
    assert_eq!(document["version"], 1);
    assert_eq!(document["salt"].as_str().unwrap().len(), 24);
    let token = document["items"]["deepgram_api_key"].as_str().unwrap();
    assert!(token.starts_with("gAAAAA"), "{token}");
}
