use std::{
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use puripuly_secrets::{Backend, IdentityState, Proof, SavedIdentity, Secret, SecretStore};
use serde_json::{Value, json};
use uuid::Uuid;

const NAMES: [&str; 3] = ["first", "second", "third"];

const PYTHON: &str = r#"
import json, sys, time
from pathlib import Path
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore, KeyringSecretStore
place, steps = json.loads(sys.argv[1])
store = (
    KeyringSecretStore(place["service"])
    if "service" in place
    else EncryptedFileSecretStore(Path(place["path"]), passphrase="test")
)
for action, *rest in steps:
    if action == "hold":
        with store._vault_access():
            print("held", flush=True)
            time.sleep(1)
    else:
        getattr(store, action)(*rest)
print(json.dumps({name: store.get(name) for name in ("first", "second", "third")}))
"#;

const VERIFY: &str = r#"
import json, sys
from puripuly_heart.core.managed_identity import (
    MLDSA44PrivateKey, canonical_status_payload, decode_base64url, load_existing_managed_identity_bundle,
)
from puripuly_heart.core.storage.secrets import KeyringSecretStore
from types import SimpleNamespace
service, signature = sys.argv[1:]
state = SimpleNamespace(installation_id="", pending_managed_operation_installation_id=None)
bundle = load_existing_managed_identity_bundle(state, KeyringSecretStore(service))
message = b"puripuly-heart:installation-proof:v2\nml-dsa-44\nGET\n/v1/trial/status\n"
message += canonical_status_payload(installation_id=bundle.installation_id, timestamp="now")
bundle._private_key.public_key().verify(decode_base64url(signature), message, b"")
print(json.dumps([bundle.installation_id, bundle.device_public_key]))
"#;

struct Throwaway(String);

impl Throwaway {
    fn new() -> Self {
        Self(format!("puripuly-test-{}", Uuid::new_v4().simple()))
    }
}

impl Drop for Throwaway {
    fn drop(&mut self) {
        let cleanup = "import sys, keyring\nfor name in sys.argv[2:]:\n    try: keyring.delete_password(sys.argv[1], name)\n    except keyring.errors.PasswordDeleteError: pass";
        let _ = python(cleanup)
            .arg(&self.0)
            .args(NAMES)
            .args(many("python"))
            .args(many("rust"))
            .arg("managed_identity_ml_dsa_44_active")
            .status();
    }
}

fn many(writer: &str) -> Vec<String> {
    (0..10).map(|index| format!("{writer}-{index}")).collect()
}

fn python(code: &str) -> Command {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let mut command = Command::new(root.join(".venv/Scripts/python.exe"));
    command
        .env("PYTHONPATH", root.join("src"))
        .env("PYTHONUTF8", "1")
        .args(["-c", code]);
    command
}

fn run(place: &Value, steps: Value) -> Value {
    let output = python(PYTHON)
        .arg(json!([place, steps]).to_string())
        .stderr(Stdio::inherit())
        .output();
    serde_json::from_slice(&output.unwrap().stdout).unwrap()
}

async fn read(store: &SecretStore) -> Value {
    let mut found = json!({});
    for name in NAMES {
        found[name] = json!(
            store
                .get(name)
                .await
                .unwrap()
                .map(|value| value.expose().to_owned())
        );
    }
    found
}

fn secret(value: &str) -> Secret {
    Secret::from(value.to_owned())
}

async fn exchange(place: Value, store: SecretStore) {
    let written = run(&place, json!([["set", "first", "하나"]]));
    assert_eq!(read(&store).await, written);
    let written = run(
        &place,
        json!([["set", "second", "two"], ["set", "third", "three 🔑"]]),
    );
    assert_eq!(
        written,
        json!({"first": "하나", "second": "two", "third": "three 🔑"})
    );
    assert_eq!(read(&store).await, written);

    store.set("first", secret("rust 🔑")).await.unwrap();
    store.set("second", secret("둘")).await.unwrap();
    store.delete("third").await.unwrap();
    let expected = json!({"first": "rust 🔑", "second": "둘", "third": null});
    assert_eq!(read(&store).await, expected);
    assert_eq!(run(&place, json!([])), expected);

    let written = run(
        &place,
        json!([["delete", "second"], ["set", "first", "again"]]),
    );
    assert_eq!(
        written,
        json!({"first": "again", "second": null, "third": null})
    );
    assert_eq!(read(&store).await, written);
    store.delete("first").await.unwrap();
    assert_eq!(
        run(&place, json!([])),
        json!({"first": null, "second": null, "third": null})
    );
}

fn encrypted_file(path: &Path) -> SecretStore {
    SecretStore::with_backend(Backend::EncryptedFile {
        path: path.to_owned(),
        passphrase: secret("test"),
    })
}

fn credential_manager(service: &Throwaway) -> SecretStore {
    SecretStore::with_backend(Backend::CredentialManager {
        service: service.0.clone(),
    })
}

#[tokio::test]
#[ignore = "needs the Python core"]
async fn both_cores_share_credential_manager() {
    let service = Throwaway::new();
    exchange(json!({"service": service.0}), credential_manager(&service)).await;
}

#[tokio::test]
#[ignore = "needs the Python core"]
async fn both_cores_share_the_encrypted_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("secrets.json");
    exchange(json!({"path": path}), encrypted_file(&path)).await;
}

#[tokio::test]
#[ignore = "needs the Python core"]
async fn the_cores_exclude_each_other() {
    use std::io::{BufRead, BufReader};

    let service = Throwaway::new();
    let store = credential_manager(&service);
    store.set("first", secret("one")).await.unwrap();
    let mut holder = python(PYTHON)
        .arg(json!([{"service": service.0}, [["hold"]]]).to_string())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(holder.stdout.as_mut().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert_eq!(line.trim(), "held");
    let asked = Instant::now();
    assert!(store.get("first").await.unwrap().is_some());
    assert!(
        asked.elapsed() > Duration::from_millis(700),
        "{:?}",
        asked.elapsed()
    );
    holder.wait().unwrap();
}

async fn write_at_once(place: Value, store: SecretStore) {
    assert_eq!(store.get("first").await.unwrap(), None);
    let steps: Vec<Value> = many("python")
        .iter()
        .map(|name| json!(["set", name, name]))
        .collect();
    let mut writer = python(PYTHON)
        .arg(json!([place, steps]).to_string())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    while writer.try_wait().unwrap().is_none() {
        for name in many("rust") {
            store.set(&name, secret(&name)).await.unwrap();
        }
    }
    assert!(writer.wait().unwrap().success());
    for name in many("python").into_iter().chain(many("rust")) {
        assert_eq!(
            store.get(&name).await.unwrap(),
            Some(secret(&name)),
            "{name}"
        );
    }
}

#[tokio::test]
#[ignore = "needs the Python core"]
async fn no_write_is_lost_when_both_cores_write() {
    let service = Throwaway::new();
    write_at_once(json!({"service": service.0}), credential_manager(&service)).await;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("secrets.json");
    write_at_once(json!({"path": path}), encrypted_file(&path)).await;
}

#[tokio::test]
#[ignore = "needs the Python core"]
async fn python_accepts_an_identity_made_here() {
    let service = Throwaway::new();
    let store = credential_manager(&service);
    let saved = SavedIdentity::default();
    assert!(matches!(
        store.identity(saved.clone()).await.unwrap(),
        IdentityState::Absent
    ));
    let identity = store.create_identity(saved).await.unwrap();
    let signature = identity.sign(&Proof::Status { timestamp: "now" });
    let output = python(VERIFY)
        .args([&service.0, &signature])
        .stderr(Stdio::inherit())
        .output()
        .unwrap();
    let found: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        found,
        json!([identity.installation_id(), identity.public_key()])
    );
}
