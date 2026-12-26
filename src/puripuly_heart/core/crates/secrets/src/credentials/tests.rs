use std::collections::BTreeMap;

use serde::Deserialize;
use uuid::Uuid;

use super::*;

const NAMES: [&str; 3] = ["first", "second", "third"];

#[derive(Deserialize)]
struct Exported {
    steps: Vec<Step>,
    blobs: Vec<(String, Option<String>)>,
}

#[derive(Deserialize)]
struct Step {
    action: String,
    name: String,
    value: Option<String>,
    failed: bool,
    entries: BTreeMap<String, Option<Raw>>,
    reads: BTreeMap<String, Option<String>>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct Raw {
    user: String,
    blob: String,
    comment: String,
    persist: u32,
}

struct Throwaway(String);

impl Drop for Throwaway {
    fn drop(&mut self) {
        for prefix in ["", "first@", "second@", "third@"] {
            let _ = remove(&format!("{prefix}{}", self.0));
        }
    }
}

fn exported() -> Exported {
    serde_json::from_str(include_str!(
        "../../../../../../../protocol/values/identity/credential-manager.json"
    ))
    .unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn raw(target: &str) -> Option<Raw> {
    let mut found: *mut CREDENTIALW = std::ptr::null_mut();
    unsafe {
        CredReadW(&HSTRING::from(target), CRED_TYPE_GENERIC, None, &mut found).ok()?;
        let credential = &*found;
        let blob = if credential.CredentialBlobSize == 0 {
            String::new()
        } else {
            hex(slice::from_raw_parts(
                credential.CredentialBlob,
                credential.CredentialBlobSize as usize,
            ))
        };
        let raw = Raw {
            user: credential.UserName.to_string().unwrap(),
            blob,
            comment: credential.Comment.to_string().unwrap(),
            persist: credential.Persist.0,
        };
        CredFree(found as *const c_void);
        Some(raw)
    }
}

#[test]
fn every_step_leaves_the_same_credentials_as_keyring() {
    let service = Throwaway(format!("puripuly-test-{}", Uuid::new_v4().simple()));
    let manager = CredentialManager::open(&service.0).unwrap();
    for (index, step) in exported().steps.into_iter().enumerate() {
        let mut entries = manager.lock().unwrap();
        let outcome = match step.action.as_str() {
            "set" => entries.set(&step.name, &step.value.unwrap().into()),
            _ => entries.delete(&step.name),
        };
        assert_eq!(outcome.is_err(), step.failed, "step {index}");
        for (prefix, expected) in &step.entries {
            assert_eq!(
                raw(&format!("{prefix}{}", service.0)),
                *expected,
                "step {index} {prefix}"
            );
        }
        for name in NAMES {
            let value = entries
                .get(name)
                .unwrap()
                .map(|value| value.expose().to_owned());
            assert_eq!(value, step.reads[name], "step {index} {name}");
        }
    }
}

#[test]
fn blobs_decode_as_in_keyring() {
    for (blob, expected) in exported().blobs {
        let bytes: Vec<u8> = (0..blob.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&blob[at..at + 2], 16).unwrap())
            .collect();
        let decoded = decode(&bytes).map(|value| value.expose().to_owned());
        assert_eq!(decoded, expected, "{blob}");
    }
}

#[test]
fn version_3_0_0_and_this_one_exclude_each_other() {
    let account: Vec<u8> = [1, 5, 0, 0, 0, 0, 0, 5]
        .into_iter()
        .chain(
            [21_u32, 1, 2, 3, 1001]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        )
        .collect();
    assert_eq!(
        mutex_name("vault", &account, "PuriPuly-Heart"),
        "Global\\puripuly-heart-credentials-vault-\
         1cad6213ad1915d6646deba6f5527a7aec88e546a6dd9cfe341153d6b11e5b02"
    );
}
