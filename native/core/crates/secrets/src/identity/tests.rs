use std::collections::BTreeMap;

use ml_dsa::Verifier;
use serde::Deserialize;

use super::*;

type Secrets = BTreeMap<String, String>;

#[derive(Deserialize)]
struct Saved {
    installation_id: String,
    pending_installation_id: Option<String>,
    other_traces: bool,
}

#[derive(Deserialize)]
struct Case {
    case: String,
    saved: Saved,
    secrets: Secrets,
    expected: Expected,
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(tag = "state", rename_all = "snake_case")]
enum Expected {
    Absent,
    NeedsRecovery,
    Ready {
        installation_id: String,
        public_key: String,
        algorithm: String,
    },
}

#[derive(Deserialize)]
struct Signer<'a> {
    saved: Saved,
    secrets: Secrets,
    #[serde(borrow)]
    signed: Vec<Signed<'a>>,
}

#[derive(Deserialize)]
struct Signed<'a> {
    #[serde(borrow)]
    proof: Proof<'a>,
    text: String,
    signature: String,
}

impl From<Saved> for SavedIdentity {
    fn from(saved: Saved) -> Self {
        Self {
            installation_id: saved.installation_id,
            pending_installation_id: saved.pending_installation_id,
            other_traces: saved.other_traces,
        }
    }
}

fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!(
        "../../../../../../protocol/values/identity/states.json"
    ))
    .unwrap()
}

fn verifies(identity: &ManagedIdentity, text: &str, signature: &str) -> bool {
    let signature = URL_SAFE_NO_PAD.decode(signature).unwrap();
    match &identity.key {
        Key::Ed25519(key) => key
            .verifying_key()
            .verify_strict(text.as_bytes(), &signature.as_slice().try_into().unwrap())
            .is_ok(),
        Key::MlDsa44(key) => key
            .verifying_key()
            .verify(
                text.as_bytes(),
                &ml_dsa::Signature::<MlDsa44>::try_from(signature.as_slice()).unwrap(),
            )
            .is_ok(),
    }
}

#[test]
fn saved_identities_are_judged_as_in_python() {
    for Case {
        case,
        saved,
        mut secrets,
        expected,
    } in cases()
    {
        let before = secrets.clone();
        let found = match read(&saved.into(), &mut secrets).unwrap() {
            IdentityState::Absent => Expected::Absent,
            IdentityState::NeedsRecovery => Expected::NeedsRecovery,
            IdentityState::Ready(identity) => Expected::Ready {
                installation_id: identity.installation_id().to_owned(),
                public_key: identity.public_key().to_owned(),
                algorithm: identity.algorithm().to_owned(),
            },
        };
        assert_eq!(found, expected, "{case}");
        assert_eq!(secrets, before, "{case}");
    }
}

#[test]
fn an_identity_is_created_only_where_no_trace_exists() {
    for Case {
        case,
        saved,
        mut secrets,
        expected,
    } in cases()
    {
        let before = secrets.clone();
        let created = create(&saved.into(), &mut secrets);
        match expected {
            Expected::Absent => {
                let created = created.unwrap();
                assert_eq!(secrets.len(), before.len() + 1, "{case}");
                let IdentityState::Ready(found) =
                    read(&SavedIdentity::default(), &mut secrets).unwrap()
                else {
                    panic!("{case}: the new identity is not found again");
                };
                assert_eq!(found.public_key(), created.public_key());
                assert_eq!(found.installation_id(), created.installation_id());
            }
            Expected::NeedsRecovery => {
                assert_eq!(
                    created.unwrap_err().code,
                    "managed_identity_recovery_required"
                );
                assert_eq!(secrets, before, "{case}");
            }
            Expected::Ready { public_key, .. } => {
                assert_eq!(created.unwrap().public_key(), public_key, "{case}");
                assert_eq!(secrets, before, "{case}");
            }
        }
    }
}

#[test]
fn signatures_cover_the_same_text_as_in_python() {
    let raw = include_str!("../../../../../../protocol/values/identity/signatures.json");
    for Signer {
        saved,
        mut secrets,
        signed,
    } in serde_json::from_str::<Vec<Signer>>(raw).unwrap()
    {
        let IdentityState::Ready(identity) = read(&saved.into(), &mut secrets).unwrap() else {
            panic!("the exported identity is not ready");
        };
        for Signed {
            proof,
            text,
            signature,
        } in signed
        {
            assert_eq!(identity.signed_text(&proof), text);
            assert!(verifies(&identity, &text, &signature), "{proof:?}");
            assert!(
                !verifies(&identity, &format!("{text} "), &signature),
                "{proof:?}"
            );
            let own = identity.sign(&proof);
            assert!(verifies(&identity, &text, &own), "{proof:?}");
            if identity.algorithm() == ED25519 {
                assert_eq!(own, signature);
            }
        }
    }
}

#[test]
fn numbers_are_written_as_in_python() {
    let raw = include_str!("../../../../../../protocol/values/identity/numbers.json");
    for (bits, expected) in serde_json::from_str::<Vec<(String, String)>>(raw).unwrap() {
        let number = f64::from_bits(u64::from_str_radix(&bits, 16).unwrap());
        assert_eq!(ryu_js::Buffer::new().format(number), expected, "{bits}");
    }
}
