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
        "../../../../../../../protocol/values/identity/states.json"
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
fn identities_are_stored_and_sign_as_python_accepted() {
    let raw = include_str!("../../../../../../../protocol/values/identity/signatures.json");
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
            assert_eq!(identity.sign(&proof), signature, "{proof:?}");
        }
        if identity.algorithm() == ML_DSA_44 {
            let record = seed_record(ACTIVE, &identity, "", &[2; 32]);
            assert_eq!(record.expose(), secrets[ACTIVE]);
        }
    }
}

#[test]
fn numbers_are_written_as_in_python() {
    let raw = include_str!("../../../../../../../protocol/values/identity/numbers.json");
    for (bits, expected) in serde_json::from_str::<Vec<(String, String)>>(raw).unwrap() {
        let number = f64::from_bits(u64::from_str_radix(&bits, 16).unwrap());
        assert_eq!(ryu_js::Buffer::new().format(number), expected, "{bits}");
    }
}

#[derive(Deserialize)]
struct Rotations {
    starts: BTreeMap<String, Secrets>,
    request: BTreeMap<String, String>,
    text: String,
    stops: Vec<Stop>,
}

#[derive(Deserialize)]
struct Stop {
    start: String,
    provisional_for: Option<String>,
    writes: usize,
    stopped: bool,
    secrets: Secrets,
    then: Then,
}

#[derive(Deserialize)]
struct Then {
    public_key: String,
    asked: BTreeMap<String, bool>,
    secrets: Secrets,
}

struct Interrupted {
    secrets: Secrets,
    writes: usize,
}

impl Interrupted {
    fn count(&mut self) -> Result<(), Failure> {
        self.writes = self
            .writes
            .checked_sub(1)
            .ok_or_else(|| failure("test", "interrupted", FailureCategory::Internal))?;
        Ok(())
    }
}

impl Entries for Interrupted {
    fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure> {
        Entries::get(&mut self.secrets, name)
    }

    fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure> {
        self.count()?;
        Entries::set(&mut self.secrets, name, value)
    }

    fn delete(&mut self, name: &str) -> Result<(), Failure> {
        self.count()?;
        Entries::delete(&mut self.secrets, name)
    }
}

fn exported_rotations() -> (SavedIdentity, Rotations) {
    let raw = include_str!("../../../../../../../protocol/values/identity/rotations.json");
    let rotations: Rotations = serde_json::from_str(raw).unwrap();
    let saved = SavedIdentity {
        installation_id: rotations.request["installation_id"].clone(),
        ..SavedIdentity::default()
    };
    (saved, rotations)
}

#[test]
fn a_rotation_stopped_at_any_write_goes_on_as_in_python() {
    let (saved, rotations) = exported_rotations();
    for stop in rotations.stops {
        let case = (&stop.start, &stop.provisional_for, stop.writes);
        let mut store = Interrupted {
            secrets: rotations.starts[&stop.start].clone(),
            writes: stop.writes,
        };
        let mut turn = || {
            create(&saved, &mut store)?;
            let begun = rotation::begin(&saved, "https://other.example", &mut store)?;
            let provisional = stop.provisional_for.as_deref();
            rotation::finish(&saved, begun.unwrap(), provisional, &mut store)?;
            Ok::<_, Failure>(())
        };
        assert_eq!(turn().is_err(), stop.stopped, "{case:?}");
        assert_eq!(store.secrets, stop.secrets, "{case:?}");
        let mut secrets = store.secrets;
        let identity = create(&saved, &mut secrets).unwrap();
        assert_eq!(identity.public_key(), stop.then.public_key, "{case:?}");
        for (broker, asked) in stop.then.asked {
            let begun = rotation::begin(&saved, &broker, &mut secrets);
            let begun = begun.map_err(Failure::from).unwrap();
            assert_eq!(begun.is_some(), asked, "{case:?} {broker}");
        }
        assert_eq!(secrets, stop.then.secrets, "{case:?}");
    }
}

#[test]
fn both_keys_sign_the_rotation() {
    let (saved, rotations) = exported_rotations();
    let mut secrets = rotations.starts["staged"].clone();
    let begun = rotation::begin(&saved, "https://broker.example", &mut secrets);
    let begun = begun.map_err(Failure::from).unwrap().unwrap();
    let asked = rotations.request;
    let request = begun.request(&asked["nonce"], &asked["signed_at"]);
    let text = begun.signed_text(&request.operation_id, &request.nonce, &request.signed_at);
    assert_eq!(text, rotations.text);
    assert!(verifies(begun.replacement(), &text, &request.new_signature));
    let mut sent = serde_json::to_value(&request).unwrap();
    sent.as_object_mut().unwrap().remove("new_signature");
    assert_eq!(sent, serde_json::json!(asked));
    assert_eq!(begun.into_legacy().unwrap().algorithm(), ED25519);
}

#[test]
fn a_new_stage_is_found_again() {
    let (saved, rotations) = exported_rotations();
    let mut secrets = rotations.starts["staged"].clone();
    secrets.remove(STAGED);
    let mut staged = || {
        let begun = rotation::begin(&saved, "https://broker.example", &mut secrets);
        let begun = begun.map_err(Failure::from).unwrap().unwrap();
        begun.replacement().public_key().to_owned()
    };
    assert_eq!(staged(), staged());
}
