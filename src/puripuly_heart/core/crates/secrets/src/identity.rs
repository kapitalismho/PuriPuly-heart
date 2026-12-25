use std::fmt;

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use ed25519_dalek::Signer;
use ml_dsa::{Keypair, MlDsa44};
use puripuly_base::{Failure, FailureCategory};
use sha2::{Digest, Sha256};
use uuid::{Uuid, Variant};
use zeroize::Zeroizing;

use crate::{Secret, entries::Entries, failure, names};

pub(crate) mod rotation;

const ACTIVE: &str = "managed_identity_ml_dsa_44_active";
const STAGED: &str = "managed_identity_ml_dsa_44_stage";
const ROTATION_INTENT: &str = "managed_identity_rotation_intent";
const ROTATION_LEGACY: &str = "managed_identity_rotation_legacy";
const ROTATION_COMMITTED: &str = "managed_identity_rotation_committed";
const ROTATION_PRIMARY: &str = "managed_identity_rotation_primary";
const LEGACY_PRIVATE: &str = "managed_device_private_key";
const LEGACY_PUBLIC: &str = "managed_device_public_key";
const LEGACY_BINDING: &str = "managed_identity_binding";
const LEGACY: [&str; 3] = [LEGACY_PRIVATE, LEGACY_PUBLIC, LEGACY_BINDING];
const TRACES: [&str; 7] = [
    LEGACY_PRIVATE,
    LEGACY_PUBLIC,
    LEGACY_BINDING,
    names::OPENROUTER_MANAGED,
    names::OPENROUTER_MANAGED_USER,
    names::OPENROUTER_MANAGED_USER_INSTALLATION,
    names::OPENROUTER_MANAGED_QQ,
];

const ED25519: &str = "ed25519";
const ML_DSA_44: &str = "ml-dsa-44";
const RECORD_LIMIT: usize = 256;

#[derive(Clone, Debug, Default)]
pub struct SavedIdentity {
    pub installation_id: String,
    pub pending_installation_id: Option<String>,
    pub other_traces: bool,
}

#[derive(Debug)]
pub enum IdentityState {
    Absent,
    Ready(ManagedIdentity),
    NeedsRecovery,
}

pub struct ManagedIdentity {
    installation_id: String,
    public_key: String,
    key: Key,
}

enum Key {
    Ed25519(Box<ed25519_dalek::SigningKey>),
    MlDsa44(Box<ml_dsa::SigningKey<MlDsa44>>),
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Proof<'a> {
    PuriToken {
        app_version: &'a str,
        signed_at: &'a str,
        nonce: &'a str,
    },
    Verify {
        challenge: &'a str,
        challenge_expires_at: &'a str,
        hardware_hash: &'a str,
        app_version: &'a str,
        signed_at: &'a str,
    },
    Status {
        timestamp: &'a str,
    },
    Issue {
        release_token: &'a str,
        hardware_hash: &'a str,
        reason: &'a str,
        budget_usd: f64,
        model: &'a str,
        signed_at: &'a str,
    },
    DiscordIssue {
        code: &'a str,
        state: &'a str,
        redirect_uri: &'a str,
        hardware_hash: &'a str,
        hardware_hash_salt_version: i64,
        app_version: &'a str,
        reason: &'a str,
        budget_usd: f64,
        model: &'a str,
        issue_nonce: &'a str,
        signed_at: &'a str,
    },
}

struct Local {
    identity: ManagedIdentity,
    retired_public_key: String,
}

pub(crate) enum Trouble {
    NeedsRecovery,
    Store(Failure),
}

impl From<Failure> for Trouble {
    fn from(failure: Failure) -> Self {
        Self::Store(failure)
    }
}

impl From<Trouble> for Failure {
    fn from(trouble: Trouble) -> Self {
        match trouble {
            Trouble::NeedsRecovery => failure(
                "managed_identity",
                "managed_identity_recovery_required",
                FailureCategory::Configuration,
            ),
            Trouble::Store(failure) => failure,
        }
    }
}

impl fmt::Debug for ManagedIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagedIdentity")
            .field("algorithm", &self.algorithm())
            .finish_non_exhaustive()
    }
}

impl ManagedIdentity {
    fn ed25519(installation_id: String, seed: &[u8; 32]) -> Self {
        let key = Box::new(ed25519_dalek::SigningKey::from_bytes(seed));
        let public_key = encode(key.verifying_key().as_bytes());
        Self {
            installation_id,
            public_key,
            key: Key::Ed25519(key),
        }
    }

    fn ml_dsa_44(installation_id: String, seed: &[u8; 32]) -> Self {
        let key = Box::new(ml_dsa::SigningKey::<MlDsa44>::from_seed(&(*seed).into()));
        let public_key = format!("{ML_DSA_44}:{}", encode(&key.verifying_key().encode()));
        Self {
            installation_id,
            public_key,
            key: Key::MlDsa44(key),
        }
    }

    pub fn installation_id(&self) -> &str {
        &self.installation_id
    }

    pub fn public_key(&self) -> &str {
        &self.public_key
    }

    pub fn algorithm(&self) -> &'static str {
        match self.key {
            Key::Ed25519(_) => ED25519,
            Key::MlDsa44(_) => ML_DSA_44,
        }
    }

    pub fn sign(&self, proof: &Proof<'_>) -> String {
        let text = self.signed_text(proof);
        self.key.sign(&text)
    }

    fn is(&self, other: &Self) -> bool {
        self.installation_id == other.installation_id && self.public_key == other.public_key
    }

    fn signed_text(&self, proof: &Proof<'_>) -> String {
        let id = &self.installation_id;
        let public = &self.public_key;
        let (method, path) = proof.route();
        let text = match *proof {
            Proof::PuriToken {
                app_version,
                signed_at,
                nonce,
            } => lines(&[
                "puripuly-heart:puri-token:v1",
                method,
                path,
                "puripuly-agent-relay",
                id,
                public,
                app_version,
                signed_at,
                nonce,
            ]),
            Proof::Verify {
                challenge,
                challenge_expires_at,
                hardware_hash,
                app_version,
                signed_at,
            } => lines(&[
                id,
                public,
                challenge,
                challenge_expires_at,
                hardware_hash,
                app_version,
                signed_at,
            ]),
            Proof::Status { timestamp } => lines(&[id, timestamp]),
            Proof::Issue {
                release_token,
                hardware_hash,
                reason,
                budget_usd,
                model,
                signed_at,
            } => lines(&[
                id,
                public,
                release_token,
                hardware_hash,
                reason,
                ryu_js::Buffer::new().format(budget_usd),
                model,
                signed_at,
            ]),
            Proof::DiscordIssue {
                code,
                state,
                redirect_uri,
                hardware_hash,
                hardware_hash_salt_version,
                app_version,
                reason,
                budget_usd,
                model,
                issue_nonce,
                signed_at,
            } => lines(&[
                method,
                path,
                id,
                public,
                state,
                &digest(code),
                redirect_uri,
                hardware_hash,
                &hardware_hash_salt_version.to_string(),
                app_version,
                reason,
                ryu_js::Buffer::new().format(budget_usd),
                model,
                issue_nonce,
                signed_at,
            ]),
        };
        match self.key {
            Key::Ed25519(_) => text,
            Key::MlDsa44(_) => lines(&[
                "puripuly-heart:installation-proof:v2",
                ML_DSA_44,
                method,
                path,
                &text,
            ]),
        }
    }
}

impl Key {
    fn sign(&self, text: &str) -> String {
        match self {
            Self::Ed25519(key) => encode(&key.sign(text.as_bytes()).to_bytes()),
            Self::MlDsa44(key) => encode(&key.sign(text.as_bytes()).encode()),
        }
    }
}

impl Proof<'_> {
    fn route(&self) -> (&'static str, &'static str) {
        match self {
            Self::PuriToken { .. } => ("POST", "/v1/puri/token"),
            Self::Verify { .. } => ("POST", "/v1/trial/challenge/verify"),
            Self::Status { .. } => ("GET", "/v1/trial/status"),
            Self::Issue { .. } => ("POST", "/v1/providers/openrouter/issue"),
            Self::DiscordIssue { .. } => ("POST", "/v1/providers/openrouter/discord/issue"),
        }
    }
}

impl Local {
    fn matches(&self, other: &Self) -> bool {
        self.identity.is(&other.identity) && self.retired_public_key == other.retired_public_key
    }

    fn rotation_marker(&self) -> String {
        let operation = rotation::operation_id(&self.identity, &self.retired_public_key);
        format!("pph-rotate:1:{operation}")
    }
}

pub(crate) fn read(
    saved: &SavedIdentity,
    entries: &mut dyn Entries,
) -> Result<IdentityState, Failure> {
    match find(saved, entries) {
        Ok(Some(local)) => Ok(IdentityState::Ready(local.identity)),
        Ok(None) if has_traces(saved, entries)? => Ok(IdentityState::NeedsRecovery),
        Ok(None) => Ok(IdentityState::Absent),
        Err(Trouble::NeedsRecovery) => Ok(IdentityState::NeedsRecovery),
        Err(Trouble::Store(failure)) => Err(failure),
    }
}

pub(crate) fn create(
    saved: &SavedIdentity,
    entries: &mut dyn Entries,
) -> Result<ManagedIdentity, Failure> {
    if let Some(local) = find(saved, entries)? {
        rotation::resume_retirement(&local, entries)?;
        return Ok(local.identity);
    }
    if has_traces(saved, entries)? {
        return Err(Trouble::NeedsRecovery.into());
    }
    let seed = new_seed()?;
    let identity = ManagedIdentity::ml_dsa_44(Uuid::now_v7().to_string(), &seed);
    let record = seed_record(ACTIVE, &identity, "", &seed);
    entries.set(ACTIVE, &record)?;
    if entries.get(ACTIVE)?.as_ref() != Some(&record) {
        return Err(Trouble::NeedsRecovery.into());
    }
    Ok(identity)
}

fn new_seed() -> Result<Zeroizing<[u8; 32]>, Failure> {
    let mut seed = Zeroizing::new([0; 32]);
    getrandom::fill(&mut *seed).map_err(|_| {
        failure(
            "managed_identity",
            "random_unavailable",
            FailureCategory::Internal,
        )
    })?;
    Ok(seed)
}

fn has_traces(saved: &SavedIdentity, entries: &mut dyn Entries) -> Result<bool, Failure> {
    if saved.other_traces
        || !saved.installation_id.is_empty()
        || saved
            .pending_installation_id
            .as_ref()
            .is_some_and(|id| !id.is_empty())
    {
        return Ok(true);
    }
    any_present(entries, &TRACES)
}

fn any_present(entries: &mut dyn Entries, names: &[&str]) -> Result<bool, Failure> {
    for name in names {
        if entries.get(name)?.is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn find(saved: &SavedIdentity, entries: &mut dyn Entries) -> Result<Option<Local>, Trouble> {
    let active = read_seed(entries, ACTIVE)?;
    let marker = entries.get(ROTATION_INTENT)?;
    let staged = read_seed(entries, STAGED)?;
    let committed = entries.get(ROTATION_COMMITTED)?;
    let legacy_kept = entries.get(ROTATION_LEGACY)?;
    let approval = entries.get(ROTATION_PRIMARY)?;
    let marker = marker.as_ref().map(Secret::expose);

    let Some(active) = active else {
        require(committed.is_none() && legacy_kept.is_none() && approval.is_none())?;
        let legacy = read_legacy(saved, entries)?;
        match (&staged, &legacy) {
            (None, _) => require(marker.is_none())?,
            (Some(_), None) => return Err(Trouble::NeedsRecovery),
            (Some(staged), Some(legacy)) => require(
                staged.retired_public_key == legacy.public_key
                    && staged.identity.installation_id == legacy.installation_id
                    && marker.is_none_or(|marker| marker == staged.rotation_marker()),
            )?,
        }
        return Ok(legacy.map(|identity| Local {
            identity,
            retired_public_key: String::new(),
        }));
    };

    let id = &active.identity.installation_id;
    match saved.installation_id.trim() {
        "" => {
            let user = entries.get(names::OPENROUTER_MANAGED_USER_INSTALLATION)?;
            let known = [
                saved.pending_installation_id.as_deref(),
                user.as_ref().map(Secret::expose),
            ];
            require(
                known
                    .into_iter()
                    .flatten()
                    .all(|known| known.is_empty() || known == id),
            )?;
        }
        saved => require(saved == id)?,
    }
    if active.retired_public_key.is_empty() {
        require(
            marker.is_none()
                && staged.is_none()
                && committed.is_none()
                && legacy_kept.is_none()
                && approval.is_none()
                && !any_present(entries, &LEGACY)?,
        )?;
        return Ok(Some(active));
    }
    let expected = active.rotation_marker();
    require(
        marker == Some(&expected)
            && staged.is_none_or(|staged| staged.matches(&active))
            && committed
                .as_ref()
                .is_none_or(|committed| committed.expose() == expected),
    )?;
    if let Some(approval) = approval {
        let scope = approval
            .expose()
            .strip_prefix(&expected)
            .and_then(|rest| rest.strip_prefix(":primary:"))
            .ok_or(Trouble::NeedsRecovery)?;
        decode_32(scope)?;
        require(legacy_kept.is_some() || committed.is_some())?;
    }
    Ok(Some(active))
}

fn read_legacy(
    saved: &SavedIdentity,
    entries: &mut dyn Entries,
) -> Result<Option<ManagedIdentity>, Trouble> {
    let private = entries.get(LEGACY_PRIVATE)?;
    let public = entries.get(LEGACY_PUBLIC)?;
    let binding = entries.get(LEGACY_BINDING)?;
    let (private, public, binding) = match (private, public, binding) {
        (None, None, None) => return Ok(None),
        (Some(private), Some(public), Some(binding)) => (private, public, binding),
        _ => return Err(Trouble::NeedsRecovery),
    };
    let mut identity = ManagedIdentity::ed25519(String::new(), &*decode_32(private.expose())?);
    require(identity.public_key == public.expose())?;
    let known = saved.installation_id.trim();
    let candidates = if is_uuid7(known) {
        [Some(known.to_owned()), None]
    } else {
        let user = entries.get(names::OPENROUTER_MANAGED_USER_INSTALLATION)?;
        [
            saved.pending_installation_id.clone(),
            user.map(|user| user.expose().to_owned()),
        ]
    };
    identity.installation_id = candidates
        .into_iter()
        .flatten()
        .find(|id| is_uuid7(id) && binding.expose() == digest(&lines(&[id, &identity.public_key])))
        .ok_or(Trouble::NeedsRecovery)?;
    Ok(Some(identity))
}

fn read_seed(entries: &mut dyn Entries, slot: &str) -> Result<Option<Local>, Trouble> {
    let Some(record) = entries.get(slot)? else {
        return Ok(None);
    };
    let record = record.expose();
    require(record.len() <= RECORD_LIMIT)?;
    let parts = record
        .strip_prefix(&seed_prefix(slot))
        .ok_or(Trouble::NeedsRecovery)?;
    let mut parts = parts.split(':');
    let (Some(id), Some(retired), Some(seed), Some(fingerprint), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return Err(Trouble::NeedsRecovery);
    };
    require(is_uuid7(id))?;
    if !retired.is_empty() || slot == STAGED {
        decode_32(retired)?;
    }
    let identity = ManagedIdentity::ml_dsa_44(id.to_owned(), &*decode_32(seed)?);
    require(fingerprint == seed_fingerprint(slot, &identity, retired))?;
    Ok(Some(Local {
        identity,
        retired_public_key: retired.to_owned(),
    }))
}

fn seed_prefix(slot: &str) -> String {
    format!("pph-id:2:{slot}:{ML_DSA_44}:")
}

fn seed_record(slot: &str, identity: &ManagedIdentity, retired: &str, seed: &[u8; 32]) -> Secret {
    let seed = Zeroizing::new(encode(seed));
    Secret::from(format!(
        "{}{}:{retired}:{}:{}",
        seed_prefix(slot),
        identity.installation_id,
        *seed,
        seed_fingerprint(slot, identity, retired),
    ))
}

fn seed_fingerprint(slot: &str, identity: &ManagedIdentity, retired: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(lines(&[
        "puripuly-heart:managed-identity-storage:v2",
        slot,
        ML_DSA_44,
        &identity.installation_id,
        retired,
    ]));
    hash.update("\n");
    if let Key::MlDsa44(key) = &identity.key {
        hash.update(key.verifying_key().encode());
    }
    encode(&hash.finalize())
}

fn require(holds: bool) -> Result<(), Trouble> {
    holds.then_some(()).ok_or(Trouble::NeedsRecovery)
}

fn decode_32(value: &str) -> Result<Zeroizing<[u8; 32]>, Trouble> {
    let bytes = URL_SAFE_NO_PAD.decode(value).map(Zeroizing::new);
    bytes
        .ok()
        .and_then(|bytes| bytes.as_slice().try_into().ok())
        .map(Zeroizing::new)
        .ok_or(Trouble::NeedsRecovery)
}

fn is_uuid7(value: &str) -> bool {
    Uuid::try_parse(value).is_ok_and(|id| {
        id.get_version_num() == 7 && id.get_variant() == Variant::RFC4122 && id.to_string() == value
    })
}

fn lines(lines: &[&str]) -> String {
    lines.join("\n")
}

fn digest(text: &str) -> String {
    encode(&Sha256::digest(text))
}

fn encode(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

#[cfg(test)]
mod tests;
