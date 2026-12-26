use serde::Serialize;

use super::{
    ACTIVE, ED25519, Key, LEGACY, LEGACY_BINDING, LEGACY_PRIVATE, LEGACY_PUBLIC, Local, ML_DSA_44,
    ManagedIdentity, ROTATION_COMMITTED, ROTATION_INTENT, ROTATION_LEGACY, ROTATION_PRIMARY,
    STAGED, SavedIdentity, Trouble, decode_32, digest, find, lines, new_seed, read_legacy,
    read_seed, require, seed_record,
};
use crate::{Secret, entries::Entries};

const PATH: &str = "/v1/installation/rotate";

#[derive(Debug)]
pub struct Rotation {
    legacy: ManagedIdentity,
    replacement: ManagedIdentity,
    activated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RotationRequest {
    pub installation_id: String,
    pub old_public_key: String,
    pub new_public_key: String,
    pub operation_id: String,
    pub nonce: String,
    pub signed_at: String,
    pub old_signature: String,
    pub new_signature: String,
}

impl Rotation {
    pub fn request(&self, nonce: &str, signed_at: &str) -> RotationRequest {
        let operation = self.operation_id();
        let text = self.signed_text(&operation, nonce, signed_at);
        RotationRequest {
            installation_id: self.legacy.installation_id.clone(),
            old_public_key: self.legacy.public_key.clone(),
            new_public_key: self.replacement.public_key.clone(),
            operation_id: operation,
            nonce: nonce.to_owned(),
            signed_at: signed_at.to_owned(),
            old_signature: self.legacy.key.sign(&text),
            new_signature: self.replacement.key.sign(&text),
        }
    }

    pub fn replacement(&self) -> &ManagedIdentity {
        &self.replacement
    }

    pub fn into_legacy(self) -> Option<ManagedIdentity> {
        (!self.activated).then_some(self.legacy)
    }

    pub(super) fn signed_text(&self, operation: &str, nonce: &str, signed_at: &str) -> String {
        lines(&[
            "puripuly-heart:installation-rotate:v1",
            "POST",
            PATH,
            &self.legacy.installation_id,
            ED25519,
            &self.legacy.public_key,
            ML_DSA_44,
            &self.replacement.public_key,
            operation,
            nonce,
            signed_at,
        ])
    }

    fn operation_id(&self) -> String {
        operation_id(&self.replacement, &self.legacy.public_key)
    }
}

pub(super) fn operation_id(replacement: &ManagedIdentity, retired: &str) -> String {
    digest(&lines(&[
        "puripuly-heart:installation-rotation-id:v1",
        &replacement.installation_id,
        retired,
        &replacement.public_key,
    ]))
}

pub(crate) fn begin(
    saved: &SavedIdentity,
    broker: &str,
    entries: &mut dyn Entries,
) -> Result<Option<Rotation>, Trouble> {
    let active = find(saved, entries)?.ok_or(Trouble::NeedsRecovery)?;
    require(saved.installation_id == active.identity.installation_id)?;
    if let Key::Ed25519(_) = active.identity.key {
        let replacement = stage(&active.identity, entries)?;
        return Ok(Some(Rotation {
            legacy: active.identity,
            replacement,
            activated: false,
        }));
    }
    if active.retired_public_key.is_empty() || entries.get(ROTATION_COMMITTED)?.is_some() {
        return Ok(None);
    }
    let kept = read_kept(&active, entries)?;
    if entries.get(ROTATION_PRIMARY)? == Some(approval(&active, broker)) {
        return Ok(None);
    }
    let legacy = match kept {
        Some(legacy) => legacy,
        None => read_legacy(saved, entries)?.ok_or(Trouble::NeedsRecovery)?,
    };
    require(legacy.public_key == active.retired_public_key)?;
    Ok(Some(Rotation {
        legacy,
        replacement: active.identity,
        activated: true,
    }))
}

pub(crate) fn finish(
    saved: &SavedIdentity,
    rotation: Rotation,
    provisional_for: Option<&str>,
    entries: &mut dyn Entries,
) -> Result<ManagedIdentity, Trouble> {
    let Rotation {
        legacy,
        replacement,
        ..
    } = rotation;
    require(saved.installation_id == legacy.installation_id)?;
    let mut active = find(saved, entries)?.ok_or(Trouble::NeedsRecovery)?;
    if active.identity.is(&legacy) {
        let staged = read_seed(entries, STAGED)?.ok_or(Trouble::NeedsRecovery)?;
        require(staged.identity.is(&replacement) && entries.get(ROTATION_INTENT)?.is_some())?;
        let record = record(ACTIVE, &staged)?;
        write_new(entries, ACTIVE, &record)?;
        active = staged;
    }
    require(active.identity.is(&replacement) && active.retired_public_key == legacy.public_key)?;
    if entries.get(ROTATION_COMMITTED)?.is_none() {
        match provisional_for {
            None => write_new(
                entries,
                ROTATION_COMMITTED,
                &active.rotation_marker().into(),
            )?,
            Some(broker) => keep_provisionally(&active, &legacy, broker, entries)?,
        }
    }
    resume_retirement(&active, entries)?;
    Ok(active.identity)
}

pub(super) fn resume_retirement(active: &Local, entries: &mut dyn Entries) -> Result<(), Trouble> {
    if active.retired_public_key.is_empty() {
        return Ok(());
    }
    let committed = entries.get(ROTATION_COMMITTED)?.is_some();
    if !committed && read_kept(active, entries)?.is_none() {
        return Ok(());
    }
    retire_legacy(active, entries)?;
    if committed {
        for name in [ROTATION_PRIMARY, ROTATION_LEGACY, STAGED] {
            retire(entries, name)?;
        }
    }
    Ok(())
}

fn stage(legacy: &ManagedIdentity, entries: &mut dyn Entries) -> Result<ManagedIdentity, Trouble> {
    let staged = match read_seed(entries, STAGED)? {
        Some(staged) => staged,
        None => {
            let seed = new_seed()?;
            let staged = Local {
                identity: ManagedIdentity::ml_dsa_44(legacy.installation_id.clone(), &seed),
                retired_public_key: legacy.public_key.clone(),
            };
            let record = seed_record(STAGED, &staged.identity, &legacy.public_key, &seed);
            write_new(entries, STAGED, &record)?;
            staged
        }
    };
    if entries.get(ROTATION_INTENT)?.is_none() {
        write_new(entries, ROTATION_INTENT, &staged.rotation_marker().into())?;
    }
    Ok(staged.identity)
}

fn keep_provisionally(
    active: &Local,
    legacy: &ManagedIdentity,
    broker: &str,
    entries: &mut dyn Entries,
) -> Result<(), Trouble> {
    if read_kept(active, entries)?.is_none() {
        let Key::Ed25519(key) = &legacy.key else {
            return Err(Trouble::NeedsRecovery);
        };
        let seed = zeroize::Zeroizing::new(super::encode(key.as_bytes()));
        let record = Secret::from(format!("{}{}", kept_prefix(active), *seed));
        write_new(entries, ROTATION_LEGACY, &record)?;
    }
    let approval = approval(active, broker);
    if entries.get(ROTATION_PRIMARY)?.as_ref() != Some(&approval) {
        entries.set(ROTATION_PRIMARY, &approval)?;
        require(entries.get(ROTATION_PRIMARY)?.as_ref() == Some(&approval))?;
    }
    Ok(())
}

fn read_kept(
    active: &Local,
    entries: &mut dyn Entries,
) -> Result<Option<ManagedIdentity>, Trouble> {
    let Some(record) = entries.get(ROTATION_LEGACY)? else {
        return Ok(None);
    };
    let seed = record.expose().strip_prefix(&kept_prefix(active));
    let seed = decode_32(seed.ok_or(Trouble::NeedsRecovery)?)?;
    let id = active.identity.installation_id.clone();
    let legacy = ManagedIdentity::ed25519(id, &seed);
    require(legacy.public_key == active.retired_public_key)?;
    Ok(Some(legacy))
}

fn retire_legacy(active: &Local, entries: &mut dyn Entries) -> Result<(), Trouble> {
    let retired = &active.retired_public_key;
    let private = entries.get(LEGACY_PRIVATE)?;
    let public = entries.get(LEGACY_PUBLIC)?;
    let binding = entries.get(LEGACY_BINDING)?;
    let bound = digest(&lines(&[&active.identity.installation_id, retired]));
    require(
        public.is_none_or(|public| public.expose() == retired)
            && binding.is_none_or(|binding| binding.expose() == bound),
    )?;
    if let Some(private) = private {
        let seed = decode_32(private.expose())?;
        require(ManagedIdentity::ed25519(String::new(), &seed).public_key == *retired)?;
    }
    for name in LEGACY {
        retire(entries, name)?;
    }
    Ok(())
}

fn retire(entries: &mut dyn Entries, name: &str) -> Result<(), Trouble> {
    if entries.get(name)?.is_some() {
        entries.delete(name)?;
        require(entries.get(name)?.is_none())?;
    }
    Ok(())
}

fn write_new(entries: &mut dyn Entries, name: &str, value: &Secret) -> Result<(), Trouble> {
    require(entries.get(name)?.is_none())?;
    entries.set(name, value)?;
    require(entries.get(name)?.as_ref() == Some(value))
}

fn record(slot: &str, local: &Local) -> Result<Secret, Trouble> {
    let Key::MlDsa44(key) = &local.identity.key else {
        return Err(Trouble::NeedsRecovery);
    };
    let seed = zeroize::Zeroizing::new((*key.as_seed()).into());
    Ok(seed_record(
        slot,
        &local.identity,
        &local.retired_public_key,
        &seed,
    ))
}

fn approval(active: &Local, broker: &str) -> Secret {
    format!("{}:primary:{}", active.rotation_marker(), digest(broker)).into()
}

fn kept_prefix(active: &Local) -> String {
    format!(
        "pph-id:2:{ED25519}:{}:{}:",
        active.identity.installation_id,
        active.rotation_marker()
    )
}
