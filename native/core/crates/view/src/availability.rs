use std::collections::{BTreeMap, BTreeSet};

use puripuly_base::Channel;
use puripuly_messages::{NeedKind, SettingsChanges, UnavailableReason};
use puripuly_settings::{Settings, TranslationModel, Verification, VerifiedProvider};

use crate::choices::{RECOGNITION, TRANSLATION};
use crate::evidence::{Evidence, Keys};
use crate::keys::CREDENTIALS;
use crate::plan::plan_settings;
use crate::project::{DIRECT_VOICE, recognition_choice, translation_choice};
use crate::readiness::{Check, Scope};

type Reasons<Key> = BTreeMap<Key, Vec<UnavailableReason>>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Availability {
    pub own: Reasons<&'static str>,
    pub peer: Reasons<&'static str>,
    pub translation: Reasons<&'static str>,
    pub connection: Reasons<String>,
    pub extension: Reasons<String>,
}

pub fn inspect_availability(
    settings: &Settings,
    committed: &Settings,
    evidence: &Evidence,
) -> Availability {
    let doubted = unproven(committed, &evidence.keys);
    let check = Check {
        committed,
        evidence,
        doubted: &doubted,
    };
    let inspect = |changes: SettingsChanges, scope: Scope| {
        let plan = plan_settings(settings, changes, None, evidence).ok()?;
        Some(check.inspect(&plan.settings, scope))
    };
    let mut found = Availability::default();
    for (value, _) in RECOGNITION {
        let chosen = || Some(value.to_owned());
        let own = SettingsChanges {
            recognition_self: chosen(),
            ..Default::default()
        };
        found
            .own
            .extend(inspect(own, Scope::Own).map(|reasons| (value, reasons)));
        let peer = SettingsChanges {
            recognition_peer: chosen(),
            ..Default::default()
        };
        found
            .peer
            .extend(inspect(peer, Scope::Peer).map(|reasons| (value, reasons)));
    }
    for (value, _) in TRANSLATION {
        let changes = SettingsChanges {
            translation_selection: Some(value.to_owned()),
            ..Default::default()
        };
        let scope = if value == DIRECT_VOICE {
            Scope::Own
        } else {
            Scope::Translation
        };
        found
            .translation
            .extend(inspect(changes, scope).map(|reasons| (value, reasons)));
    }
    if settings.uses_direct_voice(Channel::Own) {
        return found;
    }
    let model = &settings.intent.translation.model;
    for connection in model.connections() {
        let value = connection.as_str().to_owned();
        let changes = SettingsChanges {
            translation_connection: Some(value.clone()),
            ..Default::default()
        };
        found
            .connection
            .extend(inspect(changes, Scope::Translation).map(|reasons| (value, reasons)));
    }
    if *model == TranslationModel::CustomHttp {
        for extension in evidence.extensions.iter().flatten() {
            let changes = SettingsChanges {
                translation_http_extension_id: Some(extension.id.clone()),
                ..Default::default()
            };
            found.extension.extend(
                inspect(changes, Scope::Translation).map(|reasons| (extension.id.clone(), reasons)),
            );
        }
    }
    found
}

impl Availability {
    pub fn trusting(mut self, committed: &Settings, keys: &Keys) -> Self {
        let trusted: BTreeSet<&str> = unproven(committed, keys)
            .into_iter()
            .filter(|key| !keys.rejected(key))
            .collect();
        for reasons in self
            .own
            .values_mut()
            .chain(self.peer.values_mut())
            .chain(self.translation.values_mut())
        {
            reasons.retain(|reason| {
                reason.needs.as_ref().is_none_or(|need| {
                    need.kind != NeedKind::Credential || !trusted.contains(need.id.as_str())
                })
            });
        }
        self
    }

    pub fn recognition_blocks(
        &self,
        settings: &Settings,
        channel: Channel,
    ) -> &[UnavailableReason] {
        let found = match channel {
            Channel::Own => &self.own,
            Channel::Peer => &self.peer,
        };
        found
            .get(recognition_choice(settings, channel))
            .map_or(&[], Vec::as_slice)
    }

    pub fn translation_blocks(&self, settings: &Settings) -> &[UnavailableReason] {
        self.translation
            .get(translation_choice(settings))
            .map_or(&[], Vec::as_slice)
    }
}

pub(crate) fn verified(settings: &Settings, provider: &str) -> bool {
    let Some(provider) = VerifiedProvider::parse(provider) else {
        return false;
    };
    let entry = settings.state.provider_verification.get(provider);
    if provider != VerifiedProvider::Openai {
        return entry.is_verified();
    }
    match entry {
        Verification::Checked(found) => {
            entry.is_verified()
                && found.provider == "openai"
                && found.secret_key == "openai_api_key"
                && found
                    .verifier_context
                    .get("model")
                    .and_then(|model| model.as_str())
                    == Some(puripuly_settings::OPENAI_GPT_6_LUNA)
        }
        Verification::Unknown => false,
    }
}

pub fn unproven(settings: &Settings, keys: &Keys) -> BTreeSet<&'static str> {
    CREDENTIALS
        .iter()
        .filter(|credential| {
            credential
                .provider
                .is_some_and(|provider| !verified(settings, provider))
                && keys.stored(credential.id)
        })
        .map(|credential| credential.id)
        .collect()
}
