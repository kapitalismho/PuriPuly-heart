use puripuly_base::Channel;
use puripuly_messages::{
    Message, PresetSlot as SlotView, PresetSlotState, PresetValues, PresetsState, UnavailableReason,
};
use puripuly_settings::{PresetSlot, Settings, TranslationModel};

use crate::evidence::Evidence;
use crate::project::{language_values, recognition_choice, translation_choice};
use crate::readiness::{Check, Scope};

pub fn presets_section(
    settings: &Settings,
    evidence: Option<&Evidence>,
    running: impl Fn(&Settings) -> bool,
) -> PresetsState {
    let presets = &settings.intent.presets;
    let slots = presets
        .slots
        .iter()
        .map(|slot| {
            let active = presets.active_slot == Some(slot.slot);
            let candidate = slot
                .configuration
                .as_ref()
                .map(|saved| settings.materialize(saved));
            let reasons = match evidence {
                Some(evidence) => preset_problems(settings, slot, evidence),
                None => Vec::new(),
            };
            let state = match (evidence, &slot.configuration, &candidate) {
                (None, Some(_), _) => PresetSlotState::Checking,
                (Some(_), _, _) if !reasons.is_empty() => PresetSlotState::Unavailable,
                (_, Some(_), _) if !active => PresetSlotState::Saved,
                (_, Some(saved), _) if !settings.matches(saved) => PresetSlotState::Modified,
                (_, _, Some(candidate)) if running(candidate) => PresetSlotState::Running,
                (_, Some(_), _) => PresetSlotState::NotRunning,
                (_, None, _) => PresetSlotState::Empty,
            };
            SlotView {
                slot: slot.slot,
                alias: slot.alias.clone(),
                revision: slot.revision,
                state,
                active,
                needs: reasons.iter().find_map(|reason| reason.needs.clone()),
                reasons: reasons.into_iter().map(|reason| reason.message).collect(),
                values: candidate.as_ref().map(preset_values),
            }
        })
        .collect();
    PresetsState {
        active_slot: presets.active_slot,
        slots,
    }
}

pub fn preset_problems(
    settings: &Settings,
    slot: &PresetSlot,
    evidence: &Evidence,
) -> Vec<UnavailableReason> {
    if slot.invalid_configuration {
        return vec![problem(
            "presets.error.invalid_snapshot_resave",
            "invalid_snapshot_resave",
        )];
    }
    let Some(configuration) = &slot.configuration else {
        return Vec::new();
    };
    candidate_problems(
        settings,
        Some(slot),
        &settings.materialize(configuration),
        evidence,
    )
}

pub fn candidate_problems(
    settings: &Settings,
    slot: Option<&PresetSlot>,
    candidate: &Settings,
    evidence: &Evidence,
) -> Vec<UnavailableReason> {
    if let Some(problem) = slot.and_then(|slot| extension_problem(slot, candidate, evidence)) {
        return vec![problem];
    }
    Check {
        committed: settings,
        evidence,
        doubted: &Default::default(),
    }
    .inspect(candidate, Scope::Everything)
}

fn extension_problem(
    slot: &PresetSlot,
    candidate: &Settings,
    evidence: &Evidence,
) -> Option<UnavailableReason> {
    let translation = &candidate.intent.translation;
    if translation.model != TranslationModel::CustomHttp {
        return None;
    }
    let Some(saved) = &slot.http_extension_fingerprint else {
        return Some(problem(
            "availability.preset_extension_unbound",
            "Translation: save this preset again with the selected HTTP extension installed.",
        ));
    };
    let installed = evidence
        .extensions
        .iter()
        .flatten()
        .find(|extension| Some(&extension.id) == translation.http_extension_id.as_ref());
    match installed {
        None => Some(problem(
            "availability.preset_extension_missing",
            "Translation: restore the HTTP extension saved in this preset.",
        )),
        Some(extension) if extension.fingerprint != *saved => Some(problem(
            "availability.preset_extension_changed",
            "Translation: the saved HTTP extension changed; restore it or replace this preset.",
        )),
        Some(_) => None,
    }
}

fn problem(id: &str, text: &str) -> UnavailableReason {
    UnavailableReason {
        message: Message::new(id),
        text: text.to_owned(),
        needs: None,
    }
}

fn preset_values(settings: &Settings) -> PresetValues {
    let languages = language_values(settings);
    PresetValues(
        [
            ("languages.source", languages.source),
            ("languages.secondary_source", languages.secondary_source),
            ("languages.target", languages.target),
            ("languages.secondary_target", languages.secondary_target),
            ("languages.peer_source", languages.peer_source),
            ("languages.peer_target", languages.peer_target),
            (
                "recognition.self",
                recognition_choice(settings, Channel::Own),
            ),
            (
                "recognition.peer",
                recognition_choice(settings, Channel::Peer),
            ),
            ("translation.selection", translation_choice(settings)),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect(),
    )
}
