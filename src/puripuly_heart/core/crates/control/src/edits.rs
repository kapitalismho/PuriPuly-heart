use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_captions as captions;
use puripuly_catalog::{Outcome, PresetRef, PresetRefusal, Selector, Status};
use puripuly_messages::renderer::Calibration;
use puripuly_messages::{Message, OperationStatus, SettingsChanges};
use puripuly_settings::{
    OverlayAnchor, PresetConfiguration, PresetError, PresetSlot, Settings, TranslationModel,
};
use puripuly_view::{
    Rejection, candidate_problems, check_listed, loopback_target, loopback_value, plan_settings,
    preset_problems, supports,
};
use serde_json::{Map, Number, Value, json};

use crate::answer::Answer;
use crate::core::{Edited, Held};
use crate::spoken::Denied;

const PRESETS: &str = "presets.error";
const UNLISTED: &str = "settings.rejected.choice";
const DEEPGRAM: &str = "deepgram";
const QWEN: &str = "qwen_audio";

pub(crate) enum Snapshot {
    Current,
    Given(Map<String, Value>),
    Changed {
        changes: Box<SettingsChanges>,
        base: Option<u8>,
        swap: Option<Channel>,
    },
}

pub(crate) fn planned(
    held: &Held<'_>,
    base: &Settings,
    changes: SettingsChanges,
    swap: Option<Channel>,
) -> Result<Settings, Rejection> {
    let plan = plan_settings(base, changes, swap, held.evidence)?;
    check_listed(held.settings, &plan, held.evidence)?;
    let mut settings = plan.settings;
    if let Some(value) = &plan.loopback_target {
        let target = loopback_target(value).map_err(|_| Rejection {
            field: "audio.loopback_target",
            reason: Message::new(UNLISTED),
        })?;
        settings.set_capture_target(target);
    }
    Ok(settings)
}

pub(crate) fn preset_base(settings: &Settings, slot: Option<u8>) -> Settings {
    slot.and_then(|slot| settings.intent.presets.slot(slot)?.configuration.as_ref())
        .map_or_else(|| settings.clone(), |saved| settings.materialize(saved))
}

fn can_listen_to(held: &Held<'_>, value: &str) -> bool {
    let offered = &held.evidence.devices.loopback;
    value == loopback_value(&held.settings.intent.desktop_audio.capture_target)
        || offered
            .iter()
            .any(|target| target.selectable && target.value == value)
}

pub(crate) fn apply_changes(
    held: &Held<'_>,
    changes: SettingsChanges,
    swap: Option<Channel>,
) -> Edited {
    let target = changes.audio_loopback_target.clone();
    let settings = match planned(held, held.settings, changes, swap) {
        Ok(settings) => settings,
        Err(rejection) => return Edited::Answer(Answer::misplaced(rejection)),
    };
    if target.is_some_and(|target| !can_listen_to(held, &target)) {
        return Edited::Answer(Outcome::audio_target_unavailable().into());
    }
    if settings == *held.settings {
        return Edited::Answer(Answer::noop());
    }
    let unsuited = unsuited_language(held.settings, &settings);
    Edited::shaped(settings, move |mut answer| {
        if let Some(message) = unsuited
            && matches!(answer.outcome.status, Status::Applied | Status::Degraded)
        {
            answer.shown.status = OperationStatus::Degraded;
            answer.shown.message = Some(message);
        }
        answer
    })
}

fn unsuited_language(before: &Settings, after: &Settings) -> Option<Message> {
    let source = &after.intent.languages.source_language;
    if *source == before.intent.languages.source_language {
        return None;
    }
    let provider = after.intent.stt.provider.as_str();
    let warning = match provider {
        DEEPGRAM if !supports(DEEPGRAM, source) && supports(QWEN, source) => {
            "warning.deepgram_suggest_qwen"
        }
        QWEN if !supports(QWEN, source) && supports(DEEPGRAM, source) => {
            "warning.qwen_suggest_deepgram"
        }
        _ => return None,
    };
    Some(Message::new(warning).with("language", Message::new(format!("language.{source}"))))
}

pub(crate) fn edit_settings(held: &Held<'_>, edit: impl FnOnce(&mut Settings)) -> Edited {
    let mut settings = held.settings.clone();
    edit(&mut settings);
    if settings == *held.settings {
        Edited::Answer(Answer::applied())
    } else {
        Edited::save(settings)
    }
}

fn refused(at: PresetRef, refusal: PresetRefusal) -> Edited {
    told(Outcome::preset_refused(at, refusal))
}

fn told(outcome: Outcome) -> Edited {
    Edited::Answer(preset(outcome))
}

fn preset(outcome: Outcome) -> Answer {
    Answer::explained(outcome, Some(PRESETS))
}

fn told_as(mut answer: Answer, before: &Answer) -> Answer {
    answer
        .shown
        .diagnostic_id
        .clone_from(&before.shown.diagnostic_id);
    answer
}

fn at(slot: &PresetSlot) -> PresetRef {
    PresetRef {
        slot: slot.slot,
        revision: slot.revision.unsigned_abs(),
    }
}

fn found(
    slot: Option<&PresetSlot>,
    revision: Option<u64>,
) -> Result<(&PresetSlot, PresetRef), Edited> {
    let slot = slot.ok_or_else(|| told(Outcome::unknown_preset()))?;
    let at = at(slot);
    if revision.is_some_and(|revision| revision != at.revision) {
        return Err(refused(at, PresetRefusal::RevisionConflict));
    }
    Ok((slot, at))
}

fn keep_slot(
    held: &Held<'_>,
    slot: u8,
    edit: impl FnOnce(&mut Settings),
    finish: impl FnOnce(Outcome) -> Outcome + Send + 'static,
) -> Edited {
    let mut settings = held.settings.clone();
    edit(&mut settings);
    let place = |settings: &Settings| {
        settings
            .intent
            .presets
            .slot(slot)
            .map_or(PresetRef { slot, revision: 0 }, at)
    };
    let (before, after) = (place(held.settings), place(&settings));
    Edited::shaped(settings, move |answer| {
        if answer.saved() {
            let outcome = if answer.outcome.status == Status::Applied {
                Outcome::preset_saved(after, true)
            } else {
                answer.outcome.for_preset(after).with("saved", true)
            };
            preset(finish(outcome))
        } else {
            told_as(preset(Outcome::preset_not_saved(before)), &answer)
        }
    })
}

pub(crate) fn save_preset(
    held: &Held<'_>,
    slot: u8,
    revision: Option<u64>,
    snapshot: Snapshot,
) -> Edited {
    let settings = held.settings;
    let presets = &settings.intent.presets;
    let (slot, at) = match found(presets.slot(slot), revision) {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let edited = !matches!(snapshot, Snapshot::Current);
    let configuration = match snapshot {
        Snapshot::Current => settings.snapshot().map(|saved| (settings.clone(), saved)),
        Snapshot::Given(raw) => PresetConfiguration::from_json(&raw).and_then(|wanted| {
            let source = settings.materialize(&wanted);
            if !source.matches(&wanted) {
                return Err(PresetError::Invalid);
            }
            let saved = source.snapshot()?;
            Ok((source, saved))
        }),
        Snapshot::Changed {
            changes,
            base,
            swap,
        } => match planned(held, &preset_base(settings, base), *changes, swap) {
            Ok(source) => source.snapshot().map(|saved| (source, saved)),
            Err(rejection) => return Edited::Answer(Answer::misplaced(rejection)),
        },
    };
    let (source, configuration) = match configuration {
        Ok(found) => found,
        Err(PresetError::Private) => return refused(at, PresetRefusal::InlineCredentials),
        Err(PresetError::Invalid) => return refused(at, PresetRefusal::InvalidConfiguration),
    };
    let translation = &source.intent.translation;
    let extended = translation.model == TranslationModel::CustomHttp;
    let fingerprint = extended
        .then(|| {
            let id = translation.http_extension_id.as_ref()?;
            let installed = held.evidence.extensions.iter().flatten();
            Some(
                installed
                    .into_iter()
                    .find(|found| found.id == *id)?
                    .fingerprint
                    .clone(),
            )
        })
        .flatten();
    let unbound = extended && fingerprint.is_none();
    let updated = PresetSlot {
        configuration: Some(configuration),
        invalid_configuration: false,
        http_extension_fingerprint: fingerprint,
        ..slot.clone()
    };
    let problems = if edited || unbound {
        preset_problems(settings, &updated, held.evidence)
    } else {
        Vec::new()
    };
    if updated == *slot && (edited || presets.active_slot == Some(slot.slot)) {
        return told(Outcome::preset_saved(at, false).with_preset_problems(&problems));
    }
    keep_slot(
        held,
        at.slot,
        |settings| settings.intent.presets.update(updated, !edited),
        move |outcome| outcome.with_preset_problems(&problems),
    )
}

pub(crate) fn rename_preset(
    held: &Held<'_>,
    slot: u8,
    revision: Option<u64>,
    alias: &str,
) -> Edited {
    let presets = &held.settings.intent.presets;
    let (slot, at) = match found(presets.slot(slot), revision) {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let alias = if alias.trim().is_empty() {
        String::new()
    } else {
        match puripuly_settings::clean_alias(alias) {
            Some(alias) => alias,
            None => return refused(at, PresetRefusal::InvalidAlias),
        }
    };
    if presets
        .resolve(&alias)
        .is_some_and(|other| other.slot != slot.slot)
    {
        return refused(at, PresetRefusal::DuplicateAlias);
    }
    if alias == slot.alias {
        return told(Outcome::preset_saved(at, false));
    }
    let renamed = PresetSlot {
        alias,
        ..slot.clone()
    };
    keep_slot(
        held,
        at.slot,
        |settings| settings.intent.presets.update(renamed, false),
        |outcome| outcome,
    )
}

pub(crate) fn clear_preset(held: &Held<'_>, slot: u8, revision: u64) -> Edited {
    match found(held.settings.intent.presets.slot(slot), Some(revision)) {
        Ok(_) => keep_slot(
            held,
            slot,
            |settings| settings.intent.presets.clear(slot),
            |outcome| outcome,
        ),
        Err(refused) => refused,
    }
}

pub(crate) fn activate_preset(held: &Held<'_>, slot: Option<u8>) -> Edited {
    let saved = |outcome: Outcome| preset(outcome.with("saved", true));
    if held.settings.intent.presets.active_slot == slot {
        return Edited::Answer(saved(Outcome::new(Status::Applied)));
    }
    let mut settings = held.settings.clone();
    settings.intent.presets.active_slot = slot;
    Edited::shaped(settings, move |answer| {
        if answer.saved() {
            if answer.outcome.status == Status::Applied {
                saved(Outcome::new(Status::Applied))
            } else {
                saved(answer.outcome)
            }
        } else {
            let outcome = Outcome::new(Status::PersistenceFailed).with("saved", false);
            told_as(preset(outcome), &answer)
        }
    })
}

pub(crate) fn apply_preset(held: &Held<'_>, selector: &Selector, revision: Option<u64>) -> Edited {
    let presets = &held.settings.intent.presets;
    let slot = match selector {
        Selector::Slot(slot) => presets.slot(*slot),
        Selector::Alias(alias) => presets.resolve(alias),
    };
    let (slot, at) = match found(slot, revision) {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    if slot.invalid_configuration {
        return refused(at, PresetRefusal::Unreadable);
    }
    let Some(configuration) = &slot.configuration else {
        return refused(at, PresetRefusal::Empty);
    };
    let reasons = preset_problems(held.settings, slot, held.evidence);
    if !reasons.is_empty() {
        return told(Outcome::preset_unavailable(at, &reasons));
    }
    let mut candidate = held.settings.materialize(configuration);
    candidate.intent.presets.active_slot = Some(at.slot);
    adopt(held, candidate, Some(at.slot), move |outcome| {
        preset(outcome.for_preset(at))
    })
}

fn adopt(
    held: &Held<'_>,
    candidate: Settings,
    slot: Option<u8>,
    told: impl Fn(Outcome) -> Answer + Send + 'static,
) -> Edited {
    let told = move |outcome: Outcome, saved: bool| match slot.filter(|_| saved) {
        Some(slot) => told(outcome.with("active_slot", slot)),
        None => told(outcome),
    };
    let converged = held.settings.same_configuration(&candidate)
        && held
            .running
            .is_some_and(|running| running.same_configuration(&candidate));
    let kept = || {
        Outcome::new(Status::Noop)
            .with("saved", true)
            .with("runtime_converged", true)
    };
    if converged && candidate == *held.settings {
        return Edited::Answer(told(kept(), true));
    }
    Edited::shaped(candidate, move |answer| {
        let status = answer.outcome.status;
        if converged && status == Status::Applied {
            return told(kept(), true);
        }
        let saved = answer.saved();
        let outcome = answer
            .outcome
            .with("saved", saved)
            .with("runtime_converged", status == Status::Applied);
        told(outcome, saved)
    })
}

pub(crate) fn apply_spoken(held: &Held<'_>, candidate: Settings, slot: Option<u8>) -> Edited {
    let preset = slot.and_then(|slot| held.settings.intent.presets.slot(slot));
    let reasons = candidate_problems(held.settings, preset, &candidate, held.evidence);
    match Denied::unless_ready(reasons) {
        Ok(()) => adopt(held, candidate, slot, Answer::from),
        Err(denied) => Edited::Answer(denied.into()),
    }
}

pub(crate) fn place(settings: &mut Settings, draft: &Calibration) {
    let saved = &mut settings.intent.overlay.calibration;
    if let Some(anchor) = OverlayAnchor::parse(&draft.anchor) {
        saved.anchor = anchor;
    }
    saved.offset_x = draft.offset_x;
    saved.offset_y = draft.offset_y;
    saved.distance = draft.distance;
    saved.text_scale = draft.text_scale;
    saved.background_alpha = draft.background_alpha;
}

pub(crate) fn placement_details(draft: &Calibration) -> Map<String, Value> {
    match json!(draft) {
        Value::Object(details) => details,
        _ => unreachable!("a placement is an object"),
    }
}

pub(crate) fn apply_placement(held: &Held<'_>) -> Edited {
    let Some(draft) = held.placement.clone() else {
        return Edited::Answer(Answer::applied());
    };
    let mut settings = held.settings.clone();
    place(&mut settings, &draft);
    let details = Value::Object(placement_details(&draft));
    Edited::shaped(settings, move |answer| answer.with("calibration", details))
}

pub(crate) fn move_window(settings: &mut Settings, position: Option<captions::Position>) {
    let saved = &mut settings.intent.overlay.desktop_flet.position;
    saved.x = position.and_then(|position| Number::from_f64(position.x));
    saved.y = position.and_then(|position| Number::from_f64(position.y));
}

pub(crate) fn seeded(settings: &Settings, evidence: &puripuly_view::Evidence) -> Option<Settings> {
    let id = settings.intent.translation.http_extension_id.as_ref();
    let used = settings.intent.translation.model == TranslationModel::CustomHttp;
    let fingerprint = evidence
        .extensions
        .iter()
        .flatten()
        .find(|extension| used && Some(&extension.id) == id)
        .map(|extension| extension.fingerprint.clone());
    settings.seeded(fingerprint)
}

pub(crate) fn extensions(
    loaded: &[Arc<puripuly_translation::extension::Extension>],
) -> Vec<puripuly_view::Extension> {
    loaded
        .iter()
        .map(|extension| puripuly_view::Extension {
            id: extension.id.clone(),
            name: extension.name.clone(),
            description: extension.description.clone(),
            fingerprint: extension.fingerprint(),
            secrets: extension
                .secret_keys()
                .map(|(secret, key)| puripuly_view::ExtensionSecret {
                    key,
                    label: secret.label.clone(),
                })
                .collect(),
        })
        .collect()
}
