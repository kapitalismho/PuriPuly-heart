use puripuly_messages::{
    AccountsState, ChatDictation, ChatState, ConsentState, Credential, CredentialLink,
    CredentialsState, ExtensionsState, ManagedAccount, ManagedSignIn, Message, ModelEntry,
    ModelsState, OpenRouterAccount, OscState, PhotoState, SettingsState, Verification,
    VoiceControlState, VoiceOutcome,
};
use puripuly_settings::{Connection, Photo, PhotoCoordinates, PhotoFallback, PhotoRoute, Settings};

use crate::availability::verified;
use crate::evidence::{Evidence, Extension, KeyCheck, Keys, ModelState, ModelStatus};
use crate::keys::CREDENTIALS;
use crate::project::Projection;
use crate::status::{AccountsStatus, ExtensionsStatus, OscStatus, PhotoStatus, VoiceStatus};
use crate::text::known;

pub fn settings_section(projection: Projection, revision: i64) -> SettingsState {
    SettingsState {
        revision,
        values: projection.values,
        withheld: projection.withheld.into_iter().map(str::to_owned).collect(),
    }
}

pub fn models_section(models: &[ModelState]) -> ModelsState {
    let busy = models.iter().any(|model| model.status.busy());
    let entries = models
        .iter()
        .map(|model| {
            let (asset, status) = (&model.asset, model.status);
            let description = format!("model_assets.description.{}", asset.description);
            ModelEntry {
                id: asset.id.to_owned(),
                name: asset.name.to_owned(),
                description: known(&description).then(|| Message::new(description)),
                purpose: asset.purpose.as_str().to_owned(),
                size_bytes: asset.size_bytes,
                status: status.as_str().to_owned(),
                progress_percent: model.progress_percent,
                failure: model.failure.as_deref().map(model_failure),
                required_files: asset
                    .required_files
                    .iter()
                    .map(|&name| name.to_owned())
                    .collect(),
                can_download: !busy,
                can_import: !busy && asset.importable,
                can_delete: !busy
                    && matches!(status, ModelStatus::Installed | ModelStatus::Invalid),
                can_cancel: matches!(status, ModelStatus::Downloading | ModelStatus::Importing),
            }
        })
        .collect();
    ModelsState {
        busy,
        blocked: busy.then(|| Message::new("model_assets.error.task_busy")),
        entries,
    }
}

pub fn model_failure(code: &str) -> Message {
    let id = format!("model_assets.error.{code}");
    Message::new(if known(&id) {
        id
    } else {
        "model_assets.error.download_failed".to_owned()
    })
}

pub fn extensions_section(status: &ExtensionsStatus) -> ExtensionsState {
    let count = status.problems.len();
    ExtensionsState {
        directory: status.directory.clone(),
        message: (count > 0).then(|| {
            Message::new("settings.http_extension.reload_errors").with("count", count as i64)
        }),
        problems: status.problems.clone(),
    }
}

pub fn credentials_section(settings: &Settings, evidence: &Evidence) -> CredentialsState {
    let keys = &evidence.keys;
    let entries = CREDENTIALS
        .iter()
        .map(|found| {
            let works = found
                .provider
                .is_some_and(|provider| verified(settings, provider));
            let present = keys.present(found.id);
            Credential {
                provider: found.provider.map(str::to_owned),
                label: Some(Message::new(found.label)),
                verifiable: found.provider.is_some() && (!present || keys.stored(found.id)),
                links: found
                    .links
                    .iter()
                    .map(|(kind, url)| CredentialLink {
                        kind: (*kind).to_owned(),
                        url: (*url).to_owned(),
                    })
                    .collect(),
                ..stored_credential(found.id, keys, works)
            }
        })
        .chain(
            evidence
                .extensions
                .iter()
                .flatten()
                .flat_map(|extension: &Extension| {
                    extension.secrets.iter().map(|secret| Credential {
                        name: Some(format!("{}: {}", extension.name, secret.label)),
                        ..stored_credential(&secret.key, keys, false)
                    })
                }),
        )
        .collect();
    CredentialsState {
        readable: keys.readable(),
        entries,
    }
}

fn stored_credential(id: &str, keys: &Keys, works: bool) -> Credential {
    let present = keys.present(id);
    let check = keys.checks.get(id).filter(|_| present);
    let settled = if present && works {
        Verification::Verified
    } else {
        Verification::Unverified
    };
    Credential {
        id: id.to_owned(),
        provider: None,
        label: None,
        name: None,
        present,
        verifiable: false,
        verification: check.map_or(settled, |check: &KeyCheck| check.state),
        message: check.and_then(|check| check.message.clone()),
        links: Vec::new(),
    }
}

pub fn accounts_section(settings: &Settings, status: &AccountsStatus) -> AccountsState {
    let managed = &status.managed;
    let china = settings.intent.translation.connection == Connection::ManagedChina;
    AccountsState {
        chatgpt: status.chatgpt.clone(),
        managed: ManagedAccount {
            provider: managed.provider.clone(),
            available: managed.available,
            selected: managed.selected,
            credential_present: managed.key_present,
            in_progress: managed.in_progress,
            trial: managed.trial.clone(),
            remaining_visible: managed.remaining_visible,
            remaining_percent: managed.remaining_percent,
            sign_in_with: Some(if china {
                ManagedSignIn::Qq
            } else {
                ManagedSignIn::Discord
            }),
        },
        openrouter: OpenRouterAccount {
            in_progress: status
                .sign_in
                .as_ref()
                .is_some_and(|found| found.provider == "openrouter"),
        },
        sign_in: status.sign_in.clone(),
    }
}

pub fn photo_section(settings: &Settings, status: &PhotoStatus) -> PhotoState {
    let photo = &settings.intent.photo;
    PhotoState {
        route: photo.route.as_str().to_owned(),
        available: photo_availability(photo, status).to_owned(),
        remaining: status.remaining,
        allowance: status.allowance,
        helium_remaining: status.helium_remaining,
        coordinates: status.coordinates.clone(),
        can_test_coordinates: photo.route == PhotoRoute::Custom
            && photo.coordinates == PhotoCoordinates::Auto
            && inferred_coordinates(&photo.model).is_none()
            && !status.testing,
        testing: status.testing,
    }
}

pub fn photo_availability(photo: &Photo, status: &PhotoStatus) -> &'static str {
    if !photo.enabled {
        return "off";
    }
    let Some(route) = status.route.as_deref() else {
        return "not_connected";
    };
    let falls_back = route == "gemini"
        && status.helium_remaining == Some(0)
        && photo.gemini_fallback == PhotoFallback::Managed;
    if route != "managed" && !falls_back {
        return "ready";
    }
    match status.remaining {
        None => "allowance_unknown",
        Some(0) => "allowance_exhausted",
        Some(_) => "ready",
    }
}

enum Part {
    Text(&'static str),
    Gap,
    One(&'static str),
}

pub fn inferred_coordinates(model: &str) -> Option<PhotoCoordinates> {
    use Part::{Gap, One, Text};
    const GEMMA: &[&[Part]] = &[&[Text("gemma"), Gap, Text("4")]];
    const QWEN: &[&[Part]] = &[&[
        Text("qwen"),
        Gap,
        Text("2"),
        One("._-"),
        Text("5"),
        Gap,
        Text("vl"),
    ]];
    const NORMALIZED: &[&[Part]] = &[
        &[Text("qwen"), Gap, One("23"), Gap, Text("vl")],
        &[Text("qwen"), Gap, Text("3"), One("._"), Text("5")],
        &[Text("qwen"), Gap, Text("4")],
        &[Text("glm"), Gap, Text("4.6v")],
        &[
            Text("minicpm"),
            Gap,
            Text("v"),
            Gap,
            Text("4"),
            One("._"),
            One("57"),
        ],
    ];
    let name = model.to_lowercase();
    let name = name.rsplit('/').next().unwrap_or_default();
    let versioned = |next: char| next.is_ascii_lowercase() || next.is_ascii_digit() || next == '.';
    if mentions(name, GEMMA, versioned) {
        Some(PhotoCoordinates::NormalizedYxyx)
    } else if mentions(name, QWEN, |next| next.is_ascii_lowercase()) {
        Some(PhotoCoordinates::PixelXyxy)
    } else if mentions(name, NORMALIZED, versioned) {
        Some(PhotoCoordinates::NormalizedXyxy)
    } else {
        None
    }
}

fn mentions(name: &str, patterns: &[&[Part]], continues: impl Fn(char) -> bool) -> bool {
    let mut previous = None;
    name.char_indices().any(|(at, character)| {
        let inside = previous
            .replace(character)
            .is_some_and(|before: char| before.is_ascii_lowercase() || before.is_ascii_digit());
        !inside
            && patterns.iter().any(|pattern| {
                after(&name[at..], pattern).is_some_and(|rest| !rest.starts_with(&continues))
            })
    })
}

fn after<'a>(text: &'a str, pattern: &[Part]) -> Option<&'a str> {
    pattern.iter().try_fold(text, |rest, part| match part {
        Part::Text(expected) => rest.strip_prefix(expected),
        Part::Gap => Some(rest.strip_prefix(['-', '_', ' ']).unwrap_or(rest)),
        Part::One(allowed) => rest.strip_prefix(|next| allowed.contains(next)),
    })
}

pub fn voice_control_section(
    settings: &Settings,
    status: &VoiceStatus,
    result: Option<VoiceOutcome>,
) -> VoiceControlState {
    let enabled = settings.intent.voice_input.enabled;
    VoiceControlState {
        enabled,
        available: status.available,
        ready: status.ready,
        problem: (enabled && status.available && !status.capture_available)
            .then(|| Message::new("settings.voice.availability.microphone")),
        phase: status.phase,
        result: result.filter(|_| enabled),
    }
}

pub fn osc_section(settings: &Settings, status: &OscStatus) -> OscState {
    OscState {
        mode: Some(settings.intent.osc.connection_mode.as_str().to_owned()),
        availability: status.availability.as_str().to_owned(),
        effective_mode: status.effective_mode.as_str().to_owned(),
        send_port: status.send_port,
        receive_port: status.receive_port,
        discovered: status.discovered,
    }
}

pub fn consent_section(settings: &Settings, direct_link: bool) -> ConsentState {
    ConsentState {
        peer_translation: Some(settings.state.peer_translation.eula_accepted),
        direct_link,
        voice_guide_seen: settings.intent.voice_input.guide_seen,
        telemetry: settings.intent.telemetry.enabled,
    }
}

pub fn chat_section() -> ChatState {
    ChatState {
        enabled: false,
        unavailable: Some(Message::new("agent_chat.unavailable")),
        busy: false,
        status: None,
        reply: None,
        cards: Vec::new(),
        dictation: ChatDictation {
            active: false,
            text: String::new(),
        },
    }
}
