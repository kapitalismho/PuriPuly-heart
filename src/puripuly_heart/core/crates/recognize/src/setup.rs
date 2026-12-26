use std::path::Path;
use std::sync::Arc;

use puripuly_base::Failure;
use puripuly_conversation::{self as conversation, Conversation, Languages, Limits};
use puripuly_listening::{Hearer, Keys};
use puripuly_secrets::{Secret, names};
use puripuly_settings::{PeerSourceMode, Settings, SttProvider, VoiceRoute};

use crate::arguments::Arguments;
use crate::defect;

pub fn settings(arguments: &Arguments) -> Result<Settings, Failure> {
    let mut settings = match &arguments.settings {
        Some(path) => read(path)?,
        None => Settings::default(),
    };
    let intent = &mut settings.intent;
    intent.translation.self_voice_route = VoiceRoute::AsrLlm;
    intent.translation.peer_voice_route = VoiceRoute::AsrLlm;
    if let Some(provider) = &arguments.provider {
        intent.stt.provider = SttProvider::from(provider.as_str());
        intent.peer_stt.provider = intent.stt.provider.clone();
    }
    if let Some(language) = &arguments.language {
        intent.languages.source_language.clone_from(language);
        intent.languages.secondary_source_language.clear();
        intent.languages.peer_source_language.clone_from(language);
        intent.languages.peer_source_mode = PeerSourceMode::Manual;
    }
    if let Some(device) = &arguments.device {
        intent.stt.gpu_device_id.clone_from(device);
    }
    if !arguments.words.is_empty() {
        let language = intent.languages.source_language.clone();
        intent.stt.custom_vocabulary_enabled = true;
        intent
            .stt
            .custom_terms
            .insert(language, arguments.words.clone());
    }
    Ok(settings)
}

fn read(path: &Path) -> Result<Settings, Failure> {
    let unreadable = |error: &dyn std::fmt::Display| defect("recognize.settings_unreadable", error);
    let text = std::fs::read(path).map_err(|error| unreadable(&error))?;
    let raw = serde_json::from_slice(&text).map_err(|error| unreadable(&error))?;
    Settings::from_json(&raw).map_err(|error| unreadable(&error))
}

pub fn conversation(settings: &Settings) -> Conversation {
    let languages = &settings.intent.languages;
    Conversation::new(
        Arc::new(conversation::Settings {
            own: Languages {
                source: languages.source_language.as_str().into(),
                detected: !settings.effective_secondary_source_language().is_empty(),
                targets: vec![languages.target_language.as_str().into()],
            },
            peer: Languages {
                source: languages.effective_peer_source().into(),
                detected: languages.peer_source_mode == PeerSourceMode::Auto,
                targets: vec![languages.effective_peer_target().into()],
            },
            peer_speakers: false,
            translating: false,
            concurrency: 1,
            prompt: None,
            captions: false,
            caption_scale_percent: 100,
        }),
        Limits::default(),
    )
}

pub fn keys(hearer: &Hearer) -> Result<Keys, Failure> {
    hearer
        .keys()
        .into_iter()
        .map(|key| {
            let found = from_environment(key.name);
            if found.is_none() && key.needed {
                return Err(hearer.unusable("credential_missing"));
            }
            Ok((key.name, found))
        })
        .collect()
}

fn from_environment(name: &str) -> Option<Secret> {
    let own = name.to_uppercase();
    let known = names::environment(name).iter().copied();
    known
        .chain([own.as_str()])
        .filter_map(|variable| std::env::var(variable).ok())
        .find(|value| !value.trim().is_empty())
        .map(Secret::from)
}
