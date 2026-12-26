use std::num::NonZeroUsize;
use std::sync::Arc;

use puripuly_audio::microphone::Choice;
use puripuly_base::{Channel, Text};
use puripuly_captions as captions;
use puripuly_conversation as conversation;
use puripuly_readings as readings;
use puripuly_settings::{
    OscMode, OverlayTarget, PeerSourceMode, Settings, SttProvider, normalize_prompt_override,
};
use puripuly_translation as translation;
use puripuly_vrchat as vrchat;
use tokio::sync::Semaphore;

pub fn captions(settings: &Settings, translating: bool) -> captions::Settings {
    let overlay = &settings.intent.overlay;
    let window = &overlay.desktop_flet;
    let position = window.position.x.as_ref().zip(window.position.y.as_ref());
    captions::Settings {
        target: match overlay.target {
            OverlayTarget::Desktop => captions::Target::Desktop,
            OverlayTarget::SteamVr | OverlayTarget::Other(_) => captions::Target::SteamVr,
        },
        compatibility: overlay.vr_compatibility_mode,
        calibration: captions::Calibration {
            anchor: overlay.calibration.anchor.as_str().into(),
            offset_x: overlay.calibration.offset_x,
            offset_y: overlay.calibration.offset_y,
            distance: overlay.calibration.distance,
            text_scale: overlay.calibration.text_scale,
            background_alpha: overlay.calibration.background_alpha,
        },
        content: captions::Content {
            show_translation: overlay.show_translation,
            show_peer_original: overlay.show_peer_original,
            translating,
        },
        window: captions::Window {
            position: position.and_then(|(x, y)| {
                Some(captions::Position {
                    x: x.as_f64()?,
                    y: y.as_f64()?,
                })
            }),
            size: captions::WindowSize::parse(window.size_preset.as_str()).unwrap_or_default(),
            background_alpha: window.visual.background_alpha,
            swap_languages: window.swap_caption_languages,
        },
        locale: settings.intent.ui.locale.as_str().into(),
    }
}

pub fn chatbox(settings: &Settings) -> vrchat::ChatboxSettings {
    let osc = &settings.intent.osc;
    let defaults = vrchat::ChatboxSettings::default();
    vrchat::ChatboxSettings {
        address: osc.chatbox_address.clone(),
        send: osc.chatbox_send,
        clear: osc.chatbox_clear,
        max_chars: usize::try_from(osc.chatbox_max_chars)
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or(defaults.max_chars),
        include_source: osc.chatbox_include_source,
        source_format: osc.chatbox_source_format.clone(),
        notices: osc.activation_notice_enabled,
    }
}

pub fn connection(settings: &Settings) -> vrchat::ConnectionSettings {
    let osc = &settings.intent.osc;
    vrchat::ConnectionSettings {
        mode: match osc.connection_mode {
            OscMode::Automatic => vrchat::ConnectionMode::Automatic,
            OscMode::Manual => vrchat::ConnectionMode::Manual,
            OscMode::Off => vrchat::ConnectionMode::Off,
        },
        host: osc.host.clone(),
        send_port: osc.send_port,
        receive_port: osc.receive_port,
        mute_sync: osc.vrc_mic_intercept,
    }
}

pub fn microphone(settings: &Settings) -> Choice {
    let audio = &settings.intent.audio;
    Choice::saved(&audio.input_host_api, &audio.input_device)
}

pub fn gemma_request(settings: &Settings, channel: Channel) -> translation::Request {
    let languages = &settings.intent.languages;
    let (source, target) = match channel {
        Channel::Own => (
            languages.source_language.as_str(),
            languages.target_language.as_str(),
        ),
        Channel::Peer => (
            languages.effective_peer_source(),
            languages.effective_peer_target(),
        ),
    };
    translation::Request {
        channel,
        kind: translation::Kind::Final,
        neighbours: translation::Neighbours::default(),
        source: Text {
            text: "".into(),
            language: source.into(),
        },
        target_language: target.into(),
        context: Vec::new(),
        speaker: None,
        prompt: prompt(settings),
        participants: None,
    }
}

fn prompt(settings: &Settings) -> Option<Arc<str>> {
    let prompts = &settings.intent.prompts;
    prompts
        .system_prompt_override
        .as_deref()
        .and_then(normalize_prompt_override)
        .map(Arc::from)
}

pub fn readings(settings: &Settings) -> readings::Languages {
    let wanted = &settings.intent.readings;
    readings::Languages {
        japanese: wanted.japanese_furigana,
        korean: wanted.korean_romanization,
        chinese: wanted.mandarin_pinyin,
    }
}

pub fn readiness(settings: &Settings, translating: bool) -> translation::Readiness {
    if translating {
        translation::Readiness::Active
    } else if settings.uses_direct_voice(Channel::Own) {
        translation::Readiness::Resting
    } else {
        translation::Readiness::Standby
    }
}

pub fn speaking(settings: &Settings, translating: bool) -> conversation::Settings {
    let intent = &settings.intent;
    let languages = &intent.languages;
    let second = Some(&languages.secondary_target_language)
        .filter(|language| !language.is_empty() && **language != languages.target_language);
    let stt = &intent.stt;
    let concurrency = intent.translation.concurrency_limit.max(1);
    conversation::Settings {
        own: conversation::Languages {
            source: languages.source_language.as_str().into(),
            detected: !settings.effective_secondary_source_language().is_empty(),
            targets: std::iter::once(&languages.target_language)
                .chain(second)
                .map(|language| Arc::from(language.as_str()))
                .collect(),
        },
        peer: conversation::Languages {
            source: languages.effective_peer_source().into(),
            detected: languages.peer_source_mode == PeerSourceMode::Auto,
            targets: vec![languages.effective_peer_target().into()],
        },
        peer_speakers: match intent.peer_stt.provider {
            SttProvider::Soniox => stt.soniox.enable_speaker_diarization,
            SttProvider::ElevenlabsScribe => stt.elevenlabs_scribe.enable_speaker_diarization,
            _ => false,
        },
        translating,
        concurrency: usize::try_from(concurrency).map_or(Semaphore::MAX_PERMITS, |limit| {
            limit.min(Semaphore::MAX_PERMITS)
        }),
        prompt: prompt(settings),
        captions: false,
        caption_scale_percent: (intent.overlay.calibration.text_scale * 100.0).round() as u16,
    }
}
