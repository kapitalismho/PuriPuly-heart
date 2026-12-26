use std::sync::Arc;

use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_listening::{Hearer, Plan, Source, ear};
use puripuly_settings::{CaptureTarget, Settings, SttProvider, VoiceRoute};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Hears {
    Cloud,
    Local,
    Voice,
    Keyless,
}

pub fn plan(channel: Channel, hears: Hears, onset: f64, place: &str) -> Arc<Plan> {
    let mut settings = Settings::default();
    let intent = &mut settings.intent;
    let provider = match hears {
        Hears::Cloud => SttProvider::Soniox,
        Hears::Keyless => SttProvider::Deepgram,
        Hears::Local | Hears::Voice => SttProvider::LocalCohereNano,
    };
    let route = if hears == Hears::Voice {
        VoiceRoute::GeminiLiveTranslate
    } else {
        VoiceRoute::AsrLlm
    };
    match channel {
        Channel::Own => {
            intent.stt.provider = provider;
            intent.stt.vad_speech_threshold = onset;
            intent.translation.self_voice_route = route;
        }
        Channel::Peer => {
            intent.peer_stt.provider = provider;
            intent.desktop_audio.vad_speech_threshold = onset;
            intent.desktop_audio.capture_target = CaptureTarget::NamedOutput(place.to_owned());
            intent.translation.peer_voice_route = route;
        }
    }
    let hearer = Hearer::new(&settings, channel);
    Arc::new(Plan {
        keys: if hears == Hears::Keyless {
            Err(failure("credential_missing"))
        } else {
            Ok(Vec::new())
        },
        ear: ear(&settings, channel, &hearer),
        source: Source::new(&settings, channel),
        hearer,
    })
}

pub fn failure(code: &str) -> Arc<Failure> {
    let mut failure = Failure::new("trial", "listen", code, FailureCategory::Unavailable);
    failure.id = String::new();
    Arc::new(failure)
}
