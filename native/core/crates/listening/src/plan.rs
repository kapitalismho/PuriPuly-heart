use std::sync::Arc;

use puripuly_base::speech::SourceLanguage;
use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_direct::Languages;
use puripuly_local::{Model, Place};
use puripuly_models::{CPU_AUTO, Package};
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_services::vocabulary;
use puripuly_settings::{
    CaptureTarget, CustomStt, CustomSttMode, DeepgramStt, PeerSourceMode, QwenRegion, Settings,
    SonioxStt, SttProvider,
};
use puripuly_speech::{self as speech, Cutting, judges_language};

const CUSTOM_KEY: &str = "custom_stt_api_key";
pub const DIRECT: &str = "gemini-4-live-translate";

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub hearer: Hearer,
    pub keys: Result<Keys, Arc<Failure>>,
    pub ear: speech::Settings,
    pub source: Source,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Microphone,
    PcSound {
        target: CaptureTarget,
        output_device: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Hearer {
    Voice(Languages),
    Recognizer(Box<Description>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Description {
    pub provider: SttProvider,
    pub source: SourceLanguage,
    pub service: Service,
    pub vocabulary: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Service {
    Local {
        model: Option<Model>,
        device: String,
    },
    Soniox(SonioxStt),
    Deepgram(DeepgramStt),
    Gemini {
        model: String,
    },
    Scribe {
        tells_speakers: bool,
    },
    Qwen {
        region: QwenRegion,
        host: Option<String>,
    },
    FreeTier {
        members: Vec<SttProvider>,
        gemini_model: String,
        deepgram: DeepgramStt,
    },
    Custom(CustomStt),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub name: &'static str,
    pub needed: bool,
}

pub type Keys = Vec<(&'static str, Option<Secret>)>;

impl Plan {
    pub async fn new(settings: &Settings, channel: Channel, secrets: &SecretStore) -> Self {
        Self::hearing_with(Hearer::new(settings, channel), settings, channel, secrets).await
    }

    pub async fn recognizing(settings: &Settings, channel: Channel, secrets: &SecretStore) -> Self {
        let hearer = Hearer::Recognizer(Box::new(Description::new(settings, channel)));
        Self::hearing_with(hearer, settings, channel, secrets).await
    }

    async fn hearing_with(
        hearer: Hearer,
        settings: &Settings,
        channel: Channel,
        secrets: &SecretStore,
    ) -> Self {
        Self {
            keys: hearer.read_keys(channel, secrets).await.map_err(Arc::new),
            ear: ear(settings, channel, &hearer),
            source: Source::new(settings, channel),
            hearer,
        }
    }
}

impl Plan {
    pub fn heard_alike(&self, other: &Self) -> bool {
        let keys = match (&self.keys, &other.keys) {
            (Err(known), Err(failure)) => same_cause(known, failure),
            (keys, others) => keys == others,
        };
        keys && self.hearer == other.hearer
    }

    pub fn same_as(&self, other: &Self) -> bool {
        self.heard_alike(other) && self.source == other.source && self.ear == other.ear
    }
}

fn same_cause(failure: &Failure, other: &Failure) -> bool {
    failure.code == other.code
        && failure.fields == other.fields
        && failure.causes.len() == other.causes.len()
        && failure
            .causes
            .iter()
            .zip(&other.causes)
            .all(|(cause, other)| same_cause(cause, other))
}

impl Source {
    pub fn new(settings: &Settings, channel: Channel) -> Self {
        let audio = &settings.intent.desktop_audio;
        match channel {
            Channel::Own => Self::Microphone,
            Channel::Peer => Self::PcSound {
                target: audio.capture_target.clone(),
                output_device: audio.output_device.clone(),
            },
        }
    }
}

pub fn ear(settings: &Settings, channel: Channel, hearer: &Hearer) -> speech::Settings {
    let intent = &settings.intent;
    let milliseconds = |value: i64| u64::try_from(value).unwrap_or(0);
    let cutting = |usual: Cutting| match hearer {
        Hearer::Voice(_) => Cutting::Never,
        Hearer::Recognizer(_) => usual,
    };
    match channel {
        Channel::Own => speech::Settings {
            onset: intent.stt.vad_speech_threshold,
            hangover_ms: milliseconds(intent.stt.low_latency_vad_hangover_ms),
            pre_roll_ms: milliseconds(intent.audio.ring_buffer_ms),
            cutting: cutting(Cutting::AtSilence),
        },
        Channel::Peer => {
            let audio = &intent.desktop_audio;
            let languages = &intent.languages;
            speech::Settings {
                onset: audio.vad_speech_threshold,
                hangover_ms: milliseconds(audio.vad_hangover_ms),
                pre_roll_ms: milliseconds(audio.vad_pre_roll_ms),
                cutting: cutting(Cutting::ForDelivery {
                    cloud: matches!(
                        intent.peer_stt.provider,
                        SttProvider::Soniox
                            | SttProvider::Deepgram
                            | SttProvider::GeminiTranscribe
                            | SttProvider::QwenAudio
                            | SttProvider::ElevenlabsScribe
                            | SttProvider::RollingFree
                    ),
                    smart_turn: languages.peer_source_mode == PeerSourceMode::Auto
                        || judges_language(languages.effective_peer_source()),
                }),
            }
        }
    }
}

impl Hearer {
    pub fn new(settings: &Settings, channel: Channel) -> Self {
        if settings.uses_direct_voice(channel) {
            Self::Voice(voice_languages(settings, channel))
        } else {
            Self::Recognizer(Box::new(Description::new(settings, channel)))
        }
    }

    pub fn recognizes(&self) -> bool {
        matches!(self, Self::Recognizer(_))
    }

    fn is_free_tier(&self) -> bool {
        matches!(self, Self::Recognizer(description) if matches!(description.service, Service::FreeTier { .. }))
    }

    pub fn loads(&self) -> bool {
        matches!(self, Self::Recognizer(description) if matches!(description.service, Service::Local { .. }))
    }

    pub fn provider(&self) -> &str {
        match self {
            Self::Voice(_) => DIRECT,
            Self::Recognizer(description) => description.provider.as_str(),
        }
    }

    pub fn packages(&self) -> Vec<Package> {
        let Self::Recognizer(description) = self else {
            return Vec::new();
        };
        match (&description.provider, &description.service) {
            (SttProvider::LocalCpuAuto, _) => CPU_AUTO.to_vec(),
            (
                _,
                Service::Local {
                    model: Some(model), ..
                },
            ) => Package::from_id(model.id()).into_iter().collect(),
            _ => Vec::new(),
        }
    }

    pub fn keys(&self) -> Vec<Key> {
        let needed = |name| vec![Key { name, needed: true }];
        let Self::Recognizer(description) = self else {
            return needed(names::GEMINI);
        };
        match &description.service {
            Service::Local { .. } | Service::Unknown => Vec::new(),
            Service::Soniox(_) => needed(names::SONIOX),
            Service::Deepgram(_) => needed(names::DEEPGRAM),
            Service::Gemini { .. } => needed(names::GEMINI),
            Service::Scribe { .. } => needed(names::ELEVENLABS),
            Service::Qwen { region, .. } => needed(match region {
                QwenRegion::Beijing => names::ALIBABA_BEIJING,
                QwenRegion::Singapore => names::ALIBABA_SINGAPORE,
            }),
            Service::FreeTier { members, .. } => members
                .iter()
                .filter_map(member_key)
                .map(|name| Key {
                    name,
                    needed: false,
                })
                .collect(),
            Service::Custom(_) => vec![Key {
                name: CUSTOM_KEY,
                needed: false,
            }],
        }
    }

    async fn read_keys(&self, channel: Channel, secrets: &SecretStore) -> Result<Keys, Failure> {
        let mut keys = Keys::new();
        for Key { name, needed } in self.keys() {
            let read = secrets
                .usable(name)
                .await
                .map(|key| key.filter(|key| !key.is_blank()));
            match read {
                Ok(None) if needed => return Err(self.without_key(channel, None)),
                Ok(key) => keys.push((name, key)),
                Err(failure) => return Err(self.without_key(channel, Some(failure))),
            }
        }
        if channel == Channel::Own
            && self.is_free_tier()
            && keys.iter().all(|(_, key)| key.is_none())
        {
            return Err(self.without_key(channel, None));
        }
        Ok(keys)
    }

    fn without_key(&self, channel: Channel, unreadable: Option<Failure>) -> Failure {
        match (self, unreadable) {
            (Self::Voice(languages), unreadable) => {
                let target = &languages.targets[0];
                match unreadable {
                    None => puripuly_direct::Trouble::key_missing(channel, target).failure,
                    Some(cause) => puripuly_direct::Trouble::key_unreadable(channel, target)
                        .failure
                        .because(cause),
                }
            }
            (Self::Recognizer(_), None) => self.unusable("credential_missing"),
            (Self::Recognizer(_), Some(cause)) => {
                self.unusable("credential_read_failed").because(cause)
            }
        }
    }

    pub fn unusable(&self, cause: &str) -> Failure {
        let category = match cause {
            "credential_missing" => FailureCategory::Authentication,
            "credential_read_failed" => FailureCategory::Unavailable,
            _ => FailureCategory::Configuration,
        };
        Failure::new(
            "provider.stt",
            "readiness",
            &format!("stt.{cause}"),
            category,
        )
        .with("provider", self.provider())
        .with("recognition_cause", cause)
    }

    pub fn defect(&self, channel: Channel) -> Option<Failure> {
        let Self::Recognizer(description) = self else {
            return None;
        };
        let cause = match &description.service {
            Service::Local { model: None, .. } => "language_unsupported",
            Service::Qwen { host: None, .. } | Service::Unknown => "provider_not_ready",
            Service::Custom(custom)
                if channel == Channel::Peer
                    && live(&description.provider, custom)
                    && cuts_by_itself(custom) =>
            {
                "provider_not_ready"
            }
            _ => return None,
        };
        Some(self.unusable(cause))
    }
}

pub fn member_key(provider: &SttProvider) -> Option<&'static str> {
    match provider {
        SttProvider::ElevenlabsScribe => Some(names::ELEVENLABS),
        SttProvider::GeminiTranscribe => Some(names::GEMINI),
        SttProvider::Deepgram => Some(names::DEEPGRAM),
        _ => None,
    }
}

fn live(provider: &SttProvider, custom: &CustomStt) -> bool {
    match provider {
        SttProvider::CustomRealtime => true,
        SttProvider::CustomOffline => false,
        _ => custom.mode == CustomSttMode::Realtime,
    }
}

fn cuts_by_itself(custom: &CustomStt) -> bool {
    custom
        .extra
        .iter()
        .any(|(name, value)| name.trim().to_lowercase() == "turn_detection" && !value.is_null())
}

fn voice_languages(settings: &Settings, channel: Channel) -> Languages {
    let languages = &settings.intent.languages;
    match channel {
        Channel::Own => {
            let second = &languages.secondary_target_language;
            let second = Some(second)
                .filter(|second| !second.is_empty() && **second != languages.target_language);
            Languages {
                source: languages.source_language.as_str().into(),
                targets: std::iter::once(&languages.target_language)
                    .chain(second)
                    .map(|language| Arc::from(language.as_str()))
                    .collect(),
            }
        }
        Channel::Peer => Languages {
            source: languages.effective_peer_source().into(),
            targets: [languages.effective_peer_target().into()].into(),
        },
    }
}

fn detects(settings: &Settings, provider: &SttProvider) -> bool {
    match provider {
        SttProvider::LocalQwenGpu
        | SttProvider::Soniox
        | SttProvider::GeminiTranscribe
        | SttProvider::ElevenlabsScribe
        | SttProvider::QwenAudio => true,
        SttProvider::RollingFree => {
            let chosen = &settings.intent.stt.cloud_free_tier_providers;
            chosen.iter().any(|member| *member != SttProvider::Deepgram)
        }
        _ => false,
    }
}

fn source_language(
    settings: &Settings,
    channel: Channel,
    provider: &SttProvider,
) -> SourceLanguage {
    let languages = &settings.intent.languages;
    match channel {
        Channel::Own => match settings.effective_secondary_source_language() {
            "" => SourceLanguage::Fixed(languages.source_language.as_str().into()),
            second => SourceLanguage::Detected {
                expected: [languages.source_language.as_str().into(), second.into()].into(),
            },
        },
        Channel::Peer
            if languages.peer_source_mode == PeerSourceMode::Auto
                && detects(settings, provider) =>
        {
            SourceLanguage::Detected {
                expected: if *provider == SttProvider::LocalQwenGpu {
                    [languages.effective_peer_source().into()].into()
                } else {
                    let expected = languages.peer_expected_languages.iter();
                    expected
                        .map(|language| Arc::from(language.as_str()))
                        .collect()
                },
            }
        }
        Channel::Peer => SourceLanguage::Fixed(languages.effective_peer_source().into()),
    }
}

impl Description {
    pub fn new(settings: &Settings, channel: Channel) -> Self {
        let intent = &settings.intent;
        let stt = &intent.stt;
        let provider = match channel {
            Channel::Own => stt.provider.clone(),
            Channel::Peer => intent.peer_stt.provider.clone(),
        };
        let local = provider.as_str().starts_with("local_");
        let source = source_language(settings, channel, &provider);
        let language = match channel {
            Channel::Own => &intent.languages.source_language,
            Channel::Peer => intent.languages.effective_peer_source(),
        };
        let service = match &provider {
            SttProvider::Soniox => Service::Soniox(stt.soniox.clone()),
            SttProvider::Deepgram => Service::Deepgram(stt.deepgram.clone()),
            SttProvider::GeminiTranscribe => Service::Gemini {
                model: stt.gemini_transcribe.model.clone(),
            },
            SttProvider::ElevenlabsScribe => Service::Scribe {
                tells_speakers: channel == Channel::Peer
                    && stt.elevenlabs_scribe.enable_speaker_diarization,
            },
            SttProvider::QwenAudio => {
                let region = intent.translation.qwen.region;
                let endpoint = intent.translation.qwen.endpoint(region);
                Service::Qwen {
                    region,
                    host: endpoint.host(region).map(str::to_owned),
                }
            }
            SttProvider::RollingFree => Service::FreeTier {
                members: members(&stt.cloud_free_tier_providers, &source),
                gemini_model: stt.gemini_transcribe.model.clone(),
                deepgram: stt.deepgram.clone(),
            },
            SttProvider::Custom | SttProvider::CustomOffline | SttProvider::CustomRealtime => {
                Service::Custom(stt.custom.clone())
            }
            _ if local => {
                let model = Model::chosen(provider.as_str(), language);
                let shared = model.is_some_and(|model| model.place() == Place::Gpu);
                Service::Local {
                    model,
                    device: if shared { &stt.gpu_device_id } else { "cpu" }.to_owned(),
                }
            }
            _ => Service::Unknown,
        };
        let hears_words = channel == Channel::Own
            && match &service {
                Service::Local { model, .. } => *model == Some(Model::Kanaria),
                Service::Custom(_) | Service::Unknown => false,
                _ => true,
            };
        Self {
            vocabulary: if hears_words {
                vocabulary(stt, &source)
            } else {
                Vec::new()
            },
            provider,
            source,
            service,
        }
    }
}

fn members(chosen: &[SttProvider], source: &SourceLanguage) -> Vec<SttProvider> {
    let detects = matches!(source, SourceLanguage::Detected { .. });
    let members: Vec<_> = chosen
        .iter()
        .filter(|provider| !(detects && **provider == SttProvider::Deepgram))
        .cloned()
        .collect();
    if members.is_empty() {
        vec![SttProvider::ElevenlabsScribe]
    } else {
        members
    }
}
