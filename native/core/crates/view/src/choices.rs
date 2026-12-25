use std::collections::BTreeMap;

use puripuly_base::Channel;
use puripuly_messages::{
    CalibrationChoices, Choice, ChoicesState, FieldRule, Message, Need, NeedKind, NumberRange,
    PhotoSelection, Phrase, Scalar, TextScale, UnavailableReason,
};
use puripuly_settings::{
    Connection, Hand, LANGUAGES, Language, LlmProvider, OscMode, OverlayAnchor, OverlaySize,
    OverlayTarget, PhotoCoordinates, PhotoFallback, PhotoRoute, QwenRegion, RealtimeProfile,
    Settings, TranslationModel, VAD_ONSET_MIN, WASAPI_COMPATIBILITY, llm_provider,
};

use crate::availability::Availability;
use crate::custom_stt;
use crate::evidence::{Evidence, Gpu, LoopbackName, LoopbackTarget, ModelPurpose, ModelStatus};
use crate::option::{ChoiceBuilder, RuleBuilder};
use crate::plan::{MAX_FORMAT_LENGTH, MAX_TERMS, Plan, Rejection, photo_routes};
use crate::project::{
    AUTOMATIC, DIRECT_VOICE, GEMMA_CPU, GEMMA_GPU, photo_selection, project_settings,
    recognition_choice, translation_choice,
};
use crate::recognition;
use crate::text::LOCALES;

pub(crate) const DIRECT_VOICE_LABEL: &str = "settings.voice_translation.gemini-4-live-translate";

const RECOMMENDED_CLOUD: &str = "settings.stt.section.recommended_cloud";
const CLOUD: &str = "settings.stt.section.cloud";
const CPU: &str = "settings.stt.section.cpu_inference";
const GPU: &str = "settings.stt.section.gpu_inference";
const CUSTOM: &str = "settings.stt.section.custom";

pub(crate) const RECOGNITION: [(&str, &str); 16] = [
    ("rolling_free", RECOMMENDED_CLOUD),
    ("soniox", RECOMMENDED_CLOUD),
    ("qwen_audio", RECOMMENDED_CLOUD),
    ("local_cpu_auto", "settings.stt.section.recommended_local"),
    ("deepgram", CLOUD),
    ("elevenlabs_scribe", CLOUD),
    ("gemini_transcribe", CLOUD),
    ("local_cohere_gpu", GPU),
    ("local_qwen_gpu", GPU),
    (DIRECT_VOICE, "settings.stt.section.all_in_one"),
    ("local_cohere_nano", CPU),
    ("local_gigaam", CPU),
    ("local_fun_asr_nano", CPU),
    ("local_kanaria_ja", CPU),
    ("custom_offline", CUSTOM),
    ("custom_realtime", CUSTOM),
];

const CLOUD_MODELS: &str = "settings.translation_model.section.recommended_cloud";
const LOCAL_MODELS: &str = "settings.translation_model.section.local";
const OWN_MODELS: &str = "settings.translation_model.section.user_settings";

const OTHER_MODELS: &str = "settings.translation_model.section.others";

pub(crate) const TRANSLATION: [(&str, &str); 12] = [
    ("index_translate_35b", CLOUD_MODELS),
    ("gemma4_26b_31b", CLOUD_MODELS),
    ("deepseek_v4_flash_41", CLOUD_MODELS),
    ("gpt_6_luna", CLOUD_MODELS),
    (GEMMA_CPU, LOCAL_MODELS),
    (GEMMA_GPU, LOCAL_MODELS),
    ("managed_gemma_26b", LOCAL_MODELS),
    (
        DIRECT_VOICE,
        "settings.translation_model.section.all_in_one",
    ),
    ("local_llm", OWN_MODELS),
    ("custom_http", OWN_MODELS),
    ("index_translate_9b", OTHER_MODELS),
    ("qwen38_flash", OTHER_MODELS),
];

const FREE_TIERS: [(&str, &str); 3] = [
    ("elevenlabs_scribe", "elevenlabs_scribe_api_key"),
    ("gemini_transcribe", "gemini_api_key"),
    ("deepgram", "deepgram_api_key"),
];
const VOCABULARY: [&str; 6] = [
    "rolling_free",
    "deepgram",
    "soniox",
    "gemini_transcribe",
    "qwen_audio",
    "elevenlabs_scribe",
];
const EXPECTED_LANGUAGES: [&str; 4] = ["rolling_free", "soniox", "gemini_transcribe", "qwen_audio"];
const HOST_APIS: [(&str, &str); 3] = [
    ("MME", "settings.audio_host_api.option.windows_mme"),
    (
        "Windows WASAPI",
        "settings.audio_host_api.option.windows_wasapi",
    ),
    (
        "Windows DirectSound",
        "settings.audio_host_api.option.windows_directsound",
    ),
];
const RECOGNITION_UNUSED: &str = "availability.not_used.recognition";
const TRANSLATION_UNUSED: &str = "availability.not_used.translation";
const PHOTO_UNUSED: &str = "availability.not_used.photo";
const DESKTOP_CAPTIONS_ONLY: &str = "availability.not_used.desktop_captions";
const VR_CAPTIONS_ONLY: &str = "availability.not_used.vr_captions";
const DEFAULT_OPTION: &str = "settings.default_option";
const DEVICE_MISSING: &str = "availability.device_missing";

pub(crate) fn recognition_label(value: &str) -> String {
    if value == DIRECT_VOICE {
        DIRECT_VOICE_LABEL.to_owned()
    } else {
        format!("provider.{value}")
    }
}

pub(crate) fn translation_label(value: &str) -> String {
    match value {
        DIRECT_VOICE => DIRECT_VOICE_LABEL.to_owned(),
        "local_llm" => "provider.local_llms".to_owned(),
        _ => format!("provider.{value}"),
    }
}

pub fn check_listed(held: &Settings, plan: &Plan, evidence: &Evidence) -> Result<(), Rejection> {
    let before = serde_json::to_value(project_settings(held).values);
    let after = serde_json::to_value(project_settings(&plan.settings).values);
    let (Ok(before), Ok(mut after)) = (before, after) else {
        unreachable!("settings values are plain JSON");
    };
    if let Some(target) = &plan.loopback_target
        && !target.is_empty()
    {
        after["audio.loopback_target"] = target.as_str().into();
    }
    let rules = build_rules(&plan.settings, evidence, &Availability::default());
    for field in &plan.fields {
        let Some(options) = rules.get(*field).and_then(|rule| rule.options.as_ref()) else {
            continue;
        };
        let value = &after[*field];
        if *value == before[*field] {
            continue;
        }
        let single = value.get("mode").unwrap_or(value);
        let items = single
            .as_array()
            .map_or_else(|| std::slice::from_ref(single), Vec::as_slice);
        for item in items {
            let listed = options.iter().find(|option| match &option.value {
                Scalar::Text(text) => item.as_str() == Some(text),
                Scalar::Number(number) => item.as_number() == Some(number),
            });
            if listed.is_none_or(|option| !option.selectable) {
                let reason = listed
                    .and_then(|option| option.reason.clone())
                    .unwrap_or_else(|| Message::new("settings.rejected.choice"));
                return Err(Rejection { field, reason });
            }
        }
    }
    Ok(())
}

pub fn build_choices(
    settings: &Settings,
    evidence: &Evidence,
    availability: Option<&Availability>,
) -> ChoicesState {
    let unchecked = Availability::default();
    let languages = &settings.intent.languages;
    let mut recent_languages: Vec<String> = Vec::with_capacity(3);
    for code in languages
        .recent_source_languages
        .iter()
        .chain(&languages.recent_target_languages)
    {
        if recent_languages.len() < 3 && !recent_languages.contains(code) {
            recent_languages.push(code.clone());
        }
    }
    ChoicesState {
        checked: availability.is_some(),
        fields: build_rules(settings, evidence, availability.unwrap_or(&unchecked)),
        calibration: calibration(),
        gpu_discovered: evidence.devices.recognition_gpus.is_some()
            && evidence.devices.translation_gpus.is_some(),
        recent_languages,
    }
}

fn calibration() -> CalibrationChoices {
    CalibrationChoices {
        anchors: OverlayAnchor::ALL
            .iter()
            .map(|anchor| {
                Choice::text(anchor.as_str())
                    .label(format!("settings.overlay.calibration.anchor.{anchor}"))
            })
            .collect(),
        distance: NumberRange {
            minimum: 0.5,
            maximum: 2.0,
        },
        offset_step: 0.05,
        text_scales: [("large", 1.05), ("normal", 1.0), ("small", 0.95)]
            .into_iter()
            .map(|(name, value)| TextScale {
                value,
                label: Message::new(format!("settings.overlay.calibration.text_scale.{name}")),
            })
            .collect(),
    }
}

fn build_rules(
    settings: &Settings,
    evidence: &Evidence,
    availability: &Availability,
) -> BTreeMap<String, FieldRule> {
    let intent = &settings.intent;
    let devices = &evidence.devices;
    let own = recognition_choice(settings, Channel::Own);
    let peer = recognition_choice(settings, Channel::Peer);
    let uses = |provider: &str| own == provider || peer == provider;
    let selection = translation_choice(settings);
    let (model, connection) = (&intent.translation.model, &intent.translation.connection);
    let direct = settings.uses_direct_voice(Channel::Own);
    let custom_http = *model == TranslationModel::CustomHttp && !direct;
    let local_llm = *model == TranslationModel::LocalLlm && !direct;
    let gemma = matches!(
        model,
        TranslationModel::ManagedGemma | TranslationModel::ManagedGemma26b
    );
    let qwen =
        uses("qwen_audio") || !direct && llm_provider(model, connection) == Some(LlmProvider::Qwen);
    let custom_stt = [own, peer].into_iter().any(custom_stt::is_custom);
    let photo = photo_selection(intent.photo.route);
    let custom_photo = photo == PhotoSelection::Custom;
    let desktop = intent.overlay.target == OverlayTarget::Desktop;
    let source = intent.languages.source_language.as_str();
    let secondary = settings.self_secondary_source_languages();
    let peer_detects = peer == DIRECT_VOICE
        || recognition::detects_language(peer, &intent.stt.cloud_free_tier_providers);
    let none = || Choice::text("").label("dashboard.language.secondary_target.none");
    let free = FieldRule::free;
    let used = |applies: bool, otherwise: &str| free().applies(applies, otherwise);

    let mut rules = BTreeMap::new();
    let mut set = |name: &str, rule: FieldRule| {
        rules.insert(name.to_owned(), rule);
    };
    set(
        "locale",
        FieldRule::listed(
            LOCALES
                .iter()
                .map(|code| Choice::text(*code).named(code))
                .collect(),
        ),
    );
    set(
        "languages.source",
        FieldRule::listed(languages(None, |_| None)),
    );
    set(
        "languages.target",
        FieldRule::listed(languages(None, |_| None)),
    );
    set(
        "languages.peer_target",
        FieldRule::listed(languages(None, |_| None)),
    );
    set(
        "languages.secondary_source",
        FieldRule::listed(languages(Some(none()), |code| {
            if code == source {
                Some("availability.language_in_use")
            } else if !secondary.contains(&code) {
                Some("settings.rejected.secondary_source")
            } else {
                None
            }
        }))
        .applies(
            secondary.contains(&source),
            "settings.rejected.secondary_source",
        ),
    );
    set(
        "languages.secondary_target",
        FieldRule::listed(languages(Some(none()), |code| {
            (code == intent.languages.target_language).then_some("availability.language_in_use")
        })),
    );
    let automatic = Choice::text(AUTOMATIC)
        .label("dashboard.peer_source.automatic")
        .described("dashboard.peer_source.automatic.description".to_owned())
        .refused((!peer_detects).then(|| Message::new("availability.peer_auto_unsupported")));
    set(
        "languages.peer_source",
        FieldRule::listed(languages(Some(automatic), |_| None)),
    );
    set(
        "recognition.self",
        FieldRule::listed(recognizers(&availability.own)),
    );
    set(
        "recognition.peer",
        FieldRule::listed(recognizers(&availability.peer)),
    );
    set(
        "stt.cloud_free_tier_providers",
        FieldRule::listed(free_tiers(evidence))
            .applies(uses("rolling_free"), "settings.cloud_free_tier.inactive"),
    );
    set(
        "stt.speaker_diarization",
        used(
            matches!(peer, "soniox" | "elevenlabs_scribe"),
            "settings.speaker_diarization.inactive",
        ),
    );
    set(
        "stt.gpu_device_id",
        FieldRule::listed(gpus(
            &intent.stt.gpu_device_id,
            devices.recognition_gpus.as_deref(),
        ))
        .applies(
            recognition::GPU_PROVIDERS.into_iter().any(uses),
            RECOGNITION_UNUSED,
        ),
    );
    for name in [
        "stt.custom.endpoint",
        "stt.custom.model",
        "stt.custom.extra_json",
    ] {
        set(name, used(custom_stt, RECOGNITION_UNUSED));
    }
    set(
        "stt.custom.realtime_profile",
        listed(RealtimeProfile::ALL, "settings.custom_stt.realtime_profile")
            .applies(uses("custom_realtime"), RECOGNITION_UNUSED),
    );
    let mut vocabulary = used(
        VOCABULARY.contains(&own) || !direct && recognition::uses_hotword_model(own, source),
        RECOGNITION_UNUSED,
    );
    vocabulary.max_items = Some(MAX_TERMS);
    set("vocabulary.terms", vocabulary);
    set(
        "peer_expected_languages",
        FieldRule::listed(languages(None, |_| None))
            .applies(EXPECTED_LANGUAGES.contains(&peer), RECOGNITION_UNUSED),
    );
    set(
        "translation.selection",
        FieldRule::listed(translators(availability)),
    );
    set(
        "translation.connection",
        FieldRule::listed(connections(model, availability))
            .applies(!direct && !custom_http && !gemma, TRANSLATION_UNUSED),
    );
    set(
        "translation.gpu_device_id",
        FieldRule::listed(gpus(
            &intent.translation.gpu_device_id,
            devices.translation_gpus.as_deref(),
        ))
        .applies(
            !direct && (selection == GEMMA_GPU || *model == TranslationModel::ManagedGemma26b),
            TRANSLATION_UNUSED,
        ),
    );
    set(
        "translation.http_extension_id",
        FieldRule::listed(extensions(evidence, availability))
            .applies(custom_http, TRANSLATION_UNUSED),
    );
    set(
        "translation.qwen.region",
        listed(QwenRegion::ALL, "region").applies(qwen, TRANSLATION_UNUSED),
    );
    set("translation.qwen.api_host", used(qwen, TRANSLATION_UNUSED));
    for name in [
        "local_llm.base_url",
        "local_llm.model",
        "local_llm.extra_body_json",
    ] {
        set(name, used(local_llm, TRANSLATION_UNUSED));
    }
    set(
        "photo.selection",
        listed(&["luna", "gemini", "custom"], "settings.photo.model"),
    );
    let routes = photo_routes(photo);
    set(
        "photo.route",
        FieldRule::listed(
            routes
                .iter()
                .map(|route| photo_route(*route, evidence))
                .collect(),
        )
        .applies(routes.len() > 1, PHOTO_UNUSED),
    );
    set(
        "photo.gemini_fallback",
        listed(PhotoFallback::ALL, "settings.photo.gemini_fallback")
            .applies(photo == PhotoSelection::Gemini, PHOTO_UNUSED),
    );
    for name in ["photo.base_url", "photo.model", "photo.extra_body_json"] {
        set(name, used(custom_photo, PHOTO_UNUSED));
    }
    set(
        "photo.coordinates",
        listed(PhotoCoordinates::ALL, "settings.photo.coordinates")
            .applies(custom_photo, PHOTO_UNUSED),
    );
    set(
        "chatbox.source",
        listed(&["on", "off", "custom"], "settings.chatbox_source"),
    );
    let mut format = free();
    format.max_length = Some(MAX_FORMAT_LENGTH);
    set("chatbox.custom_format", format);
    set("osc.connection", listed(OscMode::ALL, "settings.osc.mode"));
    let dictionary = evidence
        .models
        .iter()
        .find(|state| state.asset.purpose == ModelPurpose::Reading)
        .filter(|state| state.status != ModelStatus::Installed)
        .map(|state| Need::new(NeedKind::Model, state.asset.id));
    set("readings.japanese_furigana", free().needing(dictionary));
    set(
        "overlay.mode",
        FieldRule::listed(
            ["steamvr", "steamvr_compatibility", "desktop"]
                .into_iter()
                .map(|mode| {
                    Choice::text(mode)
                        .label(format!("settings.overlay.target.{mode}"))
                        .described(format!("settings.overlay.target.{mode}.description"))
                })
                .collect(),
        ),
    );
    set(
        "overlay.background_alpha",
        used(desktop, DESKTOP_CAPTIONS_ONLY).range(0.0, Some(1.0), Some(0.1)),
    );
    set(
        "overlay.swap_caption_languages",
        used(desktop, DESKTOP_CAPTIONS_ONLY),
    );
    set(
        "overlay.desktop_size",
        FieldRule::listed(
            OverlaySize::ALL
                .iter()
                .rev()
                .map(|size| {
                    Choice::text(size.as_str())
                        .label(format!("settings.overlay.desktop.size.option.{size}"))
                })
                .collect(),
        )
        .applies(desktop, DESKTOP_CAPTIONS_ONLY),
    );
    set("overlay.calibration", used(!desktop, VR_CAPTIONS_ONLY));
    set(
        "audio.input_host_api",
        FieldRule::listed(host_apis(settings, evidence)),
    );
    set(
        "audio.input_device",
        FieldRule::listed(microphones(settings, evidence)),
    );
    set(
        "audio.loopback_target",
        FieldRule::listed(devices.loopback.iter().map(loopback).collect()),
    );
    for name in ["self_vad.speech_threshold", "peer_vad.speech_threshold"] {
        set(name, free().range(VAD_ONSET_MIN, Some(1.0), Some(0.05)));
    }
    for name in ["peer_vad.hangover_ms", "peer_vad.pre_roll_ms"] {
        set(name, free().range(0.0, None, None));
    }
    set(
        "voice_input.enabled",
        used(
            intent.voice_input.guide_seen,
            "settings.rejected.voice_guide",
        ),
    );
    set("voice_input.hand", listed(Hand::ALL, "settings.voice.hand"));
    set(
        "voice_input.sound_volume",
        FieldRule::listed(
            [0, 30, 70, 100]
                .into_iter()
                .map(|volume| Choice::number(volume).named(&format!("{volume}%")))
                .collect(),
        )
        .range(0.0, Some(100.0), None),
    );
    for name in [
        "prompt.text",
        "photo.enabled",
        "photo.delete_translated",
        "chatbox.activation_notice.enabled",
        "vrc_mic_intercept.enabled",
        "clipboard.enabled",
        "telemetry.enabled",
        "readings.korean_romanization",
        "readings.mandarin_pinyin",
        "overlay.translation.enabled",
        "overlay.peer_original.enabled",
        "voice_input.sound_muted",
        "voice_input.haptics",
        "voice_input.guide_seen",
    ] {
        set(name, free());
    }
    rules
}

fn listed<Id: std::fmt::Display>(ids: &[Id], prefix: &str) -> FieldRule {
    FieldRule::listed(
        ids.iter()
            .map(|id| Choice::text(id.to_string()).label(format!("{prefix}.{id}")))
            .collect(),
    )
}

fn languages(
    leading: Option<Choice>,
    refusal: impl Fn(&str) -> Option<&'static str>,
) -> Vec<Choice> {
    let mut options = Vec::with_capacity(LANGUAGES.len() + 1);
    options.extend(leading);
    let mut named: Vec<&Language> = LANGUAGES.iter().collect();
    named.sort_unstable_by_key(|language| language.name);
    options.extend(named.into_iter().map(|language| {
        Choice::text(language.code)
            .label(format!("language.{}", language.code))
            .refused(refusal(language.code).map(Message::new))
    }));
    options
}

fn recognizers(reasons: &BTreeMap<&'static str, Vec<UnavailableReason>>) -> Vec<Choice> {
    RECOGNITION
        .into_iter()
        .map(|(value, section)| {
            let label = recognition_label(value);
            Choice::text(value)
                .described(format!("{label}.description"))
                .label(label)
                .within(section)
                .blocked(reasons.get(value))
        })
        .collect()
}

fn translators(availability: &Availability) -> Vec<Choice> {
    TRANSLATION
        .into_iter()
        .map(|(value, section)| {
            let description = if value == DIRECT_VOICE {
                format!("{DIRECT_VOICE_LABEL}.description")
            } else {
                format!("settings.translation_model.{value}.description")
            };
            Choice::text(value)
                .label(translation_label(value))
                .described(description)
                .within(section)
                .blocked(availability.translation.get(value))
        })
        .collect()
}

fn connections(model: &TranslationModel, availability: &Availability) -> Vec<Choice> {
    model
        .connections()
        .iter()
        .map(|connection| {
            let label = match (connection, model) {
                (Connection::OfficialByok, TranslationModel::DeepseekV4Flash41) => "deepseek_api",
                (Connection::OfficialByok, TranslationModel::Qwen38Flash) => "alibaba_model_studio",
                (Connection::OfficialByok, _) => "openai_api",
                _ => connection.as_str(),
            };
            let option = Choice::text(connection.as_str())
                .label(format!("settings.translation_connection.{label}"))
                .blocked(availability.connection.get(connection.as_str()));
            if matches!(
                connection,
                Connection::Chatgpt | Connection::OpenrouterKorea
            ) {
                option.described(format!(
                    "settings.translation_connection.{connection}.description"
                ))
            } else {
                option
            }
        })
        .collect()
}

fn free_tiers(evidence: &Evidence) -> Vec<Choice> {
    FREE_TIERS
        .into_iter()
        .map(|(provider, key)| {
            let option = Choice::text(provider).label(format!("provider.{provider}"));
            if evidence.keys.usable(key) {
                return option;
            }
            let mut option = option.because(Some(
                Message::new("availability.credential_missing")
                    .with("scope", Message::new("availability.scope.self"))
                    .with("provider", Message::new(format!("provider.{provider}"))),
            ));
            option.needs = Some(Need::new(NeedKind::Credential, key));
            option
        })
        .collect()
}

fn extensions(evidence: &Evidence, availability: &Availability) -> Vec<Choice> {
    let mut options = vec![Choice::text("").label("settings.http_extension.none")];
    options.extend(evidence.extensions.iter().flatten().map(|extension| {
        let mut option = Choice::text(extension.id.as_str())
            .named(&extension.name)
            .blocked(availability.extension.get(&extension.id));
        option.description = extension
            .description
            .clone()
            .filter(|description| !description.is_empty())
            .map(Phrase::Text);
        option
    }));
    options
}

fn gpus(selected: &str, found: Option<&[Gpu]>) -> Vec<Choice> {
    let devices = found.unwrap_or_default();
    let mut options = Vec::with_capacity(devices.len() + 2);
    options.push(Choice::text(AUTOMATIC).label("settings.gpu_device.auto"));
    options.extend(devices.iter().map(|device| {
        let mut option = Choice::text(device.id.as_str()).named(&device.name);
        let shared = devices
            .iter()
            .filter(|other| other.name == device.name)
            .count()
            > 1;
        option.description = shared.then(|| Phrase::Text(backend_label(&device.backend)));
        option
    }));
    if selected == AUTOMATIC || devices.iter().any(|device| device.id == selected) {
        return options;
    }
    if found.is_none() {
        options.push(Choice::text(selected).named(selected));
        return options;
    }
    let physical = selected.strip_prefix("vulkan:").unwrap_or(selected);
    let device = devices
        .iter()
        .find(|device| device.id.starts_with("gpu:") && device.backend == physical)
        .or_else(|| devices.iter().find(|device| device.id == physical));
    options.push(match device {
        Some(device) => Choice::text(selected).named(&format!("Vulkan · {}", device.name)),
        None => {
            let mut option = Choice::text(selected).refused(Some(Message::new(DEVICE_MISSING)));
            option.label =
                Some(Message::new("settings.gpu_device.unavailable").with("device", selected));
            option
        }
    });
    options
}

fn backend_label(backend: &str) -> String {
    let backend = backend.trim();
    let number = backend
        .get(..6)
        .filter(|start| start.eq_ignore_ascii_case("vulkan"))
        .map(|_| backend[6..].trim_start())
        .filter(|rest| !rest.is_empty() && rest.chars().all(char::is_numeric));
    number.map_or_else(|| backend.to_owned(), |number| format!("Vulkan {number}"))
}

fn photo_route(route: PhotoRoute, evidence: &Evidence) -> Choice {
    let label = format!("settings.photo.route.{route}");
    let option = Choice::text(route.as_str()).label(label.as_str());
    let option = if route == PhotoRoute::Managed {
        option.described(format!("{label}.description"))
    } else {
        option
    };
    let scope = || Message::new("settings.photo.enabled.title");
    let (ready, reason, needs) = match route {
        PhotoRoute::Custom => return option,
        PhotoRoute::Chatgpt => (
            evidence.accounts.chatgpt == Some(true),
            Message::new("availability.chatgpt_sign_in"),
            Need::new(NeedKind::Account, "chatgpt"),
        ),
        PhotoRoute::Managed => (
            evidence.accounts.managed,
            Message::new("availability.managed_account_missing").with("scope", scope()),
            Need::new(NeedKind::Account, "managed"),
        ),
        PhotoRoute::Openai | PhotoRoute::Gemini => {
            let key = format!("{route}_api_key");
            (
                evidence.keys.usable(&key),
                Message::new("availability.credential_missing")
                    .with("scope", scope())
                    .with("provider", Message::new(label)),
                Need::new(NeedKind::Credential, key),
            )
        }
    };
    if ready {
        return option;
    }
    let mut option = option.because(Some(reason));
    option.needs = Some(needs);
    option
}

fn host_apis(settings: &Settings, evidence: &Evidence) -> Vec<Choice> {
    let selected = settings.intent.audio.input_host_api.as_str();
    let mut options = vec![Choice::text("").label(DEFAULT_OPTION)];
    for (api, label) in HOST_APIS {
        if evidence.devices.host_apis.iter().any(|found| found == api) {
            options.push(Choice::text(api).label(label));
            if api == "Windows WASAPI" {
                options.push(
                    Choice::text(WASAPI_COMPATIBILITY)
                        .label("settings.audio_host_api.option.windows_wasapi_compatibility"),
                );
            }
        }
    }
    keep_selected(options, selected)
}

fn microphones(settings: &Settings, evidence: &Evidence) -> Vec<Choice> {
    let audio = &settings.intent.audio;
    let api = match audio.input_host_api.trim() {
        WASAPI_COMPATIBILITY => "Windows WASAPI",
        api => api,
    };
    let mut names: Vec<&str> = Vec::new();
    for microphone in &evidence.devices.microphones {
        let name = microphone.name.as_str();
        if !name.is_empty()
            && (api.is_empty() || microphone.host_api == api)
            && !names.contains(&name)
        {
            names.push(name);
        }
    }
    let mut options = Vec::with_capacity(names.len() + 2);
    options.push(Choice::text("").label(DEFAULT_OPTION));
    options.extend(names.into_iter().map(|name| Choice::text(name).named(name)));
    keep_selected(options, &audio.input_device)
}

fn keep_selected(mut options: Vec<Choice>, selected: &str) -> Vec<Choice> {
    let listed = options
        .iter()
        .any(|option| matches!(&option.value, Scalar::Text(value) if value == selected));
    if !listed {
        options.push(
            Choice::text(selected)
                .named(selected)
                .refused(Some(Message::new(DEVICE_MISSING))),
        );
    }
    options
}

fn loopback(target: &LoopbackTarget) -> Choice {
    let section = if target.value.starts_with("process:") {
        "settings.desktop_audio.section.process"
    } else {
        "settings.desktop_audio.section.device"
    };
    let option = Choice::text(target.value.as_str());
    let option = match &target.name {
        LoopbackName::Known(id) => option.label(*id),
        LoopbackName::Plain(name) => option.named(name),
    };
    let mut option = option
        .within(section)
        .refused((!target.selectable).then(|| Message::new("settings.rejected.choice")));
    option.count = target.count;
    option
}
