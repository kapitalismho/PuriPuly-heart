use std::collections::BTreeSet;

use puripuly_base::Channel;
use puripuly_messages::{Message, Need, NeedKind, UnavailableReason};
use puripuly_settings::{
    PeerSourceMode, QwenRegion, Settings, SttProvider, language_info, normalize_local_llm_base_url,
};

use crate::choices::DIRECT_VOICE_LABEL;
use crate::custom_stt;
use crate::endpoint::{Origin, origin, parse, plain};
use crate::evidence::{Evidence, ManagedKey, ModelStatus};
use crate::keys::Found;
use crate::models;
use crate::project::DIRECT_VOICE;
use crate::recognition;

const SONIOX_ENDPOINT: &str = "wss://stt-rt.soniox.com/transcribe-websocket";
const LOCAL_TRANSLATION_URL: &str = "http://127.0.0.1:11434/v1";
const ROLLING_ORDER: [(&str, &str); 3] = [
    ("gemini_transcribe", "gemini_api_key"),
    ("elevenlabs_scribe", "elevenlabs_scribe_api_key"),
    ("deepgram", "deepgram_api_key"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Everything,
    Own,
    Peer,
    Translation,
}

#[derive(Clone, Copy)]
struct Subject {
    name: &'static str,
    id: &'static str,
}

const OWN: Subject = Subject {
    name: "Self",
    id: "self",
};
const PEER: Subject = Subject {
    name: "Peer",
    id: "peer",
};
const TRANSLATION: Subject = Subject {
    name: "Translation",
    id: "translation",
};
const OWN_SOURCE: Subject = Subject {
    name: "Self source",
    id: "self_source",
};
const PEER_SOURCE: Subject = Subject {
    name: "Peer source",
    id: "peer_source",
};
const OWN_TARGET: Subject = Subject {
    name: "Self primary target",
    id: "self_target",
};
const OWN_SECOND_TARGET: Subject = Subject {
    name: "Self secondary target",
    id: "self_secondary_target",
};
const PEER_TARGET: Subject = Subject {
    name: "Peer target",
    id: "peer_target",
};
const CUSTOM_RECOGNITION: Subject = Subject {
    name: "Custom recognition",
    id: "custom_recognition",
};
const SONIOX_RECOGNITION: Subject = Subject {
    name: "Soniox recognition",
    id: "soniox_recognition",
};
const LOCAL_TRANSLATION: Subject = Subject {
    name: "Local translation",
    id: "local_translation",
};

#[derive(Clone, Copy)]
pub struct Check<'a> {
    pub committed: &'a Settings,
    pub evidence: &'a Evidence,
    pub doubted: &'a BTreeSet<&'static str>,
}

impl Check<'_> {
    pub fn inspect(&self, candidate: &Settings, scope: Scope) -> Vec<UnavailableReason> {
        let mut reasons = Vec::new();
        if scope == Scope::Everything {
            reasons.extend(target_languages(candidate));
        }
        if matches!(scope, Scope::Everything | Scope::Own) {
            reasons.extend(self.speech(candidate, Channel::Own));
        }
        if matches!(scope, Scope::Everything | Scope::Peer) {
            reasons.extend(self.speech(candidate, Channel::Peer));
        }
        if matches!(scope, Scope::Everything | Scope::Translation) {
            reasons.extend(self.translation(candidate));
        }
        if scope == Scope::Everything {
            reasons.extend(self.credential_destinations(candidate));
        }
        reasons
    }

    fn find(&self, id: &str) -> Found {
        if self.doubted.contains(id) {
            return Found::Missing;
        }
        self.evidence.keys.find_for_use(id)
    }

    fn speech(&self, settings: &Settings, channel: Channel) -> Vec<UnavailableReason> {
        let languages = &settings.intent.languages;
        let (subject, source, language, provider, automatic) = match channel {
            Channel::Own => (
                OWN,
                OWN_SOURCE,
                languages.source_language.as_str(),
                &settings.intent.stt.provider,
                false,
            ),
            Channel::Peer => (
                PEER,
                PEER_SOURCE,
                languages.effective_peer_source(),
                &settings.intent.peer_stt.provider,
                languages.peer_source_mode == PeerSourceMode::Auto,
            ),
        };
        if language_info(language).is_none() {
            return vec![unrecognized(source)];
        }
        if settings.uses_direct_voice(channel) {
            return self.direct_voice(subject).into_iter().collect();
        }
        let known = !matches!(provider, SttProvider::Other(_));
        let provider = provider.as_str();
        if !known || (provider == "qwen_audio" && !qwen_connects(settings)) {
            return vec![
                reason(
                    "recognition_incompatible",
                    format!("{} recognition settings are incompatible.", subject.name),
                )
                .about(subject),
            ];
        }
        let rolling = &settings.intent.stt.cloud_free_tier_providers;
        let detects = recognition::detects_language(provider, rolling);
        if automatic && !detects {
            return vec![reason(
                "peer_auto_unsupported",
                "Peer auto detection is not supported by the selected recognition provider(s).",
            )];
        }
        let single = [language];
        let expected: Vec<&str>;
        let hints: &[&str] = if automatic {
            expected = languages
                .peer_expected_languages
                .iter()
                .map(String::as_str)
                .collect();
            &expected
        } else {
            &single
        };
        if hints.iter().any(|hint| language_info(hint).is_none()) {
            return vec![reason(
                "peer_expected_languages",
                "Peer auto detection: choose recognized expected languages.",
            )];
        }
        if provider == "rolling_free" {
            let automatic = automatic
                || (channel == Channel::Own
                    && detects
                    && !settings.effective_secondary_source_language().is_empty());
            return self
                .rolling(subject, settings, hints, automatic)
                .into_iter()
                .collect();
        }
        self.recognizer(subject, settings, channel, provider, hints)
    }

    fn direct_voice(&self, subject: Subject) -> Option<UnavailableReason> {
        self.missing_key(
            subject,
            "gemini_api_key",
            Message::new(DIRECT_VOICE_LABEL),
            DIRECT_VOICE.to_owned(),
        )
    }

    fn missing_key(
        &self,
        subject: Subject,
        key: &str,
        provider: Message,
        name: String,
    ) -> Option<UnavailableReason> {
        match self.find(key) {
            Found::Present => None,
            Found::Missing => Some(
                reason(
                    "credential_missing",
                    format!("{}: add a credential for {name}.", subject.name),
                )
                .about(subject)
                .by(provider)
                .need(NeedKind::Credential, key),
            ),
            Found::Unreadable => Some(
                reason(
                    "credential_unchecked",
                    format!("{}: could not check credentials for {name}.", subject.name),
                )
                .about(subject)
                .by(provider),
            ),
        }
    }

    fn rolling(
        &self,
        subject: Subject,
        settings: &Settings,
        hints: &[&str],
        automatic: bool,
    ) -> Option<UnavailableReason> {
        let members = &settings.intent.stt.cloud_free_tier_providers;
        let eligible: Vec<&str> = ROLLING_ORDER
            .iter()
            .filter(|(member, _)| {
                members.iter().any(|chosen| chosen.as_str() == *member)
                    && (!automatic || *member != "deepgram")
                    && hints.iter().all(|hint| recognition::supports(member, hint))
            })
            .map(|(_, key)| *key)
            .collect();
        let Some(first) = eligible.first() else {
            return Some(
                reason(
                    "rolling_language_unsupported",
                    format!(
                        "{}: no enabled rolling recognition provider supports the configured language(s).",
                        subject.name
                    ),
                )
                .about(subject),
            );
        };
        let found: Vec<Found> = eligible.iter().map(|key| self.find(key)).collect();
        if found.contains(&Found::Present) {
            return None;
        }
        if found.contains(&Found::Unreadable) {
            return Some(
                reason(
                    "rolling_credential_unchecked",
                    format!(
                        "{}: could not check credentials for the compatible rolling recognition providers.",
                        subject.name
                    ),
                )
                .about(subject),
            );
        }
        let wanted = eligible
            .iter()
            .find(|key| self.doubted.contains(*key))
            .unwrap_or(first);
        Some(
            reason(
                "rolling_credential_missing",
                format!(
                    "{}: add a credential for an enabled, compatible rolling recognition provider.",
                    subject.name
                ),
            )
            .about(subject)
            .need(NeedKind::Credential, wanted),
        )
    }

    fn recognizer(
        &self,
        subject: Subject,
        settings: &Settings,
        channel: Channel,
        provider: &str,
        hints: &[&str],
    ) -> Vec<UnavailableReason> {
        let name = subject.name;
        let label = || Message::new(format!("provider.{provider}"));
        if hints
            .iter()
            .any(|hint| !recognition::supports(provider, hint))
        {
            let unsupported = reason(
                "language_unsupported",
                format!(
                    "{name}: {provider} does not support the configured recognition language(s)."
                ),
            )
            .about(subject)
            .by(label());
            return std::iter::once(unsupported)
                .chain(self.recognizer_key(subject, settings, provider))
                .collect();
        }
        let required: Vec<&'static str> = if provider == "local_tinyasr" {
            let mut models = Vec::new();
            for hint in hints {
                for model in recognition::required_models_for(provider, hint) {
                    if !models.contains(&model) {
                        models.push(model);
                    }
                }
            }
            models
        } else {
            recognition::required_models(provider).to_vec()
        };
        if !required.is_empty() {
            return required
                .iter()
                .filter_map(|model| self.model(subject, model))
                .collect();
        }
        if custom_stt::is_custom(provider) {
            let custom = &settings.intent.stt.custom;
            let realtime = custom_stt::is_realtime(provider, settings);
            let problem =
                if channel == Channel::Peer && realtime && custom_stt::detects_turns(&custom.extra)
                {
                    Some(reason(
                        "custom_peer_turn_detection",
                        "Peer Custom realtime recognition requires turn_detection=null.",
                    ))
                } else if !custom_stt::options_work(&custom.extra) {
                    Some(
                        reason(
                            "custom_options_invalid",
                            format!("{name}: configure valid Custom recognition options."),
                        )
                        .about(subject),
                    )
                } else if !custom_stt::endpoint_works(realtime, &custom.endpoint) {
                    Some(
                        reason(
                            "custom_endpoint_invalid",
                            format!("{name}: configure a valid Custom recognition endpoint."),
                        )
                        .about(subject),
                    )
                } else {
                    None
                };
            if let Some(problem) = problem {
                return vec![problem.need(NeedKind::Server, "custom_stt")];
            }
        }
        if provider == "soniox"
            && let Some(problem) = soniox_problem(settings)
        {
            return vec![
                reason("soniox_invalid", format!("{name}: Soniox {problem}.")).about(subject),
            ];
        }
        self.recognizer_key(subject, settings, provider)
            .into_iter()
            .collect()
    }

    fn recognizer_key(
        &self,
        subject: Subject,
        settings: &Settings,
        provider: &str,
    ) -> Option<UnavailableReason> {
        let label = Message::new(format!("provider.{provider}"));
        let name = format!("{provider} recognition");
        let key = match provider {
            "deepgram" => "deepgram_api_key",
            "elevenlabs_scribe" => "elevenlabs_scribe_api_key",
            "gemini_transcribe" => "gemini_api_key",
            "soniox" => "soniox_api_key",
            "qwen_audio" => qwen_key(settings),
            _ if custom_stt::is_custom(provider) => {
                return (self.evidence.keys.find("custom_stt_api_key") == Found::Unreadable).then(
                    || {
                        reason(
                            "credential_unchecked",
                            format!("{}: could not check credentials for {name}.", subject.name),
                        )
                        .about(subject)
                        .by(label)
                    },
                );
            }
            _ => return None,
        };
        self.missing_key(subject, key, label, name)
    }

    fn model(&self, subject: Subject, model: &str) -> Option<UnavailableReason> {
        let status = self
            .evidence
            .models
            .iter()
            .find(|state| state.asset.id == model)
            .map_or(ModelStatus::Unchecked, |state| state.status);
        let name = subject.name;
        let found = match status {
            ModelStatus::Installed => return None,
            ModelStatus::Downloading | ModelStatus::Importing | ModelStatus::Deleting => reason(
                "asset_busy",
                format!("{name}: wait for the operation on model asset {model} to finish."),
            ),
            ModelStatus::Invalid => reason(
                "asset_invalid",
                format!("{name}: model asset {model} is invalid or unreadable."),
            )
            .need(NeedKind::Model, model),
            ModelStatus::Missing => reason(
                "asset_missing",
                format!("{name}: install model asset {model}."),
            )
            .need(NeedKind::Model, model),
            ModelStatus::Unchecked => reason(
                "asset_unchecked",
                format!("{name}: could not check model asset {model}."),
            ),
        };
        let mut found = found.about(subject);
        found.message = found.message.with("model", models::display_name(model));
        Some(found)
    }

    fn translation(&self, settings: &Settings) -> Option<UnavailableReason> {
        let translation = &settings.intent.translation;
        if !translation
            .model
            .connections()
            .contains(&translation.connection)
        {
            return Some(
                reason(
                    "connection_unsupported",
                    "Translation: choose a connection supported by the selected model.",
                )
                .about(TRANSLATION)
                .need(NeedKind::Setting, "translation.connection"),
            );
        }
        let (provider, key) = match (translation.model.as_str(), translation.connection.as_str()) {
            ("index_translate_35b" | "index_translate_9b", _) => return None,
            ("managed_gemma", _) => return self.model(TRANSLATION, models::GEMMA_E4B),
            ("managed_gemma_26b", _) => return self.model(TRANSLATION, models::GEMMA_26B),
            ("custom_http", _) => {
                return self.extension(translation.http_extension_id.as_deref());
            }
            ("local_llm", _) => return self.local_translation(settings),
            (_, "managed") => return managed(self.evidence.managed.discord),
            (_, "managed_china") => return managed(self.evidence.managed.qq),
            (_, "chatgpt") => return self.chatgpt(),
            ("deepseek_v4_flash_41", "official_byok") => ("deepseek", "deepseek_api_key"),
            ("gpt_6_luna", "official_byok") => ("openai", "openai_api_key"),
            ("qwen38_flash", _) => {
                if !qwen_connects(settings) {
                    return Some(
                        reason(
                            "translation_incompatible",
                            "Translation settings are incompatible.",
                        )
                        .about(TRANSLATION),
                    );
                }
                ("qwen", qwen_key(settings))
            }
            _ => ("openrouter", "openrouter_api_key"),
        };
        self.missing_key(
            TRANSLATION,
            key,
            Message::new(format!("provider.{provider}")),
            provider.to_owned(),
        )
    }

    fn chatgpt(&self) -> Option<UnavailableReason> {
        match self.evidence.accounts.chatgpt {
            Some(true) => None,
            Some(false) => Some(
                reason("chatgpt_sign_in", "Translation: sign in to ChatGPT first.")
                    .about(TRANSLATION)
                    .need(NeedKind::Account, "chatgpt"),
            ),
            None => Some(unchecked_translation("chatgpt")),
        }
    }

    fn local_translation(&self, settings: &Settings) -> Option<UnavailableReason> {
        let local = &settings.intent.local_llm;
        let url = if local.base_url.is_empty() {
            LOCAL_TRANSLATION_URL
        } else {
            &local.base_url
        };
        if local.backend != "ollama"
            || local.model.trim().is_empty()
            || normalize_local_llm_base_url(url).is_err()
        {
            return Some(
                reason(
                    "local_translation_invalid",
                    "Translation: check the local endpoint, model, and options.",
                )
                .about(TRANSLATION)
                .need(NeedKind::Server, "local_llm"),
            );
        }
        (self.evidence.keys.find("local_llm_api_key") == Found::Unreadable).then(|| {
            reason(
                "local_translation_credential_unchecked",
                "Translation: could not check the local translation credential.",
            )
            .about(TRANSLATION)
        })
    }

    fn extension(&self, chosen: Option<&str>) -> Option<UnavailableReason> {
        let Some(chosen) = chosen.filter(|chosen| !chosen.is_empty()) else {
            return Some(
                reason(
                    "extension_unselected",
                    "Translation: choose an HTTP translation extension.",
                )
                .about(TRANSLATION)
                .need(NeedKind::Setting, "translation.http_extension_id"),
            );
        };
        let Some(extensions) = &self.evidence.extensions else {
            return Some(
                reason(
                    "extension_unchecked",
                    "Translation: could not check the HTTP translation extension registry.",
                )
                .about(TRANSLATION),
            );
        };
        let Some(extension) = extensions.iter().find(|extension| extension.id == chosen) else {
            return Some(
                reason(
                    "extension_missing",
                    "Translation: install or repair the selected HTTP translation extension.",
                )
                .about(TRANSLATION)
                .need(NeedKind::Extension, chosen),
            );
        };
        let lacking = extension
            .secrets
            .iter()
            .map(|secret| self.evidence.keys.find(&secret.key))
            .find(|found| *found != Found::Present)?;
        Some(if lacking == Found::Missing {
            reason(
                "extension_credential_missing",
                "Translation: add the required credentials for the selected HTTP extension.",
            )
            .about(TRANSLATION)
            .need(NeedKind::Extension, chosen)
        } else {
            reason(
                "extension_credential_unchecked",
                "Translation: could not check credentials for the selected HTTP extension.",
            )
            .about(TRANSLATION)
        })
    }

    fn credential_destinations<'a>(
        &'a self,
        candidate: &'a Settings,
    ) -> impl Iterator<Item = UnavailableReason> + 'a {
        let (before, after) = (&self.committed.intent, &candidate.intent);
        [
            (
                CUSTOM_RECOGNITION,
                "custom_stt_api_key",
                &before.stt.custom.endpoint,
                &after.stt.custom.endpoint,
                custom_origin as fn(&str) -> Option<Origin>,
            ),
            (
                SONIOX_RECOGNITION,
                "soniox_api_key",
                &before.stt.soniox.endpoint,
                &after.stt.soniox.endpoint,
                soniox_origin,
            ),
            (
                LOCAL_TRANSLATION,
                "local_llm_api_key",
                &before.local_llm.base_url,
                &after.local_llm.base_url,
                local_origin,
            ),
        ]
        .into_iter()
        .filter_map(|(subject, key, before, after, origin)| {
            if before == after {
                return None;
            }
            let destination = origin(after)?;
            if origin(before).as_ref() == Some(&destination) {
                return None;
            }
            let name = subject.name;
            match self.find(key) {
                Found::Missing => None,
                Found::Present => Some(reason(
                    "credential_destination_changed",
                    format!(
                        "{name}: reconnect or reconfigure the credential before changing endpoint origin."
                    ),
                )),
                Found::Unreadable => Some(reason(
                    "credential_destination_unchecked",
                    format!(
                        "{name}: could not check the shared credential before changing endpoint origin."
                    ),
                )),
            }
            .map(|found| found.about(subject))
        })
    }
}

fn custom_origin(endpoint: &str) -> Option<Origin> {
    let url = parse(endpoint.trim())?;
    plain(&url, &["http", "https", "ws", "wss"]).then(|| origin(&url))?
}

fn soniox_origin(endpoint: &str) -> Option<Origin> {
    let endpoint = if endpoint.is_empty() {
        SONIOX_ENDPOINT
    } else {
        endpoint
    };
    let url = parse(endpoint)?;
    matches!(url.scheme.as_str(), "ws" | "wss").then(|| origin(&url))?
}

fn local_origin(endpoint: &str) -> Option<Origin> {
    let endpoint = if endpoint.is_empty() {
        LOCAL_TRANSLATION_URL
    } else {
        endpoint
    };
    origin(&parse(&normalize_local_llm_base_url(endpoint).ok()?)?)
}

fn soniox_problem(settings: &Settings) -> Option<&'static str> {
    let soniox = &settings.intent.stt.soniox;
    let endpoint = if soniox.endpoint.is_empty() {
        SONIOX_ENDPOINT
    } else {
        &soniox.endpoint
    };
    let valid = parse(endpoint).is_some_and(|url| {
        let (user, password) = url.sign_in();
        matches!(url.scheme.as_str(), "ws" | "wss")
            && url.host().is_some()
            && url.fragment.is_empty()
            && user.is_empty() == password.is_empty()
    });
    if !valid {
        Some("configure a valid WebSocket endpoint")
    } else if soniox.keepalive_interval_s <= 0.0 {
        Some("keepalive_interval_s must be > 0")
    } else if soniox.trailing_silence_ms < 0 {
        Some("trailing_silence_ms must be >= 0")
    } else {
        None
    }
}

fn target_languages(settings: &Settings) -> impl Iterator<Item = UnavailableReason> {
    let languages = &settings.intent.languages;
    [
        (OWN_TARGET, languages.target_language.as_str(), true),
        (
            OWN_SECOND_TARGET,
            languages.secondary_target_language.as_str(),
            false,
        ),
        (PEER_TARGET, languages.effective_peer_target(), true),
    ]
    .into_iter()
    .filter(|(_, code, required)| (*required || !code.is_empty()) && language_info(code).is_none())
    .map(|(subject, _, _)| {
        reason(
            "language_unrecognized",
            format!("{}: choose a recognized language.", subject.name),
        )
        .about(subject)
    })
}

fn qwen_connects(settings: &Settings) -> bool {
    let qwen = &settings.intent.translation.qwen;
    qwen.endpoint(qwen.region).host(qwen.region).is_some()
}

fn qwen_key(settings: &Settings) -> &'static str {
    match settings.intent.translation.qwen.region {
        QwenRegion::Beijing => "alibaba_api_key_beijing",
        QwenRegion::Singapore => "alibaba_api_key_singapore",
    }
}

fn managed(key: ManagedKey) -> Option<UnavailableReason> {
    let found = match key {
        ManagedKey::Ready => return None,
        ManagedKey::Missing => reason(
            "managed_account_missing",
            "Translation: connect the selected managed OpenRouter account first.",
        ),
        ManagedKey::Conflict => reason(
            "managed_route_conflict",
            "Translation: the selected managed route conflicts with the local OpenRouter account.",
        ),
        ManagedKey::Unreadable => return Some(unchecked_translation("openrouter")),
    };
    Some(found.about(TRANSLATION).need(NeedKind::Account, "managed"))
}

fn unchecked_translation(provider: &str) -> UnavailableReason {
    reason(
        "credential_unchecked",
        format!("Translation: could not check credentials for {provider}."),
    )
    .about(TRANSLATION)
    .by(Message::new(format!("provider.{provider}")))
}

fn unrecognized(subject: Subject) -> UnavailableReason {
    reason(
        "language_unrecognized",
        format!("{}: choose a recognized language.", subject.name),
    )
    .about(subject)
}

fn reason(code: &str, text: impl Into<String>) -> UnavailableReason {
    UnavailableReason {
        message: Message::new(format!("availability.{code}")),
        text: text.into(),
        needs: None,
    }
}

trait Detail: Sized {
    fn about(self, subject: Subject) -> Self;
    fn by(self, provider: Message) -> Self;
    fn need(self, kind: NeedKind, id: &str) -> Self;
}

impl Detail for UnavailableReason {
    fn about(mut self, subject: Subject) -> Self {
        let scope = Message::new(format!("availability.scope.{}", subject.id));
        self.message = self.message.with("scope", scope);
        self
    }

    fn by(mut self, provider: Message) -> Self {
        self.message = self.message.with("provider", provider);
        self
    }

    fn need(mut self, kind: NeedKind, id: &str) -> Self {
        self.needs = Some(Need::new(kind, id));
        self
    }
}
