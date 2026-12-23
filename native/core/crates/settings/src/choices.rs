use puripuly_base::Channel;

use crate::ids::*;
use crate::intent::*;
use crate::languages::{LANGUAGES, supported};
use crate::services::normalize_api_host;
use crate::state::{Evidence, TelemetryState, Verification};
use crate::{CaptureTarget, Invalid, Settings};

pub const CONNECTION_PRIORITY: &[Connection] = &[
    Connection::Managed,
    Connection::Chatgpt,
    Connection::Openrouter,
    Connection::OfficialByok,
];

const NOT_GEMINI: &[&str] = &["bg", "ca", "et", "hu", "lt", "lv", "ms", "ro", "sk"];
const NOT_QWEN: &[&str] = &["ca", "et", "lt", "lv", "tr", "uk"];

impl TranslationModel {
    pub fn connections(&self) -> &'static [Connection] {
        use Connection::*;
        match self {
            Self::IndexTranslate35b => &[PublicApi],
            Self::Gemma4 => &[Managed, Openrouter, OpenrouterKorea],
            Self::DeepseekV4Flash41 => &[Managed, ManagedChina, Openrouter, OfficialByok],
            Self::Gpt6Luna => &[Chatgpt, Openrouter, OfficialByok],
            Self::Qwen38Flash => &[OfficialByok],
            Self::ManagedGemma => &[Cpu, Gpu],
            Self::ManagedGemma26b => &[Gpu],
            Self::LocalLlm => &[Ollama],
            Self::CustomHttp => &[CustomHttp],
            Self::Other(_) => &[],
        }
    }

    pub fn default_connection(&self) -> Option<Connection> {
        let supported = self.connections();
        CONNECTION_PRIORITY
            .iter()
            .find(|connection| supported.contains(connection))
            .or(supported.first())
            .cloned()
    }
}

pub fn llm_provider(model: &TranslationModel, connection: &Connection) -> Option<LlmProvider> {
    Some(match (model, connection) {
        (TranslationModel::Gpt6Luna, Connection::OfficialByok) => LlmProvider::Openai,
        (TranslationModel::Gpt6Luna, Connection::Chatgpt) => LlmProvider::Chatgpt,
        (TranslationModel::DeepseekV4Flash41, Connection::OfficialByok) => LlmProvider::Deepseek,
        (TranslationModel::IndexTranslate35b, _) => LlmProvider::IndexTranslate,
        (TranslationModel::ManagedGemma | TranslationModel::ManagedGemma26b, _) => {
            LlmProvider::ManagedGemma
        }
        (TranslationModel::LocalLlm, _) => LlmProvider::LocalLlm,
        (TranslationModel::Qwen38Flash, _) => LlmProvider::Qwen,
        (TranslationModel::Other(_), _) => return None,
        _ => LlmProvider::Openrouter,
    })
}

pub fn secondary_source_languages(
    provider: &SttProvider,
    rolling: &[SttProvider],
) -> impl Iterator<Item = &'static str> + use<> {
    let excluded = match provider {
        SttProvider::Soniox => Some(&[][..]),
        SttProvider::GeminiTranscribe => Some(NOT_GEMINI),
        SttProvider::QwenAudio => Some(NOT_QWEN),
        SttProvider::RollingFree
            if rolling.is_empty()
                || rolling.contains(&SttProvider::GeminiTranscribe)
                    && !rolling.contains(&SttProvider::Deepgram) =>
        {
            Some(NOT_GEMINI)
        }
        _ => None,
    };
    excluded.into_iter().flat_map(|excluded| {
        LANGUAGES
            .iter()
            .map(|language| language.code)
            .filter(move |code| !excluded.contains(code))
    })
}

impl Translation {
    pub fn set_self_voice_route(&mut self, route: VoiceRoute) {
        let keyboard = self.model == TranslationModel::IndexTranslate35b;
        match (self.self_voice_route, route) {
            (VoiceRoute::AsrLlm, VoiceRoute::GeminiLiveTranslate) if !keyboard => {
                let previous =
                    std::mem::replace(&mut self.model, TranslationModel::IndexTranslate35b);
                let connection = std::mem::replace(&mut self.connection, Connection::PublicApi);
                self.connection_history.insert(previous.clone(), connection);
                self.previous_llm_model = Some(previous);
            }
            (VoiceRoute::GeminiLiveTranslate, VoiceRoute::AsrLlm) if keyboard => {
                if let Some(previous) = self.previous_llm_model.take() {
                    let restored = self
                        .connection_history
                        .get(&previous)
                        .filter(|connection| previous.connections().contains(connection))
                        .cloned()
                        .or_else(|| previous.default_connection());
                    if let Some(connection) = restored {
                        self.model = previous;
                        self.connection = connection;
                    }
                }
            }
            _ => {}
        }
        self.self_voice_route = route;
    }

    fn route_openrouter(
        &mut self,
        model: &str,
        routing: &str,
        source: CredentialSource,
        alias: Option<&str>,
    ) {
        self.openrouter_model = model.into();
        self.openrouter_provider_routing = routing.into();
        self.openrouter_selected_source = source;
        self.openrouter_selection_alias = alias.map(str::to_owned);
    }

    pub fn materialize(&mut self) {
        use CredentialSource::{Byok, Managed};
        match (&self.model, &self.connection) {
            (TranslationModel::IndexTranslate35b, _) => {
                self.connection = Connection::PublicApi;
                self.leave_openrouter();
            }
            (TranslationModel::CustomHttp, _) => self.connection = Connection::CustomHttp,
            (TranslationModel::Gemma4, Connection::Managed) => self.route_openrouter(
                OPENROUTER_GEMMA_4_26B,
                "gemma4_26b_31b_latency",
                Managed,
                Some("gemma4_26b_31b_managed"),
            ),
            (TranslationModel::Gemma4, Connection::OpenrouterKorea) => self.route_openrouter(
                OPENROUTER_GEMMA_4_31B,
                "gemma4_31b_korea",
                Byok,
                Some("gemma4_26b_31b_byok"),
            ),
            (TranslationModel::Gemma4, _) => self.route_openrouter(
                OPENROUTER_GEMMA_4_26B,
                "gemma4_26b_31b_latency",
                Byok,
                Some("gemma4_26b_31b_byok"),
            ),
            (TranslationModel::DeepseekV4Flash41, Connection::OfficialByok) => {
                self.openrouter_model = OPENROUTER_DEEPSEEK_V4_FLASH_41.into();
                self.openrouter_provider_routing = "default".into();
                self.deepseek.llm_model = "deepseek-flash".into();
            }
            (
                TranslationModel::DeepseekV4Flash41,
                Connection::Managed | Connection::ManagedChina,
            ) => self.route_openrouter(
                OPENROUTER_DEEPSEEK_V4_FLASH_41,
                "deepseek_v4_flash_41_strict",
                Managed,
                Some("deepseek_v4_flash_41_managed"),
            ),
            (TranslationModel::DeepseekV4Flash41, _) => self.route_openrouter(
                OPENROUTER_DEEPSEEK_V4_FLASH_41,
                "deepseek_v4_flash_41_strict",
                Byok,
                Some("deepseek_v4_flash_41_byok"),
            ),
            (TranslationModel::Gpt6Luna, Connection::Openrouter) => self.route_openrouter(
                OPENROUTER_GPT_6_LUNA,
                "default",
                Byok,
                Some("gpt_6_luna_byok"),
            ),
            (TranslationModel::Gpt6Luna, connection) => {
                if *connection != Connection::OfficialByok {
                    self.connection = Connection::Chatgpt;
                }
                self.leave_openrouter();
            }
            (TranslationModel::Qwen38Flash, _) => {
                self.openrouter_provider_routing = "default".into();
                self.qwen.llm_model = "qwen3.8-flash".into();
            }
            _ => self.openrouter_provider_routing = "default".into(),
        }
    }

    fn leave_openrouter(&mut self) {
        self.openrouter_selected_source = CredentialSource::None;
        self.openrouter_selection_alias = None;
        self.openrouter_provider_routing = "default".into();
    }
}

impl QwenTranslation {
    pub fn endpoint(&self, region: QwenRegion) -> &QwenEndpoint {
        match region {
            QwenRegion::Beijing => &self.beijing,
            QwenRegion::Singapore => &self.singapore,
        }
    }

    pub fn endpoint_mut(&mut self, region: QwenRegion) -> &mut QwenEndpoint {
        match region {
            QwenRegion::Beijing => &mut self.beijing,
            QwenRegion::Singapore => &mut self.singapore,
        }
    }
}

impl QwenEndpoint {
    pub fn host(&self, region: QwenRegion) -> Option<&str> {
        match (self.endpoint_mode, region) {
            (EndpointMode::LegacyShared, QwenRegion::Beijing) => Some("dashscope.aliyuncs.com"),
            (EndpointMode::LegacyShared, QwenRegion::Singapore) => {
                Some("dashscope-intl.aliyuncs.com")
            }
            (EndpointMode::WorkspaceDedicated, _) => {
                Some(self.api_host.as_str()).filter(|host| !host.is_empty())
            }
        }
    }
}

impl QwenRegion {
    pub fn verified_provider(self) -> VerifiedProvider {
        match self {
            Self::Beijing => VerifiedProvider::AlibabaBeijing,
            Self::Singapore => VerifiedProvider::AlibabaSingapore,
        }
    }
}

impl Settings {
    pub fn first_run(locale: Option<&str>, telemetry_id: String) -> Self {
        let mut settings = Self::default();
        settings.intent.ui.locale = locale.unwrap_or("en").into();
        settings.state.telemetry.anonymous_id = Some(telemetry_id);
        let translation = &mut settings.intent.translation;
        translation.model = TranslationModel::IndexTranslate35b;
        translation.connection = Connection::PublicApi;
        translation.leave_openrouter();
        translation
            .connection_history
            .insert(TranslationModel::IndexTranslate35b, Connection::PublicApi);
        settings
    }

    pub fn reset(locale: Option<&str>, telemetry_id: String) -> Self {
        let mut settings = Self::default();
        let locale = locale.unwrap_or("en");
        settings.intent.ui.locale = locale.into();
        settings.state.telemetry.anonymous_id = Some(telemetry_id);
        settings.state.main_input_hint.first_launch_completed = true;
        if locale == "zh-CN" {
            let translation = &mut settings.intent.translation;
            translation.model = TranslationModel::DeepseekV4Flash41;
            translation.connection = Connection::ManagedChina;
            translation.connection_history.insert(
                TranslationModel::DeepseekV4Flash41,
                Connection::ManagedChina,
            );
            translation.materialize();
        }
        settings
    }

    pub fn materialize_translation(&mut self) {
        self.intent.translation.materialize();
    }

    pub fn uses_direct_voice(&self, channel: Channel) -> bool {
        let route = match channel {
            Channel::Own => self.intent.translation.self_voice_route,
            Channel::Peer => self.intent.translation.peer_voice_route,
        };
        route == VoiceRoute::GeminiLiveTranslate
    }

    pub fn self_secondary_source_languages(&self) -> Vec<&'static str> {
        if self.uses_direct_voice(Channel::Own) {
            return Vec::new();
        }
        let stt = &self.intent.stt;
        secondary_source_languages(&stt.provider, &stt.cloud_free_tier_providers).collect()
    }

    pub fn effective_secondary_source_language(&self) -> &str {
        let languages = &self.intent.languages;
        let offered = self.self_secondary_source_languages();
        let usable = [
            &languages.source_language,
            &languages.secondary_source_language,
        ]
        .iter()
        .all(|code| offered.contains(&code.as_str()));
        if usable {
            &languages.secondary_source_language
        } else {
            ""
        }
    }

    pub fn set_telemetry(&mut self, enabled: bool) {
        self.intent.telemetry.enabled = enabled;
        if !enabled {
            self.state.telemetry = TelemetryState::default();
        }
        self.settle();
    }

    pub fn set_capture_target(&mut self, target: CaptureTarget) {
        let audio = &mut self.intent.desktop_audio;
        match &target {
            CaptureTarget::DefaultOutput => audio.output_device.clear(),
            CaptureTarget::NamedOutput(name) => audio.output_device.clone_from(name),
            CaptureTarget::Process(_) => {}
        }
        audio.capture_target = target;
    }

    pub fn set_qwen_api_host(&mut self, region: QwenRegion, host: &str) -> Result<bool, Invalid> {
        let host = normalize_api_host(host, region)?;
        let mode = if host.is_empty() {
            EndpointMode::LegacyShared
        } else {
            EndpointMode::WorkspaceDedicated
        };
        let endpoint = self.intent.translation.qwen.endpoint_mut(region);
        if mode == endpoint.endpoint_mode
            && (mode == EndpointMode::LegacyShared || host == endpoint.api_host)
        {
            return Ok(false);
        }
        *endpoint = QwenEndpoint {
            endpoint_mode: mode,
            api_host: host,
            revision: endpoint.revision + 1,
        };
        self.forget_verification(region.verified_provider());
        Ok(true)
    }

    pub fn forget_verification(&mut self, provider: VerifiedProvider) {
        self.state
            .provider_verification
            .set(provider, Verification::Unknown);
    }

    pub fn bind_verification(
        &mut self,
        provider: VerifiedProvider,
        evidence: Evidence,
    ) -> Result<(), Invalid> {
        let entry = Verification::checked(evidence)?;
        self.state.provider_verification.set(provider, entry);
        Ok(())
    }
}

pub(crate) fn is_supported(code: &str) -> bool {
    supported(code).is_some()
}
