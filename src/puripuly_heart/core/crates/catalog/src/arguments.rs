use puripuly_base::Channel;
use puripuly_settings::{Hand, OverlayAnchor, OverlaySize, SttProvider};
use serde_json::{Map, Value};

use crate::fields::{SettingsChanges, provider, unique};
use crate::names::{COMMANDS, QUERIES};

const MAX_TRANSCRIPT: usize = 512;
const MAX_SELECTOR: usize = 128;
const PRESET_SLOTS: std::ops::RangeInclusive<u64> = 1..=3;

const EXTRA: InvalidArguments = InvalidArguments("unknown command arguments");
const MISSING: InvalidArguments = InvalidArguments("missing command arguments");
const CHANNEL: InvalidArguments = InvalidArguments("channel must be self or peer");
const ENABLED: InvalidArguments = InvalidArguments("enabled must be a boolean");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidArguments(pub &'static str);

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Stop,
    SetCapture {
        channel: Channel,
        enabled: bool,
        accept_terms: bool,
    },
    SetVoiceInput {
        enabled: bool,
        hand: Option<Hand>,
    },
    SetTranslation {
        enabled: bool,
    },
    ProbeTranslation {
        channel: Channel,
    },
    ProbeRecognition {
        channel: Channel,
    },
    SubmitText {
        text: String,
    },
    TestAudio {
        enabled: bool,
    },
    DiagnoseAudio,
    SetAudioTarget {
        value: String,
    },
    RetryAudio,
    ApplySettings(SettingsChanges),
    SavePreset {
        slot: u8,
        configuration: Option<Map<String, Value>>,
        slot_revision: Option<u64>,
    },
    RenamePreset {
        slot: u8,
        alias: String,
        slot_revision: Option<u64>,
    },
    ApplyPreset {
        selector: Selector,
        slot_revision: Option<u64>,
    },
    InstallModels {
        backend: Backend,
        model_ids: Vec<String>,
    },
    PrepareModels {
        backend: Backend,
        verify_checksums: bool,
    },
    CancelInstall {
        backend: Backend,
    },
    CancelDownload {
        model_id: String,
    },
    DownloadModel {
        model_id: String,
        source: ModelSource,
    },
    ImportModel {
        model_id: String,
        directory: String,
    },
    DeleteModel {
        model_id: String,
    },
    RetryModels,
    PrepareGemma,
    CancelGemma,
    DiscoverGpus,
    SetSecret {
        name: String,
        value: String,
    },
    DeleteSecret {
        name: String,
    },
    VerifySecret {
        name: String,
        value: String,
    },
    LogIn(LogIn),
    LogOut {
        provider: Account,
    },
    SetOverlay {
        enabled: bool,
    },
    LockOverlay {
        locked: bool,
    },
    ResizeOverlay {
        size: OverlaySize,
    },
    ResetOverlayPosition,
    Calibrate(Calibrate),
    TestPhotoCoordinates,
    RetryOscDiscovery,
    RefreshManagedAccount,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selector {
    Slot(u8),
    Alias(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelSource {
    #[default]
    Auto,
    HuggingFace,
    ModelScope,
    HfMirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Account {
    Qq,
    Discord,
    Openrouter,
    Chatgpt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogIn {
    Qq {
        identity: String,
        credential: String,
    },
    Discord {
        open_browser: bool,
    },
    Openrouter {
        open_browser: bool,
        key_only: bool,
    },
    Chatgpt {
        open_browser: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Calibrate {
    Begin,
    Change(CalibrationChange),
    Apply,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CalibrationChange {
    Anchor(OverlayAnchor),
    OffsetX(f64),
    OffsetY(f64),
    Distance(f64),
    TextScale(f64),
    BackgroundAlpha(f64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Query {
    AccountsStatus,
    AppStatus,
    AudioDevices,
    AudioProcesses,
    AudioTarget,
    AuthStatus,
    CaptureChannels,
    PeerTranslationConsent,
    DiagnosticsHealth,
    DiagnosticsHistory(Map<String, Value>),
    GpuStatus,
    ModelsStatus,
    OscStatus,
    OverlayStatus,
    PhotoStatus { refresh: bool },
    Presets { include_configuration: bool },
    ProvidersStatus,
    SecretsPresence,
    SettingsChoices,
    CurrentSettings,
    InterpretVoice { transcript: String },
    VoiceInputStatus,
}

macro_rules! names {
    ($name:ident { $($variant:ident = $text:literal),+ $(,)? }) => {
        impl $name {
            pub fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }

            pub fn parse(text: &str) -> Option<Self> {
                match text {
                    $($text => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

names!(Backend { Cpu = "cpu", Gpu = "gpu" });
names!(ModelSource {
    Auto = "auto",
    HuggingFace = "huggingface",
    ModelScope = "modelscope",
    HfMirror = "hf-mirror",
});
names!(Account { Qq = "qq", Discord = "discord", Openrouter = "openrouter", Chatgpt = "chatgpt" });

impl Command {
    pub fn known(name: &str) -> bool {
        COMMANDS.iter().any(|command| command.name == name)
    }

    pub fn parse(name: &str, values: Map<String, Value>) -> Result<Self, InvalidArguments> {
        let given = Given(values);
        match name {
            "presets.save" => return save_preset(given),
            "presets.rename" => return rename_preset(given),
            "presets.apply" => return apply_preset(given),
            "settings.apply" => return apply_settings(given),
            "provider.apply" => return apply_provider(given),
            _ => {}
        }
        let known = COMMANDS
            .iter()
            .find(|command| command.name == name)
            .ok_or(InvalidArguments("unknown application command"))?;
        given.only(
            |name| {
                known
                    .arguments
                    .iter()
                    .any(|(argument, _)| *argument == name)
            },
            EXTRA,
        )?;
        Ok(match name {
            "app.stop" => Self::Stop,
            "capture.set" => set_capture(given)?,
            "voice_input.set" => {
                given.require(&["enabled"])?;
                let enabled = given.flag("enabled", ENABLED)?;
                let hand = match given.get("hand") {
                    None => None,
                    Some(value) => {
                        const HAND: InvalidArguments =
                            InvalidArguments("hand must be left or right");
                        Some(value.as_str().and_then(Hand::parse).ok_or(HAND)?)
                    }
                };
                Self::SetVoiceInput { enabled, hand }
            }
            "translation.set" => {
                given.require(&["enabled"])?;
                Self::SetTranslation {
                    enabled: given.flag("enabled", ENABLED)?,
                }
            }
            "translation.probe" => Self::ProbeTranslation {
                channel: match given.get("channel") {
                    None => Channel::Own,
                    Some(_) => given.channel()?,
                },
            },
            "recognition.probe" => {
                given.require(&["channel"])?;
                Self::ProbeRecognition {
                    channel: given.channel()?,
                }
            }
            "text.submit" => {
                given.require(&["text"])?;
                const TEXT: InvalidArguments = InvalidArguments("text must be a non-empty string");
                let text = given.into_text("text", TEXT)?;
                if blank(&text) {
                    return Err(TEXT);
                }
                Self::SubmitText { text }
            }
            "audio.test" => {
                given.require(&["enabled"])?;
                Self::TestAudio {
                    enabled: given.flag("enabled", ENABLED)?,
                }
            }
            "audio.diagnose" => Self::DiagnoseAudio,
            "audio.target.set" => {
                given.require(&["value"])?;
                let value = given.into_text(
                    "value",
                    InvalidArguments("audio target value must be a non-empty string"),
                )?;
                Self::SetAudioTarget { value }
            }
            "audio.retry" => Self::RetryAudio,
            "models.install" => {
                let backend = given.backend(Backend::Gpu)?;
                Self::InstallModels {
                    backend,
                    model_ids: model_ids(&given)?,
                }
            }
            "models.prepare" => Self::PrepareModels {
                backend: given.backend(Backend::Cpu)?,
                verify_checksums: given.optional_flag(
                    "verify_checksums",
                    InvalidArguments("verify_checksums must be a boolean"),
                )?,
            },
            "models.cancel" => {
                let model_id = given.model_id()?;
                let backend = given.backend(Backend::Gpu)?;
                match model_id {
                    Some(model_id) => Self::CancelDownload { model_id },
                    None => Self::CancelInstall { backend },
                }
            }
            "models.download" => {
                given.require(&["model_id"])?;
                let model_id = given.model_id()?.ok_or(MISSING)?;
                let source = match given.get("source") {
                    None => ModelSource::Auto,
                    Some(value) => value
                        .as_str()
                        .and_then(ModelSource::parse)
                        .ok_or(InvalidArguments("unsupported model source"))?,
                };
                Self::DownloadModel { model_id, source }
            }
            "models.import" => {
                given.require(&["model_id", "directory"])?;
                const DIRECTORY: InvalidArguments =
                    InvalidArguments("directory must be a non-empty string");
                let model_id = given.model_id()?.ok_or(MISSING)?;
                let directory = given.into_text("directory", DIRECTORY)?;
                if blank(&directory) {
                    return Err(DIRECTORY);
                }
                Self::ImportModel {
                    model_id,
                    directory,
                }
            }
            "models.delete" => {
                given.require(&["model_id"])?;
                Self::DeleteModel {
                    model_id: given.model_id()?.ok_or(MISSING)?,
                }
            }
            "models.retry" => match given.backend(Backend::Gpu)? {
                Backend::Gpu => Self::RetryModels,
                Backend::Cpu => {
                    return Err(InvalidArguments("only GPU activation retry is supported"));
                }
            },
            "gemma.prepare" => Self::PrepareGemma,
            "gemma.cancel" => Self::CancelGemma,
            "gpu.discover" => Self::DiscoverGpus,
            "secrets.set" => {
                let (name, value) = named_secret(given)?;
                Self::SetSecret { name, value }
            }
            "secrets.verify" => {
                let (name, value) = named_secret(given)?;
                Self::VerifySecret { name, value }
            }
            "secrets.delete" => {
                given.require(&["name"])?;
                Self::DeleteSecret {
                    name: given.into_text("name", SECRET_NAME)?,
                }
            }
            "auth.login" => {
                given.require(&["provider"])?;
                Self::LogIn(log_in(given)?)
            }
            "auth.logout" => {
                given.require(&["provider"])?;
                Self::LogOut {
                    provider: given.account()?,
                }
            }
            "overlay.set" => {
                given.require(&["enabled"])?;
                Self::SetOverlay {
                    enabled: given.flag("enabled", ENABLED)?,
                }
            }
            "overlay.lock" => {
                given.require(&["locked"])?;
                let locked = given.flag("locked", InvalidArguments("locked must be a boolean"))?;
                Self::LockOverlay { locked }
            }
            "overlay.size" => {
                given.require(&["preset"])?;
                match given.text("preset").map(OverlaySize::from) {
                    None | Some(OverlaySize::Other(_)) => {
                        return Err(InvalidArguments("unsupported overlay size preset"));
                    }
                    Some(size) => Self::ResizeOverlay { size },
                }
            }
            "overlay.position.reset" => Self::ResetOverlayPosition,
            "overlay.calibrate" => {
                given.require(&["action"])?;
                Self::Calibrate(calibrate(&given)?)
            }
            "photo.test_coordinates" => Self::TestPhotoCoordinates,
            "osc.discovery.retry" => Self::RetryOscDiscovery,
            "accounts.managed.refresh" => Self::RefreshManagedAccount,
            _ => return Err(InvalidArguments("unknown application command")),
        })
    }
}

impl Query {
    pub fn parse(name: &str, values: Map<String, Value>) -> Result<Self, InvalidArguments> {
        const TRANSCRIPT: InvalidArguments =
            InvalidArguments("expected one short finalized transcript");
        if !QUERIES.contains(&name) {
            return Err(InvalidArguments("unknown application query"));
        }
        let given = Given(values);
        match name {
            "voice_input.interpret" => {
                given.only(|name| name == "transcript", TRANSCRIPT)?;
                let transcript = given.into_text("transcript", TRANSCRIPT)?;
                if blank(&transcript) || transcript.chars().count() > MAX_TRANSCRIPT {
                    return Err(TRANSCRIPT);
                }
                return Ok(Self::InterpretVoice { transcript });
            }
            "diagnostics.history" => return Ok(Self::DiagnosticsHistory(given.0)),
            "diagnostics.health" => {
                given.none("diagnostic health does not accept arguments")?;
                return Ok(Self::DiagnosticsHealth);
            }
            "presets.inspect" => {
                const INSPECT: InvalidArguments =
                    InvalidArguments("preset inspection accepts only include_configuration");
                given.only(|name| name == "include_configuration", INSPECT)?;
                let include_configuration =
                    given.optional_flag("include_configuration", INSPECT)?;
                return Ok(Self::Presets {
                    include_configuration,
                });
            }
            "photo.status" => {
                const PHOTO: InvalidArguments =
                    InvalidArguments("photo status accepts only a boolean refresh");
                given.only(|name| name == "refresh", PHOTO)?;
                return Ok(Self::PhotoStatus {
                    refresh: given.optional_flag("refresh", PHOTO)?,
                });
            }
            _ => given.none("query does not accept arguments")?,
        }
        Ok(match name {
            "accounts.status" => Self::AccountsStatus,
            "app.status" => Self::AppStatus,
            "audio.devices" => Self::AudioDevices,
            "audio.processes" => Self::AudioProcesses,
            "audio.target" => Self::AudioTarget,
            "auth.status" => Self::AuthStatus,
            "capture.channels" => Self::CaptureChannels,
            "consent.peer_translation" => Self::PeerTranslationConsent,
            "gpu.status" => Self::GpuStatus,
            "models.status" => Self::ModelsStatus,
            "osc.status" => Self::OscStatus,
            "overlay.status" => Self::OverlayStatus,
            "providers.status" => Self::ProvidersStatus,
            "secrets.presence" => Self::SecretsPresence,
            "settings.choices" => Self::SettingsChoices,
            "settings.current" => Self::CurrentSettings,
            "voice_input.status" => Self::VoiceInputStatus,
            _ => return Err(InvalidArguments("unknown application query")),
        })
    }
}

const SECRET_NAME: InvalidArguments = InvalidArguments("secret name must be a non-empty string");

struct Given(Map<String, Value>);

impl Given {
    fn get(&self, name: &str) -> Option<&Value> {
        self.0.get(name)
    }

    fn text(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(Value::as_str)
    }

    fn into_text(
        mut self,
        name: &str,
        error: InvalidArguments,
    ) -> Result<String, InvalidArguments> {
        self.take_text(name, error)
    }

    fn take_text(
        &mut self,
        name: &str,
        error: InvalidArguments,
    ) -> Result<String, InvalidArguments> {
        match self.0.swap_remove(name) {
            Some(Value::String(text)) if !text.is_empty() => Ok(text),
            _ => Err(error),
        }
    }

    fn only(
        &self,
        known: impl Fn(&str) -> bool,
        error: InvalidArguments,
    ) -> Result<(), InvalidArguments> {
        if self.0.keys().all(|name| known(name)) {
            Ok(())
        } else {
            Err(error)
        }
    }

    fn none(&self, error: &'static str) -> Result<(), InvalidArguments> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(InvalidArguments(error))
        }
    }

    fn require(&self, names: &[&str]) -> Result<(), InvalidArguments> {
        if names.iter().all(|name| self.0.contains_key(*name)) {
            Ok(())
        } else {
            Err(MISSING)
        }
    }

    fn flag(&self, name: &str, error: InvalidArguments) -> Result<bool, InvalidArguments> {
        self.get(name).and_then(Value::as_bool).ok_or(error)
    }

    fn optional_flag(&self, name: &str, error: InvalidArguments) -> Result<bool, InvalidArguments> {
        self.get(name)
            .map_or(Some(false), Value::as_bool)
            .ok_or(error)
    }

    fn channel(&self) -> Result<Channel, InvalidArguments> {
        match self.text("channel") {
            Some("self") => Ok(Channel::Own),
            Some("peer") => Ok(Channel::Peer),
            _ => Err(CHANNEL),
        }
    }

    fn backend(&self, default: Backend) -> Result<Backend, InvalidArguments> {
        self.get("backend")
            .map_or(Some(default), |value| {
                value.as_str().and_then(Backend::parse)
            })
            .ok_or(InvalidArguments("unsupported model backend"))
    }

    fn model_id(&self) -> Result<Option<String>, InvalidArguments> {
        match self.get("model_id") {
            None => Ok(None),
            Some(Value::String(id)) if !id.is_empty() => Ok(Some(id.clone())),
            Some(_) => Err(InvalidArguments("model_id must be a non-empty string")),
        }
    }

    fn account(&self) -> Result<Account, InvalidArguments> {
        self.text("provider")
            .and_then(Account::parse)
            .ok_or(InvalidArguments("unsupported account provider"))
    }

    fn slot(&self, name: &str) -> Option<u8> {
        self.get(name)
            .and_then(Value::as_u64)
            .filter(|slot| PRESET_SLOTS.contains(slot))
            .map(|slot| slot as u8)
    }

    fn slot_revision(&self, error: InvalidArguments) -> Result<Option<u64>, InvalidArguments> {
        self.get("slot_revision")
            .map(|value| value.as_u64().ok_or(error))
            .transpose()
    }
}

pub(crate) fn blank(text: &str) -> bool {
    text.chars()
        .all(|character| character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}'))
}

fn save_preset(mut given: Given) -> Result<Command, InvalidArguments> {
    const SAVE: InvalidArguments = InvalidArguments("preset save requires a slot number");
    given.only(
        |name| matches!(name, "slot" | "configuration" | "slot_revision"),
        SAVE,
    )?;
    let slot = given.slot("slot").ok_or(SAVE)?;
    let slot_revision = given.slot_revision(SAVE)?;
    let configuration = match given.0.swap_remove("configuration") {
        None => None,
        Some(Value::Object(configuration)) => Some(configuration),
        Some(_) => return Err(SAVE),
    };
    Ok(Command::SavePreset {
        slot,
        configuration,
        slot_revision,
    })
}

fn rename_preset(mut given: Given) -> Result<Command, InvalidArguments> {
    const RENAME: InvalidArguments =
        InvalidArguments("preset rename requires a slot number and alias");
    given.only(
        |name| matches!(name, "slot" | "alias" | "slot_revision"),
        RENAME,
    )?;
    let slot = given.slot("slot").ok_or(RENAME)?;
    let slot_revision = given.slot_revision(RENAME)?;
    match given.0.swap_remove("alias") {
        Some(Value::String(alias)) => Ok(Command::RenamePreset {
            slot,
            alias,
            slot_revision,
        }),
        _ => Err(RENAME),
    }
}

fn apply_preset(given: Given) -> Result<Command, InvalidArguments> {
    const APPLY: InvalidArguments =
        InvalidArguments("preset apply requires a slot number or exact alias");
    given.only(|name| matches!(name, "selector" | "slot_revision"), APPLY)?;
    let selector = match given.text("selector") {
        Some(alias) if (1..=MAX_SELECTOR).contains(&alias.chars().count()) => {
            Selector::Alias(alias.to_owned())
        }
        Some(_) => return Err(APPLY),
        None => Selector::Slot(given.slot("selector").ok_or(APPLY)?),
    };
    Ok(Command::ApplyPreset {
        selector,
        slot_revision: given.slot_revision(APPLY)?,
    })
}

fn apply_settings(Given(mut values): Given) -> Result<Command, InvalidArguments> {
    let changes = match values.swap_remove("changes") {
        None if values.is_empty() => {
            return Err(InvalidArguments("settings.apply requires changes"));
        }
        None => values,
        Some(_) if !values.is_empty() => {
            return Err(InvalidArguments(
                "settings changes cannot be mixed with direct fields",
            ));
        }
        Some(Value::Object(changes)) if !changes.is_empty() => changes,
        Some(_) => {
            return Err(InvalidArguments(
                "settings.apply requires a nonempty changes object",
            ));
        }
    };
    SettingsChanges::parse(changes).map(Command::ApplySettings)
}

fn apply_provider(given: Given) -> Result<Command, InvalidArguments> {
    let chosen = |name: &str| -> Result<Option<SttProvider>, InvalidArguments> {
        const PROVIDER: InvalidArguments = InvalidArguments("unsupported STT provider");
        given
            .get(name)
            .map(|value| {
                value
                    .as_str()
                    .and_then(|text| provider(text).ok())
                    .ok_or(PROVIDER)
            })
            .transpose()
    };
    let (own, peer) = if let Some(channel) = given.get("channel") {
        if given.0.len() != 2 || given.get("provider").is_none() {
            return Err(InvalidArguments(
                "channel provider selection requires channel and provider only",
            ));
        }
        let (own, peer) = match channel.as_str() {
            Some("self") => (true, false),
            Some("peer") => (false, true),
            Some("both") => (true, true),
            _ => return Err(InvalidArguments("invalid provider channel")),
        };
        let provider = chosen("provider")?;
        (provider.clone().filter(|_| own), provider.filter(|_| peer))
    } else {
        const VALUES: InvalidArguments =
            InvalidArguments("provider.apply requires self and/or peer provider values");
        given.only(|name| matches!(name, "self" | "peer"), VALUES)?;
        if given.0.is_empty() {
            return Err(VALUES);
        }
        (chosen("self")?, chosen("peer")?)
    };
    Ok(Command::ApplySettings(SettingsChanges::providers(
        own.as_ref(),
        peer.as_ref(),
    )))
}

fn set_capture(given: Given) -> Result<Command, InvalidArguments> {
    given.require(&["channel", "enabled"])?;
    let channel = given.channel()?;
    let enabled = given.flag("enabled", ENABLED)?;
    let accept_terms = given.optional_flag(
        "accept_terms",
        InvalidArguments("accept_terms must be a boolean"),
    )?;
    if accept_terms && !(channel == Channel::Peer && enabled) {
        return Err(InvalidArguments(
            "accept_terms is only valid when enabling peer capture",
        ));
    }
    Ok(Command::SetCapture {
        channel,
        enabled,
        accept_terms,
    })
}

fn model_ids(given: &Given) -> Result<Vec<String>, InvalidArguments> {
    const IDS: InvalidArguments =
        InvalidArguments("model_ids must be a list of unique non-empty strings");
    let Some(value) = given.get("model_ids") else {
        return Ok(Vec::new());
    };
    let ids: Vec<&str> = value
        .as_array()
        .and_then(|ids| ids.iter().map(Value::as_str).collect())
        .ok_or(IDS)?;
    if ids.iter().any(|id| id.is_empty()) || !unique(&ids) {
        return Err(IDS);
    }
    Ok(ids.into_iter().map(str::to_owned).collect())
}

fn named_secret(mut given: Given) -> Result<(String, String), InvalidArguments> {
    given.require(&["name", "value"])?;
    let name = given.take_text("name", SECRET_NAME)?;
    let value = given.take_text(
        "value",
        InvalidArguments("secret value must be a non-empty string"),
    )?;
    Ok((name, value))
}

fn log_in(mut given: Given) -> Result<LogIn, InvalidArguments> {
    let provider = given.account()?;
    let open_browser = given.optional_flag(
        "open_browser",
        InvalidArguments("open_browser must be a boolean"),
    )?;
    if provider == Account::Qq {
        const IDENTITY: InvalidArguments =
            InvalidArguments("QQ identity and credential are required");
        given.only(
            |name| {
                matches!(
                    name,
                    "provider" | "qq_identity" | "credential" | "open_browser"
                )
            },
            InvalidArguments("QQ login has unsupported arguments"),
        )?;
        let identity = given.take_text("qq_identity", IDENTITY)?;
        let credential = given.take_text("credential", IDENTITY)?;
        if open_browser {
            return Err(InvalidArguments(
                "QQ login does not support browser opening",
            ));
        }
        return Ok(LogIn::Qq {
            identity,
            credential,
        });
    }
    let key_only =
        given.optional_flag("key_only", InvalidArguments("key_only must be a boolean"))?;
    let openrouter = provider == Account::Openrouter;
    given.only(
        |name| matches!(name, "provider" | "open_browser") || (openrouter && name == "key_only"),
        InvalidArguments("OAuth login has unsupported arguments"),
    )?;
    Ok(match provider {
        Account::Openrouter => LogIn::Openrouter {
            open_browser,
            key_only,
        },
        Account::Discord => LogIn::Discord { open_browser },
        _ => LogIn::Chatgpt { open_browser },
    })
}

fn calibrate(given: &Given) -> Result<Calibrate, InvalidArguments> {
    let action = match given.text("action") {
        Some("begin") => Calibrate::Begin,
        Some("apply") => Calibrate::Apply,
        Some("cancel") => Calibrate::Cancel,
        Some("change") => return calibration_change(given).map(Calibrate::Change),
        _ => return Err(InvalidArguments("unsupported overlay calibration action")),
    };
    given.only(
        |name| name == "action",
        InvalidArguments("calibration field and value only apply to change"),
    )?;
    Ok(action)
}

fn calibration_change(given: &Given) -> Result<CalibrationChange, InvalidArguments> {
    let (Some(field), Some(value)) = (given.get("field"), given.get("value")) else {
        return Err(InvalidArguments(
            "calibration change requires field and value only",
        ));
    };
    let field = field
        .as_str()
        .ok_or(InvalidArguments("calibration field must be a string"))?;
    if field == "anchor" {
        return value
            .as_str()
            .and_then(OverlayAnchor::parse)
            .map(CalibrationChange::Anchor)
            .ok_or(InvalidArguments("unsupported calibration anchor"));
    }
    let change = match field {
        "offset_x" => CalibrationChange::OffsetX,
        "offset_y" => CalibrationChange::OffsetY,
        "distance" => CalibrationChange::Distance,
        "text_scale" => CalibrationChange::TextScale,
        "background_alpha" => CalibrationChange::BackgroundAlpha,
        _ => return Err(InvalidArguments("unsupported calibration field")),
    };
    let value = value.as_f64().ok_or(InvalidArguments(
        "calibration value must be a finite number",
    ))?;
    match field {
        "distance" if value <= 0.0 => Err(InvalidArguments("distance must be greater than zero")),
        "text_scale" if value <= 0.0 => {
            Err(InvalidArguments("text_scale must be greater than zero"))
        }
        "background_alpha" if !(0.0..=1.0).contains(&value) => Err(InvalidArguments(
            "background_alpha must be between zero and one",
        )),
        _ => Ok(change(value)),
    }
}
