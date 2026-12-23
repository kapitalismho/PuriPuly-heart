use puripuly_messages::{
    ChatGptAccount, DirectLinkMode, ExtensionProblem, ReceiveRoute, SignIn, SoundDevice, VoicePhase,
};
use puripuly_settings::{OscMode, OverlayTarget};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Starting {
    pub talk: bool,
    pub listen: bool,
    pub translation: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TalkStatus {
    pub wanted: bool,
    pub active: bool,
    pub tried: bool,
    pub failure: Option<String>,
    pub phase: TalkPhase,
    pub device: Option<SoundDevice>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TalkPhase {
    #[default]
    Settled,
    Stopping,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenStatus {
    pub wanted: bool,
    pub active: bool,
    pub starting: bool,
    pub warning: Option<String>,
    pub device: Option<SoundDevice>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TranslationStatus {
    pub on: bool,
    pub starting: bool,
    pub needs_key: bool,
    pub ready: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CaptionsLifecycle {
    #[default]
    Off,
    Starting,
    Recovering,
    Connected,
    Stopping,
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaptionsStatus {
    pub wanted: bool,
    pub lifecycle: CaptionsLifecycle,
    pub failure: Option<String>,
    pub activation_pending: bool,
    pub running: bool,
    pub presented: bool,
    pub target: Option<OverlayTarget>,
    pub desktop_visible: bool,
    pub locked: bool,
    pub fell_back_to_desktop: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DashboardStatus {
    pub starting: Starting,
    pub talk: TalkStatus,
    pub listen: ListenStatus,
    pub translation: TranslationStatus,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NoticeStatus {
    pub managed_auth_pending: bool,
    pub recognition: Option<RecognitionNotice>,
    pub gpu: Option<GpuNotice>,
    pub gemma: Option<GemmaNotice>,
    pub vrchat_osc_disabled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecognitionNotice {
    OwnLoading,
    PeerLoading,
    StartFailed,
    Missing { model: String },
    Invalid { model: String },
    Downloading { model: String, percent: Option<u8> },
    DownloadFailed { model: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuNotice {
    pub status: GpuNoticeStatus,
    pub action: Option<GpuNoticeAction>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuNoticeStatus {
    DiscoveryFailed,
    Unsupported,
    UnavailableDevice,
    NotInstalled,
    Invalid,
    Installing { percent: u8 },
    CudaPreparation { percent: u8 },
    InstallFailed,
    ActivationFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuNoticeAction {
    Install,
    Repair,
    Reinstall,
    Rediscover,
    Restart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaNotice {
    Checking,
    Downloading { percent: u8 },
    DownloadingRuntime { percent: u8 },
    Preparing,
    Failed(GemmaFailure),
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmaFailure {
    RuntimeFiles,
    GpuOnly,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AccountsStatus {
    pub chatgpt: ChatGptAccount,
    pub managed: ManagedStatus,
    pub sign_in: Option<SignIn>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManagedStatus {
    pub provider: Option<String>,
    pub available: bool,
    pub selected: bool,
    pub key_present: bool,
    pub in_progress: bool,
    pub trial: Option<String>,
    pub remaining_visible: bool,
    pub remaining_percent: Option<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhotoStatus {
    pub route: Option<String>,
    pub remaining: Option<i64>,
    pub allowance: Option<i64>,
    pub helium_remaining: Option<i64>,
    pub coordinates: Option<String>,
    pub testing: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtensionsStatus {
    pub directory: String,
    pub problems: Vec<ExtensionProblem>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OscStatus {
    pub availability: OscAvailability,
    pub effective_mode: OscMode,
    pub send_port: Option<u16>,
    pub receive_port: Option<u16>,
    pub discovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OscAvailability {
    Closed,
    Off,
    ReceiverUnavailable,
    SenderUnavailable,
    Starting,
    Available,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceStatus {
    pub available: bool,
    pub capture_available: bool,
    pub ready: bool,
    pub phase: VoicePhase,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkStatus {
    pub available: bool,
    pub active: bool,
    pub mode: DirectLinkMode,
    pub receive_route: ReceiveRoute,
    pub outgoing_ready: bool,
    pub notice_accepted: bool,
    pub participants: Vec<LinkParticipant>,
    pub fallback_reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkParticipant {
    pub number: u32,
    pub name: Option<String>,
    pub presence: LinkPresence,
    pub palette_index: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkPresence {
    Absent,
    Preparing,
    Connected,
}

impl CaptionsLifecycle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Starting => "starting",
            Self::Recovering => "recovering",
            Self::Connected => "connected",
            Self::Stopping => "stopping",
            Self::Failed => "failed",
        }
    }
}

impl OscAvailability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Off => "off",
            Self::ReceiverUnavailable => "receiver_unavailable",
            Self::SenderUnavailable => "sender_unavailable",
            Self::Starting => "starting",
            Self::Available => "available",
        }
    }
}

impl GpuNoticeAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Install => "install",
            Self::Repair => "repair",
            Self::Reinstall => "reinstall",
            Self::Rediscover => "rediscover",
            Self::Restart => "restart",
        }
    }
}

impl LinkStatus {
    pub fn unavailable() -> Self {
        Self {
            available: false,
            active: false,
            mode: DirectLinkMode::Off,
            receive_route: ReceiveRoute::Off,
            outgoing_ready: false,
            notice_accepted: false,
            participants: Vec::new(),
            fallback_reason: None,
        }
    }
}
