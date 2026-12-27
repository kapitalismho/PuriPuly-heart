use std::hash::{Hash, Hasher};
use std::sync::Arc;

use puripuly_base::speech::LanguageRun;
use puripuly_base::{Channel, Failure, FailureCategory, Seen, TurnId};
use puripuly_messages::renderer::{Calibration, ReadingSpan};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Target {
    #[default]
    SteamVr,
    Desktop,
}

impl Target {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SteamVr => "steamvr",
            Self::Desktop => "desktop",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WindowSize {
    Tiny,
    XSmall,
    Small,
    #[default]
    Medium,
    Large,
    XLarge,
}

impl WindowSize {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "tiny" => Self::Tiny,
            "xsmall" => Self::XSmall,
            "small" => Self::Small,
            "medium" => Self::Medium,
            "large" => Self::Large,
            "xlarge" => Self::XLarge,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::XSmall => "xsmall",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
            Self::XLarge => "xlarge",
        }
    }

    pub fn pixels(self) -> (f64, f64) {
        match self {
            Self::Tiny => (640.0, 160.0),
            Self::XSmall => (960.0, 240.0),
            Self::Small => (1152.0, 288.0),
            Self::Medium => (1344.0, 336.0),
            Self::Large => (1600.0, 400.0),
            Self::XLarge => (1792.0, 448.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CalibrationEdit {
    Begin,
    Anchor(String),
    OffsetX(f64),
    OffsetY(f64),
    Distance(f64),
    TextScale(f64),
    BackgroundAlpha(f64),
    Apply,
    Cancel,
}

impl CalibrationEdit {
    pub fn valid(&self) -> bool {
        match self {
            Self::Begin | Self::Apply | Self::Cancel => true,
            Self::Anchor(anchor) => ["head_locked", "spatial_locked"].contains(&anchor.as_str()),
            Self::OffsetX(value) | Self::OffsetY(value) => value.is_finite(),
            Self::Distance(value) | Self::TextScale(value) => value.is_finite() && *value > 0.0,
            Self::BackgroundAlpha(value) => (0.0..=1.0).contains(value),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub target: Target,
    pub compatibility: bool,
    pub calibration: Calibration,
    pub content: Content,
    pub window: Window,
    pub locale: Arc<str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub show_translation: bool,
    pub show_peer_original: bool,
    pub translating: bool,
}

impl Default for Content {
    fn default() -> Self {
        Self {
            show_translation: true,
            show_peer_original: true,
            translating: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TextScale(pub f64);

impl PartialEq for TextScale {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for TextScale {}

impl Hash for TextScale {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub position: Option<Position>,
    pub size: WindowSize,
    pub background_alpha: f64,
    pub swap_languages: bool,
}

impl Default for Window {
    fn default() -> Self {
        Self {
            position: None,
            size: WindowSize::Medium,
            background_alpha: 0.6,
            swap_languages: false,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            target: Target::SteamVr,
            compatibility: false,
            calibration: Calibration::default(),
            content: Content::default(),
            window: Window::default(),
            locale: "en".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lifecycle {
    #[default]
    Off,
    Starting,
    Recovering,
    Connected,
    Stopping,
    Failed,
}

impl Lifecycle {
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

macro_rules! causes {
    ($($name:ident = $code:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Cause { $($name),* }

        impl Cause {
            pub const ALL: &[Self] = &[$(Self::$name),*];

            pub fn parse(code: &str) -> Self {
                match code {
                    $($code => Self::$name,)*
                    _ => Self::Unknown,
                }
            }

            pub fn as_str(self) -> &'static str {
                match self { $(Self::$name => $code),* }
            }
        }
    };
}

causes! {
    MissingExecutable = "missing_executable",
    SpawnFailed = "spawn_failed",
    ManifestInvalid = "manifest_invalid",
    ContractMismatch = "contract_mismatch",
    StartupTimeout = "startup_timeout",
    StaleOverlayBuild = "stale_overlay_build",
    VendoredOpenVrMissing = "vendored_openvr_dll_missing",
    PackagedOpenVrMissing = "packaged_openvr_dll_missing",
    OpenVrHashMismatch = "openvr_dll_hash_mismatch",
    SteamVrNotInstalled = "steamvr_not_installed",
    SteamVrNotRunning = "steamvr_not_running",
    HmdNotFound = "hmd_not_found",
    OpenVrInitFailed = "openvr_init_failed",
    RendererInitFailed = "renderer_init_failed",
    RenderFailed = "render_failed",
    OpenVrFailed = "openvr_failed",
    GpuReadinessLate = "gpu_readiness_late",
    GpuReadinessCancelled = "gpu_readiness_cancelled",
    GpuQueryFailed = "gpu_query_failed",
    GpuStalled = "gpu_stalled",
    WindowConfigurationFailed = "window_configuration_failed",
    NativeAcceptanceTimeout = "native_acceptance_timeout",
    TerminationUnconfirmed = "termination_unconfirmed",
    WindowRevealLost = "window_reveal_lost",
    RuntimeCrashed = "runtime_crashed",
    Unknown = "unknown",
}

impl Cause {
    pub fn category(self) -> FailureCategory {
        match self {
            Self::MissingExecutable
            | Self::ManifestInvalid
            | Self::ContractMismatch
            | Self::StaleOverlayBuild
            | Self::VendoredOpenVrMissing
            | Self::PackagedOpenVrMissing
            | Self::OpenVrHashMismatch => FailureCategory::Configuration,
            Self::StartupTimeout | Self::NativeAcceptanceTimeout => FailureCategory::Timeout,
            Self::SteamVrNotInstalled | Self::SteamVrNotRunning | Self::HmdNotFound => {
                FailureCategory::Unavailable
            }
            Self::Unknown => FailureCategory::Unknown,
            _ => FailureCategory::Internal,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub wanted: bool,
    pub attempting: Option<Target>,
    pub effective: Option<Target>,
    pub compatibility: Option<bool>,
    pub lifecycle: Lifecycle,
    pub cause: Option<Cause>,
    pub failure: Option<Arc<Failure>>,
    pub restarting: bool,
    pub fallback: Option<Cause>,
    pub locked: bool,
    pub draft: Option<Calibration>,
}

impl Status {
    pub fn settled(&self) -> bool {
        !matches!(
            self.lifecycle,
            Lifecycle::Starting | Lifecycle::Recovering | Lifecycle::Stopping
        )
    }

    pub fn running(&self) -> bool {
        !matches!(self.lifecycle, Lifecycle::Off | Lifecycle::Failed)
    }

    pub fn recovering(&self) -> Option<Cause> {
        (self.lifecycle == Lifecycle::Recovering).then_some(Cause::WindowRevealLost)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    WindowMoved(Option<Position>),
    Calibrated(Calibration),
    Seen(TurnId, Seen),
    Drawn(TurnId, Channel),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Line {
    Source,
    Translation,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GuideRequest {
    pub turn: TurnId,
    pub line: Line,
    pub text: Arc<str>,
    pub language: Arc<str>,
    pub heard: Arc<[LanguageRun]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Guide {
    None,
    Pending,
    Ready(Arc<[ReadingSpan]>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cause_has_a_text() {
        let texts = include_str!("../../../../data/i18n/en.json");
        let texts: serde_json::Value = serde_json::from_str(texts).unwrap();
        for cause in Cause::ALL {
            let key = format!("settings.overlay.failure.{}", cause.as_str());
            assert!(texts[&key].is_string(), "{key}");
        }
    }
}
