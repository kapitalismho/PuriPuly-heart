use puripuly_messages::photo::{PhotoStart, PHOTO_CONTRACT};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::path::PathBuf;
use thiserror::Error;

use super::calibration::WristCalibration;
use super::interaction::TemporaryInteractionConfig;

pub const PHOTO_PROTOCOL_VERSION: u32 = 4;

pub use puripuly_messages::photo::PhotoBackend;

#[derive(Clone)]
pub struct PhotoSetup {
    pub instance_id: String,
    pub generation: u64,
    pub backend: PhotoBackend,
    pub image: PhotoImageConfig,
    pub interaction: TemporaryInteractionConfig,
}

impl PhotoSetup {
    pub fn validate(&self) -> Result<(), PhotoError> {
        self.image.validate()?;
        self.interaction.validate()?;
        let debug = &self.interaction;
        if !self.image.debug_controls
            && (debug.debug_grab_volume
                || debug.debug_case_label.is_some()
                || debug.debug_calibrate_wrist)
            || debug.debug_calibrate_wrist && self.backend != PhotoBackend::Openvr
        {
            return Err(PhotoError::Manifest);
        }
        Ok(())
    }
}

impl TryFrom<PhotoStart> for PhotoSetup {
    type Error = PhotoError;

    fn try_from(start: PhotoStart) -> Result<Self, PhotoError> {
        if start.contract != PHOTO_CONTRACT {
            return Err(PhotoError::Manifest);
        }
        let wrist_calibration = start
            .wrist_calibration
            .and_then(|saved| serde_json::from_value::<WristCalibration>(saved).ok())
            .filter(WristCalibration::valid);
        let setup = Self {
            instance_id: std::process::id().to_string(),
            generation: 1,
            backend: start.backend,
            image: PhotoImageConfig {
                model_path: Some(start.model),
                runtime_path: Some(start.runtime),
                debug_controls: start.export_directory.is_some(),
                export_dir: start.export_directory,
                ..Default::default()
            },
            interaction: TemporaryInteractionConfig {
                wrist_calibration,
                ..Default::default()
            },
        };
        setup.validate()?;
        Ok(setup)
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoManifest {
    pub protocol_version: u32,
    pub role: String,
    pub bridge_url: String,
    pub session_token: String,
    pub instance_id: String,
    pub generation: u64,
    pub backend: PhotoBackend,
    #[serde(default)]
    pub image: PhotoImageConfig,
    #[serde(default)]
    pub interaction: TemporaryInteractionConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhotoImageConfig {
    pub model_path: Option<PathBuf>,
    pub runtime_path: Option<PathBuf>,
    pub max_size: [u32; 2],
    pub export_dir: Option<PathBuf>,
    pub debug_controls: bool,
}

impl Default for PhotoImageConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            runtime_path: None,
            max_size: [1920, 1080],
            export_dir: None,
            debug_controls: false,
        }
    }
}

impl PhotoImageConfig {
    pub fn model_path(&self) -> Result<PathBuf, PhotoError> {
        self.model_path.clone().map(Ok).unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|path| {
                    path.parent()
                        .map(|path| path.join("assets/photo/mbnv4_text_seg.onnx"))
                })
                .ok_or(PhotoError::Manifest)
        })
    }

    pub fn validate(&self) -> Result<(), PhotoError> {
        if self.max_size.iter().any(|size| *size == 0 || *size > 16384) {
            return Err(PhotoError::Manifest);
        }
        Ok(())
    }
}
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PhotoError {
    #[error("photo manifest invalid")]
    Manifest,
    #[error("photo bridge failed")]
    Bridge,
    #[error("photo authentication rejected")]
    Authentication,
    #[error("photo protocol invalid")]
    Protocol,
    #[error("photo OpenVR unavailable")]
    OpenVr,
    #[error("photo graphics failed")]
    Graphics,
    #[error("photo image processing failed")]
    Image,
}

impl PhotoError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Manifest => "manifest_invalid",
            Self::Bridge => "bridge_failed",
            Self::Authentication => "authentication_rejected",
            Self::Protocol => "protocol_invalid",
            Self::OpenVr => "openvr_unavailable",
            Self::Graphics => "graphics_failed",
            Self::Image => "image_processing_failed",
        }
    }
}

impl PhotoManifest {
    pub fn load(path: &Path) -> Result<Self, PhotoError> {
        let bytes = std::fs::read(path).map_err(|_| PhotoError::Manifest)?;
        let manifest: Self = serde_json::from_slice(&bytes).map_err(|_| PhotoError::Manifest)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), PhotoError> {
        let address = self
            .bridge_url
            .strip_prefix("ws://127.0.0.1:")
            .ok_or(PhotoError::Manifest)?;
        let port = address.strip_suffix('/').unwrap_or(address);
        if self.protocol_version != PHOTO_PROTOCOL_VERSION
            || self.role != "photo"
            || port.parse::<u16>().ok().filter(|port| *port != 0).is_none()
            || self.session_token.is_empty()
            || self.session_token.len() > 4096
            || !valid_instance_id(&self.instance_id)
            || self.generation == 0
        {
            return Err(PhotoError::Manifest);
        }
        self.setup().validate()
    }

    pub fn setup(&self) -> PhotoSetup {
        PhotoSetup {
            instance_id: self.instance_id.clone(),
            generation: self.generation,
            backend: self.backend,
            image: self.image.clone(),
            interaction: self.interaction.clone(),
        }
    }
}

fn valid_instance_id(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
}
