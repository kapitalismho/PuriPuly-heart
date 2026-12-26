use puripuly_messages::photo::{PhotoStart, PHOTO_CONTRACT};
use std::path::PathBuf;
use thiserror::Error;

use super::calibration::WristCalibration;
use super::interaction::InteractionConfig;

pub use puripuly_messages::photo::PhotoBackend;

#[derive(Clone)]
pub struct PhotoSetup {
    pub backend: PhotoBackend,
    pub image: PhotoImageConfig,
    pub interaction: InteractionConfig,
}

impl TryFrom<PhotoStart> for PhotoSetup {
    type Error = PhotoError;

    fn try_from(start: PhotoStart) -> Result<Self, PhotoError> {
        if start.contract != PHOTO_CONTRACT {
            return Err(PhotoError::Start);
        }
        let wrist_calibration = start
            .wrist_calibration
            .and_then(|saved| serde_json::from_value::<WristCalibration>(saved).ok())
            .filter(WristCalibration::valid);
        Ok(Self {
            backend: start.backend,
            image: PhotoImageConfig {
                model_path: Some(start.model),
                runtime_path: Some(start.runtime),
                debug_controls: start.export_directory.is_some(),
                export_dir: start.export_directory,
                ..Default::default()
            },
            interaction: InteractionConfig {
                wrist_calibration,
                ..Default::default()
            },
        })
    }
}

#[derive(Debug, Clone)]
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
                .ok_or(PhotoError::Start)
        })
    }

    pub fn validate(&self) -> Result<(), PhotoError> {
        if self.max_size.iter().any(|size| *size == 0 || *size > 16384) {
            return Err(PhotoError::Start);
        }
        Ok(())
    }
}
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PhotoError {
    #[error("photo start invalid")]
    Start,
    #[error("photo pipe failed")]
    Pipe,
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
            Self::Start => "manifest_invalid",
            Self::Pipe => "bridge_failed",
            Self::Protocol => "protocol_invalid",
            Self::OpenVr => "openvr_unavailable",
            Self::Graphics => "graphics_failed",
            Self::Image => "image_processing_failed",
        }
    }
}
