use serde::Serialize;
use std::path::Path;
use std::time::{Duration, Instant};
use transcribe_cpp::{
    backend_available, devices, init_backends, init_backends_default, init_backends_with, Backend,
    BackendMask, CancelToken, Device, DeviceType, Error,
    Feature, Itn, Model, ModelOptions, RunOptions, Session, SessionOptions, TimestampKind, TranscriptStyle,
};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct VulkanDevice {
    pub device_id: String,
    pub registry_index: usize,
    pub name: String,
    pub description: String,
    pub device_type: String,
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActivationResult {
    pub device: VulkanDevice,
    pub model_arch: String,
    pub backend: String,
    pub model_load_seconds: f64,
    pub warmup_seconds: f64,
}

#[derive(Debug)]
pub struct TranscriptionResult {
    pub text: String,
    pub detected_language: Option<String>,
    pub audio_seconds: f64,
    pub decode_seconds: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct NativeCause {
    pub native_reason: &'static str,
    pub native_status: i32,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("unsupported_capability")]
    UnsupportedCapability,
    #[error("device_unavailable")]
    DeviceUnavailable,
    #[error("model_missing")]
    ModelMissing,
    #[error("model_invalid")]
    ModelInvalid,
    #[error("strict_vulkan_rejected")]
    StrictVulkanRejected,
    #[error("warmup_failed")]
    WarmupFailed,
    #[error("audio_invalid")]
    AudioInvalid,
    #[error("cancelled")]
    Cancelled,
    #[error("out_of_memory")]
    OutOfMemory,
    #[error("backend_failure")]
    BackendFailure,
    #[error("decode_failure")]
    DecodeFailure,
    #[error("channel_rejected")]
    ChannelRejected,
    #[error("strict_cpu_rejected")]
    StrictCpuRejected,
    #[error("{classification}")]
    Native {
        classification: &'static str,
        cause: NativeCause,
    },
}

impl EngineError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedCapability => "unsupported_capability",
            Self::DeviceUnavailable => "device_unavailable",
            Self::ModelMissing => "model_missing",
            Self::ModelInvalid => "model_invalid",
            Self::StrictVulkanRejected => "strict_vulkan_rejected",
            Self::WarmupFailed => "warmup_failed",
            Self::AudioInvalid => "audio_invalid",
            Self::Cancelled => "cancelled",
            Self::OutOfMemory => "out_of_memory",
            Self::BackendFailure => "backend_failure",
            Self::DecodeFailure => "decode_failure",
            Self::ChannelRejected => "channel_rejected",
            Self::StrictCpuRejected => "strict_cpu_rejected",
            Self::Native { classification, .. } => classification,
        }
    }

    pub fn native_cause(&self) -> Option<NativeCause> {
        match self {
            Self::Native { cause, .. } => Some(*cause),
            _ => None,
        }
    }

    fn with_native_cause(self, error: &Error) -> Self {
        let native_reason = match error {
            Error::InvalidArgument(_) => "invalid_argument",
            Error::NotImplemented(_) => "not_implemented",
            Error::ModelFileNotFound(_) => "model_file_not_found",
            Error::ModelLoad(_) => "model_load",
            Error::OutOfMemory(_) => "out_of_memory",
            Error::Backend(_) => "backend",
            Error::Unsupported(_) => "unsupported",
            Error::BadStructSize(_) => "bad_struct_size",
            Error::InputTooLong(_) => "input_too_long",
            Error::Aborted { .. } => "aborted",
            Error::OutputTruncated { .. } => "output_truncated",
            Error::OutputRepetition { .. } => "output_repetition",
            Error::UnsupportedRole(_) => "unsupported_role",
            Error::InputTooShort(_) => "input_too_short",
            Error::VersionMismatch(_) => "version_mismatch",
            Error::Nul(_) => "nul",
            Error::Busy(_) => "busy",
            _ => "other",
        };
        Self::Native {
            classification: self.code(),
            cause: NativeCause {
                native_reason,
                native_status: error.raw_status(),
            },
        }
    }
}

#[derive(Default)]
pub struct ASREngine {
    model: Option<Model>,
    sessions: [Option<Session>; 2],
    backend: Option<String>,
}

const DISCOVERY_ATTEMPTS: u32 = 8;
const DISCOVERY_RETRY_DELAY: Duration = Duration::from_millis(250);

impl ASREngine {
    pub fn discover() -> Result<Vec<VulkanDevice>, EngineError> {
        retry_discovery(
            || {
                init_backends_default().map_err(map_backend_error)?;
                if !backend_available(Backend::Vulkan) {
                    return Ok(Vec::new());
                }
                Ok(enumerate_vulkan_devices())
            },
            DISCOVERY_ATTEMPTS,
            DISCOVERY_RETRY_DELAY,
        )
    }

    pub fn activate<F>(
        &mut self,
        model_path: &Path,
        device_id: &str,
        backend: &str,
        channel: Option<&str>,
        n_threads: i32,
        mut progress: F,
    ) -> Result<ActivationResult, EngineError>
    where
        F: FnMut(&'static str),
    {
        self.unload();
        progress("unloaded");
        progress("validating");
        if !model_path.is_file() {
            return Err(EngineError::ModelMissing);
        }
        if !model_path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("gguf"))
        {
            return Err(EngineError::ModelInvalid);
        }
        let selected_device = match backend {
            "cpu" if n_threads == 2 && matches!(channel, Some("self" | "peer")) => {
                init_backends_with(None::<&Path>, BackendMask::CPU).map_err(map_backend_error)?;
                VulkanDevice {
                    device_id: "cpu".to_string(),
                    registry_index: 0,
                    name: "CPU".to_string(),
                    description: "CPU".to_string(),
                    device_type: "cpu".to_string(),
                    memory_total_bytes: 0,
                    memory_free_bytes: 0,
                }
            }
            "vulkan" | "cuda" if channel.is_none() => {
                let available_devices = Self::discover()?;
                if device_id == "auto" {
                    available_devices.first().cloned().ok_or(EngineError::UnsupportedCapability)?
                } else {
                    available_devices.iter().find(|device| device.device_id == device_id)
                        .cloned().ok_or(EngineError::DeviceUnavailable)?
                }
            }
            _ => return Err(EngineError::UnsupportedCapability),
        };

        let mut options = ModelOptions::default();
        if backend == "cpu" {
            options.backend = Backend::Cpu;
        } else {
            let physical = devices()
                .into_iter()
                .find(|device| device.index == Some(selected_device.registry_index))
                .ok_or(EngineError::DeviceUnavailable)?;
            if backend == "cuda" {
                options.backend = Backend::Cuda;
                options.device = Some(cuda_device(&physical)?);
            } else {
                options.backend = Backend::Vulkan;
                options.device = Some(physical);
            }
        }
        progress("loading");
        let load_started = Instant::now();
        let model = Model::load_with(model_path, &options).map_err(map_model_load_error)?;
        let bound_backend = model.backend();
        if backend == "cpu" {
            if !bound_backend.eq_ignore_ascii_case("cpu") {
                return Err(EngineError::StrictCpuRejected);
            }
        } else if !bound_backend.to_ascii_lowercase().starts_with(backend)
            || !model.supports(Feature::Cancellation)
            || options.device != Some(model.device().map_err(map_backend_error)?)
        {
            return Err(if backend == "cuda" {
                EngineError::BackendFailure
            } else {
                EngineError::StrictVulkanRejected
            });
        }
        let model_load_seconds = load_started.elapsed().as_secs_f64();
        let session_options = SessionOptions { n_threads, ..SessionOptions::default() };
        let mut sessions: [Option<Session>; 2] = [None, None];
        let first = if channel == Some("peer") { 1 } else { 0 };
        let mut session = model.session_with(&session_options).map_err(map_backend_error)?;
        let warmup_seconds = if backend != "cpu" {
            progress("warming");
            let warmup_started = Instant::now();
            let run_options = RunOptions { timestamps: TimestampKind::None, ..RunOptions::default() };
            session.run(&[0.0_f32; 16_000], &run_options).map_err(map_warmup_error)?;
            sessions[1] = Some(model.session_with(&session_options).map_err(map_backend_error)?);
            warmup_started.elapsed().as_secs_f64()
        } else {
            0.0
        };
        sessions[first] = Some(session);
        progress("ready");
        let model_arch = model.arch();
        self.model = Some(model);
        self.sessions = sessions;
        self.backend = Some(backend.to_string());
        Ok(ActivationResult {
            device: selected_device,
            model_arch,
            backend: bound_backend,
            model_load_seconds,
            warmup_seconds,
        })
    }

    pub fn transcribe(
        &mut self,
        channel: &str,
        samples: &[f32],
        language_hint: Option<String>,
        cancel_token: &CancelToken,
    ) -> Result<TranscriptionResult, EngineError> {
        if samples.is_empty() {
            return Err(EngineError::AudioInvalid);
        }
        let index = match channel {
            "self" => 0,
            "peer" => 1,
            _ => 2,
        };
        let session = self
            .sessions
            .get_mut(index)
            .and_then(Option::as_mut)
            .ok_or(EngineError::ChannelRejected)?;
        session.set_cancel_token(cancel_token);
        let mut run_options = RunOptions::default();
        run_options.timestamps = TimestampKind::None;
        run_options.language = language_hint;
        if let Some(model) = &self.model {
            if model.supports(Feature::TranscriptStyle) {
                run_options.transcript_style = TranscriptStyle::Verbatim;
            }
            if self.backend.as_deref() == Some("cpu") && model.supports(Feature::Itn) {
                run_options.itn = Itn::On;
            }
        }
        let started = Instant::now();
        let decoded = session
            .run(samples, &run_options)
            .map_err(map_decode_error)?;
        let decode_seconds = started.elapsed().as_secs_f64();
        if cancel_token.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        Ok(TranscriptionResult {
            text: decoded.text,
            detected_language: decoded.language,
            audio_seconds: samples.len() as f64 / 16_000.0,
            decode_seconds,
        })
    }

    pub fn unload(&mut self) {
        self.sessions = [None, None];
        self.model = None;
        self.backend = None;
    }
}

fn map_model_load_error(error: Error) -> EngineError {
    match &error {
        Error::ModelFileNotFound(_) => EngineError::ModelMissing,
        Error::ModelLoad(_) => EngineError::ModelInvalid,
        Error::OutOfMemory(_) => EngineError::OutOfMemory,
        Error::Backend(_) => EngineError::BackendFailure,
        _ => EngineError::ModelInvalid,
    }
    .with_native_cause(&error)
}

fn map_warmup_error(error: Error) -> EngineError {
    match &error {
        Error::OutOfMemory(_) => EngineError::OutOfMemory,
        Error::Backend(_) => EngineError::BackendFailure,
        _ => EngineError::WarmupFailed,
    }
    .with_native_cause(&error)
}

fn map_decode_error(error: Error) -> EngineError {
    match &error {
        Error::Aborted { .. } => EngineError::Cancelled,
        Error::OutOfMemory(_) => EngineError::OutOfMemory,
        Error::Backend(_) => EngineError::BackendFailure,
        _ => EngineError::DecodeFailure,
    }
    .with_native_cause(&error)
}

fn map_backend_error(error: Error) -> EngineError {
    match &error {
        Error::OutOfMemory(_) => EngineError::OutOfMemory,
        _ => EngineError::BackendFailure,
    }
    .with_native_cause(&error)
}

#[cfg(windows)]
fn load_private_cuda(dir: &Path) -> Result<(), EngineError> {
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }

    fn wide(path: &OsStr) -> Vec<u16> {
        path.encode_wide().chain([0]).collect()
    }

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000;
    static LOADED: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let loaded = LOADED.get_or_init(|| {
        for name in ["cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "ggml-cuda.dll"] {
            let path = wide(dir.join(name).as_os_str());
            let basename = wide(OsStr::new(name));
            unsafe {
                if !GetModuleHandleW(basename.as_ptr()).is_null()
                    || LoadLibraryExW(
                        path.as_ptr(),
                        std::ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    )
                    .is_null()
                {
                    return None;
                }
            }
        }
        Some(dir.to_owned())
    });
    if loaded.as_deref() != Some(dir) {
        return Err(EngineError::BackendFailure);
    }
    Ok(())
}

fn cuda_device(physical: &Device) -> Result<Device, EngineError> {
    let dir = std::env::var_os("PURIPULY_ASR_CUDA_DIR").ok_or(EngineError::BackendFailure)?;
    #[cfg(windows)]
    load_private_cuda(Path::new(&dir))?;
    init_backends(Path::new(&dir)).map_err(map_backend_error)?;
    let mut matching = devices().into_iter().filter(|candidate| {
        candidate.kind.eq_ignore_ascii_case("cuda")
            && candidate.description.eq_ignore_ascii_case(&physical.description)
            && match (&physical.device_uuid, &candidate.device_uuid) {
                (Some(a), Some(b)) => a == b,
                _ => physical.device_id.is_some() && physical.device_id == candidate.device_id,
            }
    });
    let selected = matching.next().ok_or(EngineError::DeviceUnavailable)?;
    if matching.next().is_some() {
        return Err(EngineError::DeviceUnavailable);
    }
    Ok(selected)
}

fn enumerate_vulkan_devices() -> Vec<VulkanDevice> {
    devices()
        .into_iter()
        .filter(|device| device.kind.eq_ignore_ascii_case("vulkan"))
        .filter_map(|device| {
            let registry_index = device.index?;
            Some(VulkanDevice {
                device_id: device
                    .device_id
                    .unwrap_or_else(|| format!("vulkan-index-{registry_index}")),
                registry_index,
                name: device.name,
                description: device.description,
                device_type: match device.device_type {
                    DeviceType::Gpu => "gpu",
                    DeviceType::Igpu => "igpu",
                    DeviceType::Cpu => "cpu",
                    DeviceType::Accel => "accel",
                    DeviceType::Unknown => "unknown",
                }
                .to_string(),
                memory_total_bytes: device.memory_total,
                memory_free_bytes: device.memory_free,
            })
        })
        .collect()
}

fn retry_discovery<F>(
    mut probe: F,
    attempts: u32,
    delay: Duration,
) -> Result<Vec<VulkanDevice>, EngineError>
where
    F: FnMut() -> Result<Vec<VulkanDevice>, EngineError>,
{
    let attempts = attempts.max(1);
    let mut last_error = None;
    for attempt in 0..attempts {
        match probe() {
            Ok(devices) if !devices.is_empty() => return Ok(devices),
            Ok(devices) => {
                last_error = None;
                if attempt + 1 == attempts {
                    return Ok(devices);
                }
            }
            Err(error) => {
                last_error = Some(error);
                if attempt + 1 == attempts {
                    break;
                }
            }
        }
        if delay > Duration::ZERO {
            std::thread::sleep(delay);
        }
    }
    match last_error {
        Some(error) => Err(error),
        None => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::{retry_discovery, EngineError, VulkanDevice};
    use std::cell::Cell;
    use std::time::Duration;

    #[test]
    fn native_mapping_retains_typed_reason_without_prose() {
        let error = super::map_decode_error(transcribe_cpp::Error::InputTooLong(
            "PRIVATE_NATIVE_AUDIO_OR_PATH".to_string(),
        ));
        assert_eq!(error.code(), "decode_failure");
        let cause = error.native_cause().expect("native cause");
        assert_eq!(cause.native_reason, "input_too_long");
        assert_eq!(
            cause.native_status,
            transcribe_cpp::Error::InputTooLong(String::new()).raw_status()
        );
        assert!(!serde_json::to_string(&cause).unwrap().contains("PRIVATE"));
    }

    fn sample_device(device_id: &str) -> VulkanDevice {
        VulkanDevice {
            device_id: device_id.to_string(),
            registry_index: 0,
            name: "GPU 0".to_string(),
            description: "Physical Vulkan GPU".to_string(),
            device_type: "gpu".to_string(),
            memory_total_bytes: 8_000_000_000,
            memory_free_bytes: 4_000_000_000,
        }
    }

    #[test]
    fn discovery_retries_transient_empty_and_error_probes() {
        let probes = Cell::new(0);
        let devices = retry_discovery(
            || {
                let attempt = probes.get();
                probes.set(attempt + 1);
                match attempt {
                    0 => Err(EngineError::BackendFailure),
                    1 => Ok(Vec::new()),
                    _ => Ok(vec![sample_device("vulkan-index-0")]),
                }
            },
            3,
            Duration::ZERO,
        )
        .expect("discovery eventually finds a device");

        assert_eq!(probes.get(), 3);
        assert_eq!(devices[0].device_id, "vulkan-index-0");
    }

    #[test]
    fn discovery_empty_list_is_a_completed_answer() {
        let probes = Cell::new(0);
        let devices = retry_discovery(
            || {
                probes.set(probes.get() + 1);
                Ok(Vec::new())
            },
            3,
            Duration::ZERO,
        )
        .expect("empty discovery is not an error");

        assert_eq!(probes.get(), 3);
        assert!(devices.is_empty());
    }

    #[test]
    fn discovery_keeps_init_failure_after_retries() {
        let probes = Cell::new(0);
        let error = retry_discovery(
            || {
                probes.set(probes.get() + 1);
                Err(EngineError::BackendFailure)
            },
            2,
            Duration::ZERO,
        )
        .expect_err("persistent init failure stays an error");

        assert_eq!(probes.get(), 2);
        assert!(matches!(error, EngineError::BackendFailure));
    }
}
