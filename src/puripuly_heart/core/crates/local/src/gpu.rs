use std::sync::Arc;

use serde::Deserialize;

const AUTOMATIC: &str = "auto";
const VULKAN_ONLY: &str = "vulkan:";
const ADAPTERS: &str = r"SYSTEM\CurrentControlSet\Control\Video";
const OLDEST_CUDA_DRIVER: u32 = 57_657;

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Gpu {
    pub id: Arc<str>,
    pub name: Arc<str>,
    pub description: Arc<str>,
    pub runs_cuda: bool,
    pub registry_index: i64,
    pub device_type: Arc<str>,
    pub memory_total_bytes: i64,
    pub memory_free_bytes: i64,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FoundGpu {
    device_id: String,
    registry_index: i64,
    name: String,
    description: String,
    device_type: String,
    memory_total_bytes: i64,
    memory_free_bytes: i64,
}

impl FoundGpu {
    pub(crate) fn judge(self) -> Gpu {
        Gpu {
            runs_cuda: supports_cuda(&self.description, || driver_version(&self.description)),
            id: self.device_id.into(),
            name: self.name.into(),
            description: self.description.into(),
            registry_index: self.registry_index,
            device_type: self.device_type.into(),
            memory_total_bytes: self.memory_total_bytes,
            memory_free_bytes: self.memory_free_bytes,
        }
    }
}

pub fn physical(device: &str) -> &str {
    device.strip_prefix(VULKAN_ONLY).unwrap_or(device)
}

pub fn cuda_target(gpus: &[Gpu], device: &str) -> Result<Arc<str>, Option<&'static str>> {
    if device.starts_with(VULKAN_ONLY) {
        return Err(None);
    }
    let mut reason = None;
    for gpu in gpus
        .iter()
        .filter(|gpu| device == AUTOMATIC || &*gpu.id == device)
    {
        let name = gpu.description.trim().to_lowercase();
        if !name.starts_with("nvidia") {
            continue;
        }
        let alike = gpus
            .iter()
            .filter(|other| other.description.trim().to_lowercase() == name)
            .count();
        if alike != 1 {
            reason = Some("ambiguous_device");
        } else if gpu.runs_cuda {
            return Ok(gpu.id.clone());
        } else {
            reason = Some("unsupported_device_or_driver");
        }
    }
    Err(reason)
}

pub fn bound(gpus: &[Gpu], device: &str) -> Arc<str> {
    cuda_target(gpus, device).unwrap_or_else(|_| physical(device).into())
}

pub fn supports_cuda(name: &str, driver: impl FnOnce() -> Option<String>) -> bool {
    is_cuda_model(name) && driver().is_some_and(|version| recent_enough(&version))
}

fn is_cuda_model(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let Some((number, rest)) = name
        .strip_prefix("nvidia geforce rtx ")
        .and_then(|model| model.split_at_checked(4))
    else {
        return false;
    };
    let rest = rest.strip_prefix(" ti").unwrap_or(rest);
    let rest = rest.strip_prefix(" super").unwrap_or(rest);
    matches!(number.as_bytes(), [b'2'..=b'5', b'0', b'5'..=b'9', b'0'])
        && matches!(rest, "" | " laptop gpu")
}

fn recent_enough(version: &str) -> bool {
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let parts: Vec<_> = version.split('.').collect();
    let [first, second, series, build] = parts[..] else {
        return false;
    };
    let Some(series) = series.strip_prefix('1').filter(|series| series.len() == 1) else {
        return false;
    };
    if ![first, second, series, build].into_iter().all(digits) || build.len() > 4 {
        return false;
    }
    let number = |text: &str| text.parse::<u32>().unwrap_or_default();
    number(series) * 10_000 + number(build) >= OLDEST_CUDA_DRIVER
}

pub fn driver_version(name: &str) -> Option<String> {
    let adapters = windows_registry::LOCAL_MACHINE.open(ADAPTERS).ok()?;
    let mut versions = adapters.keys().ok()?.filter_map(|key| {
        let adapter = adapters.open(format!(r"{key}\0000")).ok()?;
        (adapter.get_string("DriverDesc").ok()? == name)
            .then(|| adapter.get_string("DriverVersion").ok())
            .flatten()
    });
    versions.next().filter(|_| versions.next().is_none())
}
