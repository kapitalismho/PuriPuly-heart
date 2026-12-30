use std::sync::{Arc, LazyLock};

use regex::{Regex, RegexBuilder};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::trouble::Trouble;

const AUTOMATIC: &str = "auto";
const VULKAN_ONLY: &str = "vulkan:";
const PICKED: &str = "gpu:";
const ADAPTERS: &str = r"SYSTEM\CurrentControlSet\Control\Video";
const OLDEST_CUDA_DRIVER: u32 = 62_101;

static SESSION: LazyLock<String> = LazyLock::new(|| Uuid::new_v4().simple().to_string());
static LISTED: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"^\s*((?:Vulkan|CUDA)[0-9]+)\s*:\s*(.+?)(?:\s*\([^)]*\))?\s*$"));
static CUDA_CARD: LazyLock<Regex> = LazyLock::new(|| {
    pattern(r"^NVIDIA GeForce RTX [345]0[5-9]0(?: Ti)?(?: SUPER)?(?: Laptop GPU)?$")
});
static DRIVER: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"^[0-9]+\.[0-9]+\.1([0-9])\.([0-9]{1,4})$"));

fn pattern(text: &str) -> Regex {
    RegexBuilder::new(text)
        .case_insensitive(true)
        .build()
        .expect("a constant pattern")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub id: Arc<str>,
    pub name: Arc<str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Adapter {
    pub id: Arc<str>,
    pub name: Arc<str>,
    pub native_id: Arc<str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub device: Device,
    pub cuda: bool,
    pub identified: bool,
}

pub struct Registered {
    pub key: String,
    pub driver: String,
}

pub fn listed(output: &str) -> Vec<Device> {
    let mut devices: Vec<Device> = Vec::new();
    for found in output
        .lines()
        .filter_map(|line| LISTED.captures(line.trim()))
    {
        if !devices.iter().any(|known| *known.id == found[1]) {
            devices.push(Device {
                id: found[1].into(),
                name: found[2].trim().into(),
            });
        }
    }
    devices
}

pub fn adapters(
    devices: &[Device],
    registered: impl Fn(&str) -> Option<Registered>,
) -> Vec<Adapter> {
    devices
        .iter()
        .map(|device| Adapter {
            id: picked_id(device, devices, &registered).into(),
            name: device.name.clone(),
            native_id: device.id.clone(),
        })
        .collect()
}

fn picked_id(
    device: &Device,
    devices: &[Device],
    registered: impl Fn(&str) -> Option<Registered>,
) -> String {
    let name = device.name.to_lowercase();
    let alike = devices
        .iter()
        .filter(|other| other.name.to_lowercase() == name)
        .count();
    let identity = if alike == 1 {
        registered(&device.name).map_or_else(String::new, |adapter| adapter.key)
    } else {
        format!("{}:{}", *SESSION, device.id)
    };
    let digest = Sha256::digest(format!("{identity}:{name}"));
    let digits: String = digest[..12]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{PICKED}{digits}")
}

pub fn choose(
    devices: &[Device],
    requested: &str,
    registered: impl Fn(&str) -> Option<Registered>,
) -> Result<Choice, Trouble> {
    let wanted = requested.strip_prefix(VULKAN_ONLY).unwrap_or(requested);
    let wanted: &str = if wanted.starts_with(PICKED) {
        devices
            .iter()
            .find(|device| picked_id(device, devices, &registered) == wanted)
            .map(|device| &*device.id)
            .ok_or(Trouble::UnknownGpu)?
    } else {
        wanted
    };
    let automatic = wanted == AUTOMATIC;
    let vulkan = |device: &Device| Choice {
        device: device.clone(),
        cuda: false,
        identified: true,
    };
    for device in devices
        .iter()
        .filter(|device| automatic || *device.id == *wanted)
    {
        if requested.starts_with(VULKAN_ONLY) {
            return Ok(vulkan(device));
        }
        let alone = devices
            .iter()
            .filter(|other| other.name == device.name)
            .count()
            == 1;
        if alone
            && supports_cuda(&device.name, || {
                registered(&device.name).map(|it| it.driver)
            })
        {
            return Ok(Choice {
                cuda: true,
                ..vulkan(device)
            });
        }
        if !automatic {
            return Ok(vulkan(device));
        }
    }
    if let (true, Some(first)) = (automatic, devices.first()) {
        return Ok(vulkan(first));
    }
    let missing: Arc<str> = if automatic { "Vulkan0" } else { wanted }.into();
    Ok(Choice {
        device: Device {
            id: missing.clone(),
            name: missing,
        },
        cuda: false,
        identified: false,
    })
}

pub fn supports_cuda(name: &str, driver: impl FnOnce() -> Option<String>) -> bool {
    CUDA_CARD.is_match(name) && driver().is_some_and(|version| recent_enough(&version))
}

pub fn same_in_cuda(devices: &[Device], name: &str) -> Option<Device> {
    let mut found = devices
        .iter()
        .filter(|device| device.id.starts_with("CUDA") && *device.name == *name);
    found.next().filter(|_| found.next().is_none()).cloned()
}

fn recent_enough(driver: &str) -> bool {
    DRIVER.captures(driver).is_some_and(|parts| {
        let number = |index: usize| parts[index].parse::<u32>().unwrap_or_default();
        number(1) * 10_000 + number(2) >= OLDEST_CUDA_DRIVER
    })
}

pub fn in_registry(name: &str) -> Option<Registered> {
    let adapters = windows_registry::LOCAL_MACHINE.open(ADAPTERS).ok()?;
    let mut found = adapters.keys().ok()?.filter_map(|key| {
        let adapter = adapters.open(format!(r"{key}\0000")).ok()?;
        (adapter.get_string("DriverDesc").ok()? == name).then_some(())?;
        let driver = adapter.get_string("DriverVersion").ok()?;
        Some(Registered { key, driver })
    });
    found.next().filter(|_| found.next().is_none())
}
