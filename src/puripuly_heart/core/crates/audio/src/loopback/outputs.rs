use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use puripuly_base::Clock;
use wasapi::{Device, DeviceEnumerator, Direction, Role, WasapiError};

use super::machine::{Output, Outputs};
use super::source::Backend;
use super::stream::{Feed, Stream};
use crate::devices::{self, Change, Flow, Watching};

const SUFFIX: &str = " [Loopback]";

pub(super) struct Windows {
    enumerator: DeviceEnumerator,
    changed: Arc<AtomicBool>,
    _watching: Watching,
    clock: Clock,
}

pub fn output_names() -> Result<Vec<String>, WasapiError> {
    devices::ready();
    let mut seen = HashSet::new();
    Ok(present(&DeviceEnumerator::new()?)?
        .into_iter()
        .map(|output| output.name)
        .filter(|name| seen.insert(name.clone()))
        .collect())
}

impl Windows {
    pub fn new(clock: Clock) -> Result<Self, WasapiError> {
        let changed = Arc::new(AtomicBool::new(false));
        let tell = changed.clone();
        let watching = devices::watch(move |change| {
            if !matches!(
                change,
                Change::Default {
                    flow: Flow::Capture,
                    ..
                }
            ) {
                tell.store(true, Ordering::Relaxed);
            }
        })?;
        Ok(Self {
            enumerator: DeviceEnumerator::new()?,
            changed,
            _watching: watching,
            clock,
        })
    }
}

impl Backend for Windows {
    fn changed(&mut self) -> bool {
        self.changed.swap(false, Ordering::Relaxed)
    }

    fn look(&self) -> Result<Outputs, WasapiError> {
        Ok(Outputs {
            present: present(&self.enumerator)?,
            default: self
                .enumerator
                .get_default_device_for_role(Direction::Render, Role::Multimedia)
                .and_then(|device| device.get_id())
                .ok()
                .map(Into::into),
        })
    }

    fn open(&self, output: &Output) -> Result<Box<dyn Feed>, WasapiError> {
        let device = self.enumerator.get_device(&output.id.0)?;
        Ok(Box::new(Stream::output(&device, self.clock)?))
    }
}

fn present(enumerator: &DeviceEnumerator) -> Result<Vec<Output>, WasapiError> {
    let devices = enumerator.get_device_collection(Direction::Render)?;
    Ok((&devices)
        .into_iter()
        .filter_map(|device| described(&device.ok()?).ok())
        .collect())
}

fn described(device: &Device) -> Result<Output, WasapiError> {
    Ok(Output {
        id: device.get_id()?.into(),
        name: format!("{}{SUFFIX}", device.get_friendlyname()?.trim()),
    })
}
