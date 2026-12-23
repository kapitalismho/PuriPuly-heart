use std::fmt;
use std::sync::{Arc, Once};

use wasapi::{
    DeviceEnumerator, DeviceEventCallbacks, DeviceEventRegistration, DeviceState, Direction, Role,
    WasapiError,
};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Com::CoIncrementMTAUsage;
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW,
};
use windows::core::w;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(pub Arc<str>);

impl From<String> for DeviceId {
    fn from(id: String) -> Self {
        Self(id.into())
    }
}

impl From<&str> for DeviceId {
    fn from(id: &str) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Flow {
    Capture,
    Render,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    Default { flow: Flow, id: Option<DeviceId> },
    Active(DeviceId),
    Inactive(DeviceId),
    Changed,
}

pub struct Watching {
    _registration: DeviceEventRegistration,
}

unsafe impl Send for Watching {}
unsafe impl Sync for Watching {}

pub fn ready() {
    static READY: Once = Once::new();
    READY.call_once(|| {
        if let Err(error) = unsafe { CoIncrementMTAUsage() } {
            log::warn!("[Capture] com_unavailable code={:#010x}", error.code().0);
        }
    });
}

pub fn watch(changed: impl Fn(Change) + Send + Sync + 'static) -> Result<Watching, WasapiError> {
    ready();
    let changed = Arc::new(changed);
    let mut callbacks = DeviceEventCallbacks::new();
    let tell = changed.clone();
    callbacks.set_default_device_callback(move |direction, role, id| {
        if matches!(role, Role::Multimedia) {
            let flow = match direction {
                Direction::Capture => Flow::Capture,
                Direction::Render => Flow::Render,
            };
            tell(Change::Default {
                flow,
                id: id.map(DeviceId::from),
            });
        }
    });
    let tell = changed.clone();
    callbacks.set_device_state_callback(move |id, state| {
        tell(match state {
            DeviceState::Active => Change::Active(id.into()),
            _ => Change::Inactive(id.into()),
        });
    });
    let tell = changed.clone();
    callbacks.set_device_added_callback(move |_| tell(Change::Changed));
    callbacks.set_device_removed_callback(move |_| changed(Change::Changed));
    Ok(Watching {
        _registration: DeviceEnumerator::new()?.register_notification_callback(callbacks)?,
    })
}

pub struct Boost(HANDLE);

pub fn boost() -> Option<Boost> {
    let mut task = 0;
    match unsafe { AvSetMmThreadCharacteristicsW(w!("Audio"), &mut task) } {
        Ok(handle) => Some(Boost(handle)),
        Err(error) => {
            log::warn!(
                "[Capture] thread_priority_unchanged code={:#010x}",
                error.code().0
            );
            None
        }
    }
}

impl Drop for Boost {
    fn drop(&mut self) {
        let _ = unsafe { AvRevertMmThreadCharacteristics(self.0) };
    }
}
