use std::ffi::c_void;
use std::sync::Arc;

use wasapi::{DeviceEnumerator, Direction, Role, WasapiError};
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Media::Audio::DirectSound::DirectSoundCaptureEnumerateW;
use windows::Win32::Media::Audio::{
    HWAVEIN, WAVE_MAPPER, WAVEINCAPSW, waveInGetDevCapsW, waveInGetNumDevs, waveInMessage,
};
use windows::Win32::Media::Multimedia::{
    DRV_QUERYFUNCTIONINSTANCEID, DRV_QUERYFUNCTIONINSTANCEIDSIZE,
};
use windows::core::{BOOL, GUID, PCWSTR};

use super::choice::Way;
use super::listing::{Endpoint, Found, Legacy, Listing, cut};
use super::mme_stream::Mme;
use super::opener::Ending;
use super::system::{Microphones, Stream};
use super::wasapi_stream::Wasapi;
use crate::{DeviceId, Format, devices};

pub struct Windows;

impl Microphones for Windows {
    fn list(&self) -> Result<Listing, u32> {
        devices::ready();
        let enumerator = DeviceEnumerator::new().map_err(code)?;
        let collection = enumerator
            .get_device_collection(Direction::Capture)
            .map_err(code)?;
        let endpoints = collection
            .into_iter()
            .filter_map(|device| endpoint(&device.ok()?).ok())
            .collect();
        let default = enumerator
            .get_default_device_for_role(Direction::Capture, Role::Multimedia)
            .and_then(|device| device.get_id())
            .ok()
            .map(DeviceId::from);
        Ok(Listing {
            endpoints,
            default,
            mme: mme_devices(),
            directsound: directsound_devices(),
        })
    }

    fn open(&self, device: &Found, way: Way) -> Result<Box<dyn Stream>, Ending> {
        devices::ready();
        Ok(match way {
            Way::Wasapi | Way::Converted => {
                Box::new(Wasapi::open(&device.id, way == Way::Converted)?)
            }
            Way::Mme => Box::new(Mme::open(device)?),
        })
    }

    fn watch(&self, changed: Box<dyn Fn() + Send + Sync>) -> Result<Box<dyn Send>, u32> {
        let watching = devices::watch(move |_| changed()).map_err(code)?;
        Ok(Box::new(watching))
    }
}

pub(super) fn code(error: WasapiError) -> u32 {
    match error {
        WasapiError::Windows(error) | WasapiError::RegisterNotifications(error) => {
            error.code().0 as u32
        }
        _ => E_FAIL.0 as u32,
    }
}

fn endpoint(device: &wasapi::Device) -> Result<Endpoint, WasapiError> {
    let own = device.get_device_format().ok().map(|format| Format {
        rate: format.get_samplespersec(),
        channels: format.get_nchannels(),
    });
    Ok(Endpoint {
        id: device.get_id()?.into(),
        name: device.get_friendlyname()?.into(),
        label: device.get_description().unwrap_or_default().into(),
        adapter: device
            .get_interface_friendlyname()
            .unwrap_or_default()
            .into(),
        own,
    })
}

fn mme_devices() -> Vec<Legacy> {
    let mapper = mme_name(WAVE_MAPPER).map(|name| Legacy {
        name: format!("{name} - Input").into(),
        id: None,
    });
    let count = unsafe { waveInGetNumDevs() };
    let devices = (0..count).filter_map(|index| {
        let name = mme_name(index)?;
        Some(Legacy {
            name: name.into(),
            id: Some(mme_id(index)?),
        })
    });
    mapper.into_iter().chain(devices).collect()
}

pub(super) fn mme_index(device: &Found) -> Option<u32> {
    let count = unsafe { waveInGetNumDevs() };
    (0..count)
        .find(|index| mme_id(*index).as_ref() == Some(&device.id))
        .or_else(|| {
            let name = cut(&device.name);
            (0..count)
                .find(|index| mme_id(*index).is_none() && mme_name(*index).as_ref() == Some(&name))
        })
}

fn mme_name(index: u32) -> Option<String> {
    let mut found = WAVEINCAPSW::default();
    let size = size_of::<WAVEINCAPSW>() as u32;
    let index = if index == WAVE_MAPPER {
        usize::MAX
    } else {
        index as usize
    };
    (unsafe { waveInGetDevCapsW(index, &mut found, size) } == 0).then(|| {
        let name = found.szPname;
        text(&name)
    })
}

fn mme_id(index: u32) -> Option<DeviceId> {
    let device = Some(HWAVEIN(index as usize as *mut c_void));
    let mut size = 0_u32;
    let answer = unsafe {
        waveInMessage(
            device,
            DRV_QUERYFUNCTIONINSTANCEIDSIZE,
            Some((&raw mut size) as usize),
            None,
        )
    };
    if answer != 0 || size < 2 {
        return None;
    }
    let mut id = vec![0_u16; size as usize / 2];
    let answer = unsafe {
        waveInMessage(
            device,
            DRV_QUERYFUNCTIONINSTANCEID,
            Some(id.as_mut_ptr() as usize),
            Some(size as usize),
        )
    };
    (answer == 0).then(|| text(&id).into())
}

fn text(units: &[u16]) -> String {
    let end = units
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end])
}

fn directsound_devices() -> Vec<Legacy> {
    let mut found: Vec<Legacy> = Vec::new();
    let listed = unsafe {
        DirectSoundCaptureEnumerateW(Some(directsound_device), Some((&raw mut found).cast()))
    };
    if let Err(error) = listed {
        log::warn!(
            "[Capture] directsound_devices_unknown code={:#010x}",
            error.code().0
        );
    }
    found
}

unsafe extern "system" fn directsound_device(
    guid: *mut GUID,
    name: PCWSTR,
    id: PCWSTR,
    found: *mut c_void,
) -> BOOL {
    let found = unsafe { &mut *found.cast::<Vec<Legacy>>() };
    let text = |text: PCWSTR| -> Arc<str> {
        if text.is_null() {
            return "".into();
        }
        String::from_utf16_lossy(unsafe { text.as_wide() }).into()
    };
    found.push(Legacy {
        name: text(name),
        id: (!guid.is_null()).then(|| DeviceId(text(id))),
    });
    true.into()
}
