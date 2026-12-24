use crate::{notice::{Notice, Placement}, text, vr, NativeResult, Session};
use std::time::Instant;

pub struct Panel<'a> {
    api: &'a vr::VR_IVROverlay_FnTable,
    handle: vr::VROverlayHandle_t,
    drawn: Option<Instant>,
    visible: bool,
}

macro_rules! overlay {
    ($panel:expr, $method:ident $(, $arg:expr)*) => {{
        let method = $panel.api.$method.ok_or(concat!("missing ", stringify!($method)))?;
        checked(unsafe { method($panel.handle $(, $arg)*) }, stringify!($method))
    }};
}

fn checked(error: vr::EVROverlayError, operation: &str) -> NativeResult<()> {
    if error == vr::EVROverlayError_VROverlayError_None { Ok(()) } else { Err(format!("{operation} error={error}").into()) }
}

impl Drop for Panel<'_> {
    fn drop(&mut self) {
        if let Some(destroy) = self.api.DestroyOverlay {
            unsafe { destroy(self.handle); }
        }
    }
}

impl<'a> Panel<'a> {
    pub fn new(session: &'a Session) -> NativeResult<Self> {
        let api: &vr::VR_IVROverlay_FnTable = session.table(vr::IVROverlay_Version)?;
        let mut handle = vr::k_ulOverlayHandleInvalid as vr::VROverlayHandle_t;
        let name = c"puripuly.voice-notice".as_ptr().cast_mut();
        let create = api.CreateOverlay.ok_or("missing CreateOverlay")?;
        checked(unsafe { create(name, name, &mut handle) }, "CreateOverlay")?;
        let panel = Self { api, handle, drawn: None, visible: false };
        overlay!(panel, SetOverlayFlag, vr::VROverlayFlags_IsPremultiplied, true)?;
        overlay!(panel, SetOverlayWidthInMeters, text::WIDTH_M)?;
        Ok(panel)
    }

    pub fn show(&mut self, notice: &Notice, device: u32, place: &Placement, alpha: f32) -> NativeResult<()> {
        if self.drawn != Some(notice.shown) {
            overlay!(self, SetOverlayRaw, notice.image.0.as_ptr().cast_mut().cast(), text::WIDTH, text::HEIGHT, 4)?;
            self.drawn = Some(notice.shown);
        }
        let mut transform = vr::HmdMatrix34_t { m: place.transform };
        overlay!(self, SetOverlayTransformTrackedDeviceRelative, device, &mut transform)?;
        overlay!(self, SetOverlayAlpha, alpha)?;
        if !self.visible {
            overlay!(self, ShowOverlay)?;
            self.visible = true;
        }
        Ok(())
    }

    pub fn hide(&mut self) -> NativeResult<()> {
        if self.visible {
            overlay!(self, HideOverlay)?;
            self.visible = false;
        }
        Ok(())
    }
}
