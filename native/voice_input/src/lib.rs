pub mod command;
pub mod gesture;
pub mod haptic;
pub mod notice;
pub mod panel;
pub mod text;

use gesture::{temple_distance_m, Hand, Pose};
use haptic::HapticPulse;
pub use openvr_sys as vr;
use std::ffi::{c_char, CStr, CString};
use std::io;
use std::mem::size_of;
use std::path::Path;
use std::time::{Duration, Instant};

pub const POLL: Duration = Duration::from_millis(20);
pub const MAX_GAP: Duration = Duration::from_millis(120);
pub const RETRY: Duration = Duration::from_secs(1);
pub const NEUTRAL: (bool, bool) = (false, false);
const VRCHAT_KEY: &[u8] = b"steam.app.438100";

pub trait Diagnostics {
    fn authority(&mut self, _authority: &Authority<'_>, _profile: &str) {}
    fn registered(&mut self) {}
    fn resolved(&mut self, _input: &Input<'_>) {}
}

impl Diagnostics for () {}
macro_rules! call {
    ($table:expr, $method:ident $(, $arg:expr)*) => {{
        let method = $table.$method.ok_or(concat!("missing ", stringify!($method)))?;
        unsafe { method($($arg),*) }
    }};
}

pub type NativeResult<T> = Result<T, Fault>;

#[derive(Debug)]
pub enum Fault {
    NotInstalled,
    Wait(String),
    Detach(String),
    Fatal(String),
}

impl From<&str> for Fault {
    fn from(reason: &str) -> Self { Self::Fatal(reason.to_owned()) }
}

impl From<String> for Fault {
    fn from(reason: String) -> Self { Self::Fatal(reason) }
}

impl From<Fault> for String {
    fn from(fault: Fault) -> Self {
        match fault {
            Fault::NotInstalled => "SteamVR_not_installed".into(),
            Fault::Wait(s) | Fault::Detach(s) | Fault::Fatal(s) => s,
        }
    }
}

fn init_fault(error: vr::EVRInitError, operation: &str) -> Fault {
    let reason = format!("{operation} {}", init_error(error));
    match error {
        vr::EVRInitError_VRInitError_Init_NoServerForBackgroundApp |
        vr::EVRInitError_VRInitError_Init_ShuttingDown |
        vr::EVRInitError_VRInitError_Init_Retry |
        vr::EVRInitError_VRInitError_Init_AnotherAppLaunching |
        vr::EVRInitError_VRInitError_Init_HmdNotFound |
        vr::EVRInitError_VRInitError_Init_HmdNotFoundPresenceFailed |
        vr::EVRInitError_VRInitError_IPC_ConnectFailed |
        vr::EVRInitError_VRInitError_IPC_CompositorConnectFailed |
        vr::EVRInitError_VRInitError_IPC_ConnectFailedAfterMultipleAttempts |
        vr::EVRInitError_VRInitError_IPC_ConnectFailedAfterTargetExited => Fault::Detach(reason),
        _ => Fault::Fatal(reason),
    }
}

fn input_fault(error: vr::EVRInputError, operation: &str) -> Fault {
    let reason = format!("{operation} error={error}");
    match error {
        vr::EVRInputError_VRInputError_NoSteam | vr::EVRInputError_VRInputError_IPCError =>
            Fault::Detach(reason),
        vr::EVRInputError_VRInputError_NoData | vr::EVRInputError_VRInputError_InvalidDevice =>
            Fault::Wait(reason),
        _ => Fault::Fatal(reason),
    }
}

pub struct Session {
    _exclusive: std::sync::MutexGuard<'static, ()>,
}

impl Session {
    pub fn attach() -> NativeResult<Self> {
        static ACTIVE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let exclusive = ACTIVE.try_lock().map_err(|_| "OpenVR_session_already_owned")?;
        if !unsafe { vr::VR_IsRuntimeInstalled() } {
            return Err(Fault::NotInstalled);
        }
        let mut error = 0;
        unsafe { vr::VR_InitInternal(&mut error, vr::EVRApplicationType_VRApplication_Background) };
        if error != 0 {
            return Err(init_fault(error, "VR_InitInternal(Background)"));
        }
        Ok(Self { _exclusive: exclusive })
    }

    fn table<T>(&self, version: &[u8]) -> NativeResult<&T> {
        let mut interface = b"FnTable:".to_vec();
        interface.extend_from_slice(version);
        let name = CStr::from_bytes_with_nul(&interface).map_err(|e| e.to_string())?;
        let mut error = 0;
        let ptr = unsafe { vr::VR_GetGenericInterface(name.as_ptr(), &mut error) };
        if error != 0 || ptr == 0 {
            return Err(init_fault(error, &name.to_string_lossy()));
        }
        Ok(unsafe { &*(ptr as *const T) })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { vr::VR_ShutdownInternal() };
    }
}

fn init_error(error: vr::EVRInitError) -> String {
    let name = unsafe { vr::VR_GetVRInitErrorAsSymbol(error) };
    if name.is_null() {
        error.to_string()
    } else {
        format!("{} ({error})", unsafe { CStr::from_ptr(name) }.to_string_lossy())
    }
}

pub struct Authority<'a> {
    apps: &'a vr::VR_IVRApplications_FnTable,
    compositor: &'a vr::VR_IVRCompositor_FnTable,
    overlay: &'a vr::VR_IVROverlay_FnTable,
    system: &'a vr::VR_IVRSystem_FnTable,
    pub scene_pid: u32,
    role: vr::ETrackedControllerRole,
    pub controller: u32,
}

impl<'a> Authority<'a> {
    pub fn establish(session: &'a Session, role: vr::ETrackedControllerRole, diagnostics: &mut impl Diagnostics) -> NativeResult<Self> {
        let apps = session.table::<vr::VR_IVRApplications_FnTable>(vr::IVRApplications_Version)?;
        let compositor = session.table(vr::IVRCompositor_Version)?;
        let overlay = session.table(vr::IVROverlay_Version)?;
        let system = session.table::<vr::VR_IVRSystem_FnTable>(vr::IVRSystem_Version)?;
        let scene_pid = call!(apps, GetCurrentSceneProcessId);
        if scene_pid == 0 {
            if !call!(system, IsTrackedDeviceConnected, 0) {
                return Err(Fault::Detach("no_scene_or_HMD_retry_runtime".into()));
            }
            return Err(Fault::Wait("no_scene_process".into()));
        }
        let mut key = [0; vr::k_unMaxApplicationKeyLength as usize];
        let error = call!(apps, GetApplicationKeyByProcessId, scene_pid, key.as_mut_ptr(), key.len() as u32);
        if error != 0 || bytes(&key) != VRCHAT_KEY {
            let reason = format!("scene_not_Steam_VRChat scene_pid={scene_pid} app_key_error={error}");
            return Err(match error {
                0 | vr::EVRApplicationError_VRApplicationError_UnknownApplication |
                vr::EVRApplicationError_VRApplicationError_NoApplication => Fault::Wait(reason),
                vr::EVRApplicationError_VRApplicationError_IPCFailed |
                vr::EVRApplicationError_VRApplicationError_SteamVRIsExiting => Fault::Detach(reason),
                _ => Fault::Fatal(reason),
            });
        }
        let controller = call!(system, GetTrackedDeviceIndexForControllerRole, role);
        let authority = Self { apps, compositor, overlay, system, scene_pid, role, controller };
        authority.check()?;
        let profile = authority.property(vr::ETrackedDeviceProperty_Prop_ControllerType_String)?;
        diagnostics.authority(&authority, &profile);
        if profile != "oculus_touch" {
            return Err(Fault::Fatal(format!("unsupported_controller_type={profile:?} expected=oculus_touch")));
        }
        Ok(authority)
    }

    pub fn check(&self) -> NativeResult<()> {
        let scene = call!(self.apps, GetCurrentSceneProcessId);
        let focus = call!(self.compositor, GetCurrentSceneFocusProcess);
        if scene != self.scene_pid || focus != self.scene_pid {
            return Err(Fault::Wait(format!("VRChat_focus_unknown scene_pid={scene} compositor_focus_pid={focus} expected_pid={}", self.scene_pid)));
        }
        if call!(self.overlay, IsDashboardVisible) {
            return Err(Fault::Wait("dashboard_visible".into()));
        }
        if !call!(self.system, IsTrackedDeviceConnected, 0) {
            return Err(Fault::Wait("HMD_not_connected".into()));
        }
        let controller = call!(self.system, GetTrackedDeviceIndexForControllerRole, self.role);
        if controller == 0 || controller >= vr::k_unMaxTrackedDeviceCount
            || controller != self.controller || !call!(self.system, IsTrackedDeviceConnected, controller) {
            return Err(Fault::Wait("selected_controller_missing_or_changed".into()));
        }
        Ok(())
    }

    pub fn property(&self, property: vr::ETrackedDeviceProperty) -> NativeResult<String> {
        let mut error = 0;
        let mut buf = [0; 256];
        let len = call!(self.system, GetStringTrackedDeviceProperty, self.controller, property,
            buf.as_mut_ptr(), buf.len() as u32, &mut error);
        if error != 0 || len <= 1 || len as usize > buf.len() {
            let reason = format!("controller_property={property} error={error} bytes={len}");
            return Err(match error {
                vr::ETrackedPropertyError_TrackedProp_InvalidDevice |
                vr::ETrackedPropertyError_TrackedProp_NotYetAvailable => Fault::Wait(reason),
                vr::ETrackedPropertyError_TrackedProp_CouldNotContactServer |
                vr::ETrackedPropertyError_TrackedProp_IPCReadFailure => Fault::Detach(reason),
                _ => Fault::Fatal(reason),
            });
        }
        Ok(String::from_utf8_lossy(bytes(&buf)).into_owned())
    }
}

pub fn bytes(buf: &[c_char]) -> &[u8] {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), len) }
}

macro_rules! input_handle {
    ($input:expr, $method:ident, $path:expr) => {{
        let mut handle = 0;
        let error = call!($input, $method, $path.as_ptr().cast_mut(), &mut handle);
        if error != 0 || handle == 0 {
            return Err(input_fault(error, stringify!($method)));
        }
        handle
    }};
}

pub struct Input<'a> {
    pub api: &'a vr::VR_IVRInput_FnTable,
    pub set: vr::VRActiveActionSet_t,
    pub trigger: u64,
    pub grip: u64,
    pub haptic: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Digital {
    Up,
    Down,
    Inactive,
    ReadError(vr::EVRInputError),
    OriginReadError(vr::EVRInputError),
    OriginUnknown,
}

impl<'a> Input<'a> {
    fn source(hand: Hand) -> &'static CStr {
        match hand { Hand::Left => c"/user/hand/left", Hand::Right => c"/user/hand/right" }
    }

    pub fn setup(session: &'a Session, hand: Hand, path: &Path, diagnostics: &mut impl Diagnostics) -> NativeResult<Self> {
        let api = Self::register(session, path, diagnostics)?;
        Self::resolve(api, hand, diagnostics)
    }

    fn register(session: &'a Session, path: &Path, diagnostics: &mut impl Diagnostics) -> NativeResult<&'a vr::VR_IVRInput_FnTable> {
        let api = session.table::<vr::VR_IVRInput_FnTable>(vr::IVRInput_Version)?;
        let manifest = CString::new(path.to_str().ok_or("manifest_path_not_UTF8")?).map_err(|e| e.to_string())?;
        let error = call!(api, SetActionManifestPath, manifest.as_ptr().cast_mut());
        if error != 0 {
            return Err(input_fault(error, "SetActionManifestPath"));
        }
        diagnostics.registered();
        Ok(api)
    }

    fn resolve(api: &'a vr::VR_IVRInput_FnTable, hand: Hand, diagnostics: &mut impl Diagnostics) -> NativeResult<Self> {
        let source = Self::source(hand);
        let set = vr::VRActiveActionSet_t {
            ulActionSet: input_handle!(api, GetActionSetHandle, c"/actions/voice"),
            ulRestrictedToDevice: input_handle!(api, GetInputSourceHandle, source),
            nPriority: 0,
            ..Default::default()
        };
        let trigger = input_handle!(api, GetActionHandle, c"/actions/voice/in/trigger");
        let grip = input_handle!(api, GetActionHandle, c"/actions/voice/in/grip");
        let haptic = input_handle!(api, GetActionHandle, c"/actions/voice/out/haptic");
        let input = Self { api, set, trigger, grip, haptic };
        diagnostics.resolved(&input);
        Ok(input)
    }

    pub fn trigger_haptic(&self, pulse: HapticPulse) -> NativeResult<()> {
        let error = call!(self.api, TriggerHapticVibrationAction, self.haptic, 0.0,
            pulse.duration.as_secs_f32(), pulse.frequency_hz, pulse.amplitude,
            self.set.ulRestrictedToDevice);
        if error != 0 {
            return Err(input_fault(error, "TriggerHapticVibrationAction"));
        }
        Ok(())
    }

    pub fn update(&mut self, controller: u32) -> NativeResult<(Digital, Digital)> {
        let error = call!(self.api, UpdateActionState, &mut self.set,
            size_of::<vr::VRActiveActionSet_t>() as u32, 1);
        if error != 0 {
            return Err(input_fault(error, "UpdateActionState"));
        }
        Ok((self.digital(self.trigger, controller)?, self.digital(self.grip, controller)?))
    }

    fn digital(&self, handle: u64, controller: u32) -> NativeResult<Digital> {
        let mut data = vr::InputDigitalActionData_t::default();
        let error = call!(self.api, GetDigitalActionData, handle, &mut data,
            size_of::<vr::InputDigitalActionData_t>() as u32, self.set.ulRestrictedToDevice);
        if error != 0 {
            return Ok(Digital::ReadError(error));
        }
        if !data.bActive {
            return Ok(Digital::Inactive);
        }
        if data.activeOrigin != 0 {
            let mut origin = vr::InputOriginInfo_t::default();
            let error = call!(self.api, GetOriginTrackedDeviceInfo, data.activeOrigin,
                &mut origin, size_of::<vr::InputOriginInfo_t>() as u32);
            if error != 0 {
                return Ok(Digital::OriginReadError(error));
            }
            if origin.trackedDeviceIndex != controller {
                return Ok(Digital::OriginUnknown);
            }
        } else if data.bState {
            return Ok(Digital::OriginUnknown);
        }
        Ok(if data.bState { Digital::Down } else { Digital::Up })
    }

}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buttons {
    Up,
    Trigger,
    Chord,
    Grip,
}

impl Buttons {
    pub fn from_actions(trigger: Digital, grip: Digital) -> Option<Self> {
        match (trigger, grip) {
            (Digital::Up, Digital::Up) => Some(Self::Up),
            (Digital::Down, Digital::Up) => Some(Self::Trigger),
            (Digital::Down, Digital::Down) => Some(Self::Chord),
            (Digital::Up, Digital::Down) => Some(Self::Grip),
            _ => None,
        }
    }
}

pub struct Attached<'a> {
    manifest: &'a Path,
    session: &'a Session,
    system: &'a vr::VR_IVRSystem_FnTable,
    hand: Hand,
    role: vr::ETrackedControllerRole,
    authority: Option<Authority<'a>>,
    registered: Option<&'a vr::VR_IVRInput_FnTable>,
    pub input: Option<Input<'a>>,
    poses: [vr::TrackedDevicePose_t; vr::k_unMaxTrackedDeviceCount as usize],
}

pub fn controller_role(hand: Hand) -> vr::ETrackedControllerRole {
    match hand {
        Hand::Left => vr::ETrackedControllerRole_TrackedControllerRole_LeftHand,
        Hand::Right => vr::ETrackedControllerRole_TrackedControllerRole_RightHand,
    }
}

impl<'a> Attached<'a> {
    pub fn new(session: &'a Session, hand: Hand, manifest: &'a Path) -> NativeResult<Self> {
        let role = controller_role(hand);
        Ok(Self { session, hand, manifest, role, system: session.table(vr::IVRSystem_Version)?, authority: None,
            registered: None, input: None, poses: [vr::TrackedDevicePose_t::default(); vr::k_unMaxTrackedDeviceCount as usize] })
    }

    fn events(&mut self) -> NativeResult<()> {
        let mut event = vr::VREvent_t::default();
        let mut interrupted = false;
        for _ in 0..64 {
            if !call!(self.system, PollNextEvent, &mut event, size_of::<vr::VREvent_t>() as u32) { break; }
            let kind = event.eventType as vr::EVREventType;
            match kind {
                vr::EVREventType_VREvent_Quit | vr::EVREventType_VREvent_DriverRequestedQuit |
                vr::EVREventType_VREvent_RestartRequested => {
                    if kind == vr::EVREventType_VREvent_Quit { call!(self.system, AcknowledgeQuit_Exiting); }
                    return Err(Fault::Detach("runtime_shutdown".into()));
                }
                vr::EVREventType_VREvent_DashboardActivated | vr::EVREventType_VREvent_SceneApplicationChanged => interrupted = true,
                vr::EVREventType_VREvent_TrackedDeviceDeactivated => {
                    interrupted |= event.trackedDeviceIndex == 0 || self.authority.as_ref().is_some_and(|a| a.controller == event.trackedDeviceIndex);
                }
                _ => {}
            }
        }
        if interrupted && self.authority.take().is_some() { return Err(Fault::Wait("focus_or_device_transition".into())); }
        Ok(())
    }

    pub fn view(&self) -> Option<(u32, Pose, Pose)> {
        let controller = self.authority.as_ref()?.controller;
        let [head, hand] = [0, controller as usize].map(|device| {
            let pose = &self.poses[device];
            pose.bPoseIsValid.then_some(pose.mDeviceToAbsoluteTracking.m)
        });
        Some((controller, head?, hand?))
    }

    pub fn frame(&mut self, diagnostics: &mut impl Diagnostics) -> NativeResult<((bool, bool), Option<f32>)> {
        self.events()?;
        if self.authority.is_none() { self.authority = Some(Authority::establish(self.session, self.role, diagnostics)?); }
        if self.registered.is_none() { self.registered = Some(Input::register(self.session, self.manifest, diagnostics)?); }
        if self.input.is_none() { self.input = Some(Input::resolve(self.registered.unwrap(), self.hand, diagnostics)?); }
        let auth = self.authority.as_ref().unwrap();
        let input = self.input.as_mut().unwrap();
        let before = Instant::now();
        if let Err(e) = auth.check() { self.authority = None; return Err(e); }
        let digital = input.update(auth.controller)?;
        let len = auth.controller as usize + 1;
        call!(self.system, GetDeviceToAbsoluteTrackingPose,
            vr::ETrackingUniverseOrigin_TrackingUniverseStanding, 0., self.poses.as_mut_ptr(), len as u32);
        let head = &self.poses[0];
        let ctrl = &self.poses[len - 1];
        if let Err(e) = auth.check() { self.authority = None; return Err(e); }
        if before.elapsed() >= MAX_GAP { return Err(Fault::Wait("slow_frame".into())); }
        if !head.bDeviceIsConnected || !ctrl.bDeviceIsConnected {
            self.authority = None;
            return Err(Fault::Wait("sampled_device_disconnected".into()));
        }
        let tracked = |p: &vr::TrackedDevicePose_t| p.bPoseIsValid && p.eTrackingResult == vr::ETrackingResult_TrackingResult_Running_OK;
        let distance = if tracked(head) && tracked(ctrl) {
            temple_distance_m(self.hand, head.mDeviceToAbsoluteTracking.m, ctrl.mDeviceToAbsoluteTracking.m)
        } else { None };
        let buttons = match Buttons::from_actions(digital.0, digital.1) {
            Some(Buttons::Up) => NEUTRAL,
            Some(Buttons::Trigger) => (true, false),
            Some(Buttons::Grip) => (false, true),
            Some(Buttons::Chord) => (true, true),
            None => {
                for observation in [digital.0, digital.1] {
                    let fault = match observation {
                        Digital::ReadError(e) => input_fault(e, "GetDigitalActionData"),
                        Digital::OriginReadError(vr::EVRInputError_VRInputError_InvalidHandle) => continue,
                        Digital::OriginReadError(e) => input_fault(e, "GetOriginTrackedDeviceInfo"),
                        _ => continue,
                    };
                    if !matches!(fault, Fault::Wait(_)) { return Err(fault); }
                }
                return Err(Fault::Wait(format!("action_unavailable trigger={:?} grip={:?}", digital.0, digital.1)));
            }
        };
        Ok((buttons, distance))
    }
}
impl From<io::Error> for Fault {
    fn from(e: io::Error) -> Self { Self::Fatal(e.to_string()) }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_server_can_be_retried_but_installation_and_manifest_errors_are_terminal() {
        assert!(matches!(init_fault(vr::EVRInitError_VRInitError_Init_NoServerForBackgroundApp, "attach"), Fault::Detach(_)));
        assert!(matches!(init_fault(vr::EVRInitError_VRInitError_Init_InstallationCorrupt, "attach"), Fault::Fatal(_)));
        assert!(matches!(input_fault(vr::EVRInputError_VRInputError_NoData, "update"), Fault::Wait(_)));
        assert!(matches!(input_fault(vr::EVRInputError_VRInputError_MismatchedActionManifest, "register"), Fault::Fatal(_)));
    }

    #[test]
    fn passive_updates_restrict_both_actions_to_the_selected_controller_origin() {
        unsafe extern "C" fn handle(path: *mut c_char, result: *mut u64) -> vr::EVRInputError {
            *result = match CStr::from_ptr(path).to_bytes() {
                b"/actions/voice" => 1,
                b"/actions/voice/in/trigger" => 2,
                b"/actions/voice/in/grip" => 3,
                b"/actions/voice/out/haptic" => 6,
                b"/user/hand/left" => 4,
                b"/user/hand/right" => 5,
                _ => return vr::EVRInputError_VRInputError_NameNotFound,
            };
            0
        }
        unsafe extern "C" fn update(set: *mut vr::VRActiveActionSet_t, size: u32, count: u32) -> vr::EVRInputError {
            if size as usize == size_of::<vr::VRActiveActionSet_t>() && count == 1
                && (*set).ulActionSet == 1 && matches!((*set).ulRestrictedToDevice, 4 | 5)
                && (*set).nPriority == 0 { 0 } else { vr::EVRInputError_VRInputError_InvalidParam }
        }
        unsafe extern "C" fn digital(action: u64, data: *mut vr::InputDigitalActionData_t, size: u32, source: u64) -> vr::EVRInputError {
            if size as usize != size_of::<vr::InputDigitalActionData_t>() || !matches!(action, 2 | 3) || !matches!(source, 4 | 5) {
                return vr::EVRInputError_VRInputError_InvalidParam;
            }
            (*data).bState = true;
            (*data).bActive = true;
            (*data).activeOrigin = source;
            0
        }
        unsafe extern "C" fn origin(source: u64, info: *mut vr::InputOriginInfo_t, size: u32) -> vr::EVRInputError {
            if size as usize != size_of::<vr::InputOriginInfo_t>() { return vr::EVRInputError_VRInputError_InvalidParam; }
            (*info).trackedDeviceIndex = source as u32;
            0
        }
        let api = vr::VR_IVRInput_FnTable { GetActionSetHandle: Some(handle), GetActionHandle: Some(handle),
            GetInputSourceHandle: Some(handle), UpdateActionState: Some(update), GetDigitalActionData: Some(digital),
            GetOriginTrackedDeviceInfo: Some(origin), ..Default::default() };
        for (hand, selected, other) in [(Hand::Left, 4, 5), (Hand::Right, 5, 4)] {
            let mut input = Input::resolve(&api, hand, &mut ()).unwrap();
            assert_eq!(input.update(selected).unwrap(), (Digital::Down, Digital::Down));
            assert_eq!(input.update(other).unwrap(), (Digital::OriginUnknown, Digital::OriginUnknown));
        }
    }

    #[test]
    fn haptic_trigger_uses_the_resolved_action_and_selected_hand_source() {
        use std::sync::Mutex as StdMutex;
        static CALLS: StdMutex<Vec<(u64, f32, f32, f32, f32, u64)>> = StdMutex::new(Vec::new());
        unsafe extern "C" fn handle(path: *mut c_char, result: *mut u64) -> vr::EVRInputError {
            *result = match CStr::from_ptr(path).to_bytes() {
                b"/actions/voice" => 1,
                b"/actions/voice/in/trigger" => 2,
                b"/actions/voice/in/grip" => 3,
                b"/actions/voice/out/haptic" => 6,
                b"/user/hand/left" => 4,
                b"/user/hand/right" => 5,
                _ => return vr::EVRInputError_VRInputError_NameNotFound,
            };
            0
        }
        unsafe extern "C" fn trigger(
            action: u64, start: f32, duration: f32, frequency: f32, amplitude: f32, source: u64,
        ) -> vr::EVRInputError {
            if action == 0 {
                return vr::EVRInputError_VRInputError_InvalidHandle;
            }
            CALLS.lock().unwrap().push((action, start, duration, frequency, amplitude, source));
            0
        }
        let api = vr::VR_IVRInput_FnTable {
            GetActionSetHandle: Some(handle),
            GetActionHandle: Some(handle),
            GetInputSourceHandle: Some(handle),
            TriggerHapticVibrationAction: Some(trigger),
            ..Default::default()
        };
        CALLS.lock().unwrap().clear();
        for (hand, source) in [(Hand::Left, 4), (Hand::Right, 5)] {
            let input = Input::resolve(&api, hand, &mut ()).unwrap();
            input.trigger_haptic(HapticPulse::SOFT).unwrap();
            let expected = (
                6,
                0.0,
                HapticPulse::SOFT.duration.as_secs_f32(),
                HapticPulse::SOFT.frequency_hz,
                HapticPulse::SOFT.amplitude,
                source,
            );
            assert_eq!(CALLS.lock().unwrap().pop(), Some(expected));
        }
        let mut input = Input::resolve(&api, Hand::Left, &mut ()).unwrap();
        input.haptic = 0;
        assert!(matches!(input.trigger_haptic(HapticPulse::SOFT), Err(Fault::Fatal(_))));
    }
}
