#![cfg(windows)]

use std::{
    env,
    ffi::{c_char, c_void, CStr, CString},
    io::{BufRead, BufReader, Write},
    mem::size_of,
    net::{Shutdown, TcpStream},
    ptr,
    sync::{Mutex, OnceLock},
    thread,
};

use openvr_sys as vr;
use puripuly_heart_overlay::photo::interaction::{compose, valid_transform, Transform, IDENTITY};
use serde_json::{json, Value};

const PROVIDER: &CStr = c"IServerTrackedDeviceProvider_004";
const DEVICE: &CStr = c"ITrackedDeviceServerDriver_005";
const HOST: &CStr = c"IVRServerDriverHost_006";
const PROPERTIES: &CStr = c"IVRProperties_001";
const INPUT: &CStr = c"IVRDriverInput_004";
const HANDS: [&str; 2] = ["left", "right"];
const NO_DEVICE: u32 = u32::MAX;

#[repr(C)]
struct Object<T: 'static> {
    vtable: &'static T,
}

macro_rules! invoke {
    ($object:expr, $method:ident $(, $arg:expr)*) => {{
        let object = $object;
        ((*object).vtable.$method)(object $(, $arg)*)
    }};
}

#[repr(C)]
struct ContextTable {
    interface:
        unsafe extern "system" fn(*const Object<Self>, *const c_char, *mut i32) -> *mut c_void,
    handle: unsafe extern "system" fn(*const Object<Self>) -> u64,
}

#[repr(C)]
struct HostTable {
    device_added:
        unsafe extern "system" fn(*const Object<Self>, *const c_char, i32, *const Device) -> bool,
    pose_updated: unsafe extern "system" fn(*const Object<Self>, u32, *const DriverPose, u32),
    vsync: usize,
    vendor_event: usize,
    exiting: usize,
    next_event: unsafe extern "system" fn(*const Object<Self>, *mut vr::VREvent_t, u32) -> bool,
    raw_poses:
        unsafe extern "system" fn(*const Object<Self>, f32, *mut vr::TrackedDevicePose_t, u32),
}

#[repr(C)]
struct PropertyWrite {
    property: i32,
    kind: i32,
    set_error: i32,
    buffer: *const c_void,
    size: u32,
    tag: u32,
    error: i32,
}

#[repr(C)]
struct PropertiesTable {
    read: usize,
    write: unsafe extern "system" fn(*const Object<Self>, u64, *mut PropertyWrite, u32) -> i32,
    error_name: usize,
    container: unsafe extern "system" fn(*const Object<Self>, u32) -> u64,
}

#[repr(C)]
struct InputTable {
    create_boolean:
        unsafe extern "system" fn(*const Object<Self>, u64, *const c_char, *mut u64) -> i32,
    update_boolean: unsafe extern "system" fn(*const Object<Self>, u64, bool, f64) -> i32,
    create_scalar: unsafe extern "system" fn(
        *const Object<Self>,
        u64,
        *const c_char,
        *mut u64,
        i32,
        i32,
    ) -> i32,
    update_scalar: unsafe extern "system" fn(*const Object<Self>, u64, f32, f64) -> i32,
    create_haptic:
        unsafe extern "system" fn(*const Object<Self>, u64, *const c_char, *mut u64) -> i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DriverPose {
    time_offset: f64,
    world_rotation: [f64; 4],
    world_translation: [f64; 3],
    head_rotation: [f64; 4],
    head_translation: [f64; 3],
    position: [f64; 3],
    velocity: [f64; 3],
    acceleration: [f64; 3],
    rotation: [f64; 4],
    angular_velocity: [f64; 3],
    angular_acceleration: [f64; 3],
    result: i32,
    valid: bool,
    drifts: bool,
    head_model: bool,
    connected: bool,
}

fn driver_pose(pose: Option<Transform>) -> DriverPose {
    let m = pose.unwrap_or(IDENTITY);
    DriverPose {
        time_offset: 0.0,
        world_rotation: [1.0, 0.0, 0.0, 0.0],
        world_translation: [0.0; 3],
        head_rotation: [1.0, 0.0, 0.0, 0.0],
        head_translation: [0.0; 3],
        position: m.map(|row| row[3] as f64),
        velocity: [0.0; 3],
        acceleration: [0.0; 3],
        rotation: quaternion(m),
        angular_velocity: [0.0; 3],
        angular_acceleration: [0.0; 3],
        result: if pose.is_some() {
            vr::ETrackingResult_TrackingResult_Running_OK
        } else {
            vr::ETrackingResult_TrackingResult_Running_OutOfRange
        } as i32,
        valid: pose.is_some(),
        drifts: false,
        head_model: false,
        connected: true,
    }
}

fn quaternion(m: Transform) -> [f64; 4] {
    let m = m.map(|row| row.map(f64::from));
    let [w, x, y, z] = [
        1.0 + m[0][0] + m[1][1] + m[2][2],
        1.0 + m[0][0] - m[1][1] - m[2][2],
        1.0 - m[0][0] + m[1][1] - m[2][2],
        1.0 - m[0][0] - m[1][1] + m[2][2],
    ];
    let q = if w >= x && w >= y && w >= z {
        [w, m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]]
    } else if x >= y && x >= z {
        [m[2][1] - m[1][2], x, m[0][1] + m[1][0], m[0][2] + m[2][0]]
    } else if y >= z {
        [m[0][2] - m[2][0], m[0][1] + m[1][0], y, m[1][2] + m[2][1]]
    } else {
        [m[1][0] - m[0][1], m[0][2] + m[2][0], m[1][2] + m[2][1], z]
    };
    let length = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / length)
}

#[derive(Clone, Copy, Default)]
struct HandState {
    pose: Option<Transform>,
    trigger: f32,
    grip: f32,
}

#[derive(Default)]
struct Shared {
    hands: [HandState; 2],
    sequence: u64,
    applied: u64,
}

#[repr(C)]
struct Device {
    vtable: &'static DeviceTable,
    hand: usize,
    active: Mutex<Active>,
}

struct Active {
    id: u32,
    container: u64,
    inputs: [(u64, u64); 2],
}

#[repr(C)]
struct DeviceTable {
    activate: unsafe extern "system" fn(*const Device, u32) -> i32,
    deactivate: unsafe extern "system" fn(*const Device),
    standby: unsafe extern "system" fn(*const Device),
    component: unsafe extern "system" fn(*const Device, *const c_char) -> *mut c_void,
    debug: unsafe extern "system" fn(*const Device, *const c_char, *mut c_char, u32),
    pose: unsafe extern "system" fn(*const Device, *mut DriverPose) -> *mut DriverPose,
}

static DEVICE_TABLE: DeviceTable = DeviceTable {
    activate,
    deactivate,
    standby: device_standby,
    component,
    debug,
    pose: device_pose,
};

static DEVICES: [Device; 2] = [device(0), device(1)];

const fn device(hand: usize) -> Device {
    Device {
        vtable: &DEVICE_TABLE,
        hand,
        active: Mutex::new(Active {
            id: NO_DEVICE,
            container: 0,
            inputs: [(0, 0); 2],
        }),
    }
}

struct Driver {
    host: *const Object<HostTable>,
    properties: *const Object<PropertiesTable>,
    input: *const Object<InputTable>,
    shared: Mutex<Shared>,
    output: Mutex<TcpStream>,
    reader: Mutex<Option<thread::JoinHandle<()>>>,
}

unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

static DRIVER: OnceLock<Driver> = OnceLock::new();

impl Driver {
    fn emit(&self, value: Value) {
        let mut output = self.output.lock().unwrap();
        let _ = writeln!(output, "{value}");
    }

    unsafe fn string(&self, container: u64, property: i32, value: &str) -> i32 {
        let value = CString::new(value).unwrap();
        self.write(
            container,
            property,
            value.as_ptr().cast(),
            value.as_bytes_with_nul().len() as u32,
            5,
        )
    }

    unsafe fn write(
        &self,
        container: u64,
        property: i32,
        buffer: *const c_void,
        size: u32,
        tag: u32,
    ) -> i32 {
        let mut write = PropertyWrite {
            property,
            kind: 0,
            set_error: 0,
            buffer,
            size,
            tag,
            error: 0,
        };
        let error = invoke!(self.properties, write, container, &mut write, 1);
        if error != 0 {
            error
        } else {
            write.error
        }
    }

    unsafe fn hand_pose(&self, state: HandState) -> DriverPose {
        let mut head = vr::TrackedDevicePose_t::default();
        invoke!(self.host, raw_poses, 0.0, &mut head, 1);
        let world = state
            .pose
            .filter(|_| head.bPoseIsValid)
            .map(|pose| compose(head.mDeviceToAbsoluteTracking.m, pose));
        driver_pose(world)
    }
}

unsafe extern "system" fn activate(device: *const Device, id: u32) -> i32 {
    let device = &*device;
    let driver = DRIVER.get().unwrap();
    let container = invoke!(driver.properties, container, id);
    let hand = HANDS[device.hand];
    let mut errors = Vec::new();
    for (property, value) in [
        (
            vr::ETrackedDeviceProperty_Prop_TrackingSystemName_String,
            "null".to_owned(),
        ),
        (
            vr::ETrackedDeviceProperty_Prop_ManufacturerName_String,
            "Oculus".to_owned(),
        ),
        (
            vr::ETrackedDeviceProperty_Prop_ModelNumber_String,
            format!("PuriNull {hand}"),
        ),
        (
            vr::ETrackedDeviceProperty_Prop_RenderModelName_String,
            format!("oculus_quest_pro_controller_{hand}"),
        ),
        (
            vr::ETrackedDeviceProperty_Prop_ControllerType_String,
            "oculus_touch".to_owned(),
        ),
        (
            vr::ETrackedDeviceProperty_Prop_InputProfilePath_String,
            "{oculus}/input/touch_profile.json".to_owned(),
        ),
    ] {
        errors.push(driver.string(container, property as i32, &value));
    }
    let role = if device.hand == 0 {
        vr::ETrackedControllerRole_TrackedControllerRole_LeftHand
    } else {
        vr::ETrackedControllerRole_TrackedControllerRole_RightHand
    } as i32;
    errors.push(driver.write(
        container,
        vr::ETrackedDeviceProperty_Prop_ControllerRoleHint_Int32 as i32,
        (&role as *const i32).cast(),
        size_of::<i32>() as u32,
        2,
    ));
    let mut active = device.active.lock().unwrap();
    active.id = id;
    active.container = container;
    for (index, name) in ["trigger", "grip"].into_iter().enumerate() {
        let (mut value, mut touch) = (0, 0);
        let path = CString::new(format!("/input/{name}/value")).unwrap();
        errors.push(invoke!(
            driver.input,
            create_scalar,
            container,
            path.as_ptr(),
            &mut value,
            0,
            0
        ));
        let path = CString::new(format!("/input/{name}/touch")).unwrap();
        errors.push(invoke!(
            driver.input,
            create_boolean,
            container,
            path.as_ptr(),
            &mut touch
        ));
        active.inputs[index] = (value, touch);
    }
    let mut haptic = 0;
    errors.push(invoke!(
        driver.input,
        create_haptic,
        container,
        c"/output/haptic".as_ptr(),
        &mut haptic
    ));
    driver.emit(json!({"event": "activated", "hand": hand, "device": id, "errors": errors}));
    0
}

unsafe extern "system" fn deactivate(device: *const Device) {
    (*device).active.lock().unwrap().id = NO_DEVICE;
}

unsafe extern "system" fn device_standby(_: *const Device) {}

unsafe extern "system" fn component(_: *const Device, _: *const c_char) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "system" fn debug(
    _: *const Device,
    _: *const c_char,
    buffer: *mut c_char,
    size: u32,
) {
    if size > 0 && !buffer.is_null() {
        *buffer = 0;
    }
}

unsafe extern "system" fn device_pose(
    device: *const Device,
    out: *mut DriverPose,
) -> *mut DriverPose {
    let driver = DRIVER.get().unwrap();
    let state = driver.shared.lock().unwrap().hands[(*device).hand];
    out.write(driver.hand_pose(state));
    out
}

type Provider = Object<ProviderTable>;

#[repr(C)]
struct ProviderTable {
    init: unsafe extern "system" fn(*const Provider, *const Object<ContextTable>) -> i32,
    cleanup: unsafe extern "system" fn(*const Provider),
    versions: unsafe extern "system" fn(*const Provider) -> *const *const c_char,
    frame: unsafe extern "system" fn(*const Provider),
    blocks_standby: unsafe extern "system" fn(*const Provider) -> bool,
    standby: unsafe extern "system" fn(*const Provider),
    resume: unsafe extern "system" fn(*const Provider),
}

static PROVIDER_TABLE: ProviderTable = ProviderTable {
    init,
    cleanup,
    versions,
    frame,
    blocks_standby,
    standby: provider_idle,
    resume: provider_idle,
};

static PROVIDER_OBJECT: Provider = Object {
    vtable: &PROVIDER_TABLE,
};

struct Versions([*const c_char; 3]);
unsafe impl Sync for Versions {}
static VERSIONS: Versions = Versions([DEVICE.as_ptr(), PROVIDER.as_ptr(), ptr::null()]);

unsafe extern "system" fn versions(_: *const Provider) -> *const *const c_char {
    VERSIONS.0.as_ptr()
}

unsafe extern "system" fn blocks_standby(_: *const Provider) -> bool {
    true
}

unsafe extern "system" fn provider_idle(_: *const Provider) {}

unsafe extern "system" fn cleanup(_: *const Provider) {
    if let Some(driver) = DRIVER.get() {
        let _ = driver.output.lock().unwrap().shutdown(Shutdown::Both);
        if let Some(reader) = driver.reader.lock().unwrap().take() {
            let _ = reader.join();
        }
    }
}

unsafe extern "system" fn init(_: *const Provider, context: *const Object<ContextTable>) -> i32 {
    let failed = vr::EVRInitError_VRInitError_Driver_Failed as i32;
    let Some(stream) = env::var("PURI_NULL_CONTROLLERS")
        .ok()
        .and_then(|port| port.parse().ok())
        .and_then(|port: u16| TcpStream::connect(("127.0.0.1", port)).ok())
    else {
        return failed;
    };
    let _ = stream.set_nodelay(true);
    let Ok(reader) = stream.try_clone() else {
        return failed;
    };
    let interface = |name: &CStr| {
        let mut error = 0;
        let found = invoke!(context, interface, name.as_ptr(), &mut error);
        if error == 0 {
            found
        } else {
            ptr::null_mut()
        }
    };
    let [host, properties, input] = [HOST, PROPERTIES, INPUT].map(interface);
    if host.is_null() || properties.is_null() || input.is_null() {
        return failed;
    }
    let fresh = DRIVER.set(Driver {
        host: host.cast(),
        properties: properties.cast(),
        input: input.cast(),
        shared: Mutex::default(),
        output: Mutex::new(stream),
        reader: Mutex::new(None),
    });
    if fresh.is_err() {
        return failed;
    }
    let driver = DRIVER.get().unwrap();
    for device in &DEVICES {
        let serial = CString::new(format!("PuriNull-{}", HANDS[device.hand])).unwrap();
        let class = vr::ETrackedDeviceClass_TrackedDeviceClass_Controller as i32;
        if !invoke!(driver.host, device_added, serial.as_ptr(), class, device) {
            return failed;
        }
    }
    *driver.reader.lock().unwrap() = Some(thread::spawn(move || receive(driver, reader)));
    0
}

fn receive(driver: &Driver, stream: TcpStream) {
    for line in BufReader::new(stream).lines() {
        let Ok(value) = line
            .map_err(|_| ())
            .and_then(|line| serde_json::from_str::<Value>(&line).map_err(|_| ()))
        else {
            break;
        };
        let mut shared = driver.shared.lock().unwrap();
        for (index, hand) in HANDS.into_iter().enumerate() {
            let state = &value[hand];
            let axis = |name: &str| state[name].as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
            shared.hands[index] = HandState {
                pose: serde_json::from_value::<Transform>(state["pose"].clone())
                    .ok()
                    .filter(|pose| valid_transform(*pose)),
                trigger: axis("trigger"),
                grip: axis("grip"),
            };
        }
        shared.sequence = value["sequence"].as_u64().unwrap_or(0);
    }
    driver.shared.lock().unwrap().hands = Default::default();
}

unsafe extern "system" fn frame(_: *const Provider) {
    let Some(driver) = DRIVER.get() else { return };
    let (hands, applied) = {
        let mut shared = driver.shared.lock().unwrap();
        let fresh = shared.applied != shared.sequence;
        shared.applied = shared.sequence;
        (shared.hands, fresh.then_some(shared.sequence))
    };
    for device in &DEVICES {
        let active = device.active.lock().unwrap();
        if active.id == NO_DEVICE {
            continue;
        }
        let state = hands[device.hand];
        let pose = driver.hand_pose(state);
        invoke!(
            driver.host,
            pose_updated,
            active.id,
            &pose,
            size_of::<DriverPose>() as u32
        );
        for ((value, touch), amount) in active.inputs.into_iter().zip([state.trigger, state.grip]) {
            invoke!(driver.input, update_scalar, value, amount, 0.0);
            invoke!(driver.input, update_boolean, touch, amount > 0.0, 0.0);
        }
    }
    if let Some(sequence) = applied {
        driver.emit(json!({"event": "applied", "sequence": sequence}));
    }
    let mut event = vr::VREvent_t::default();
    while invoke!(
        driver.host,
        next_event,
        &mut event,
        size_of::<vr::VREvent_t>() as u32
    ) {
        if event.eventType != vr::EVREventType_VREvent_Input_HapticVibration as u32 {
            continue;
        }
        let haptic = event.data.hapticVibration;
        let Some(device) = DEVICES
            .iter()
            .find(|device| device.active.lock().unwrap().container == haptic.containerHandle)
        else {
            continue;
        };
        driver.emit(json!({
            "event": "haptic",
            "hand": HANDS[device.hand],
            "duration_s": haptic.fDurationSeconds,
            "frequency_hz": haptic.fFrequency,
            "amplitude": haptic.fAmplitude,
        }));
    }
}

#[no_mangle]
unsafe extern "C" fn HmdDriverFactory(name: *const c_char, error: *mut i32) -> *const c_void {
    let known = !name.is_null() && CStr::from_ptr(name) == PROVIDER;
    if !error.is_null() {
        *error = if known {
            0
        } else {
            vr::EVRInitError_VRInitError_Init_InterfaceNotFound as i32
        };
    }
    if known {
        (&PROVIDER_OBJECT as *const Provider).cast()
    } else {
        ptr::null()
    }
}
