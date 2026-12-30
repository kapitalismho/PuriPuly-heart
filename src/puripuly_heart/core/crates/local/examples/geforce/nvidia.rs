use libloading::Library;
use serde_json::{Value, json};
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: u32,
    memory: u32,
}

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

type Device = *mut c_void;
type Read<T> = unsafe extern "C" fn(Device, *mut T) -> i32;
type Clock = unsafe extern "C" fn(Device, u32, *mut u32) -> i32;

pub struct Meter {
    library: Library,
    device: Device,
    pub driver: Option<String>,
    utilization: Option<Read<Utilization>>,
    memory: Option<Read<Memory>>,
    state: Option<Read<u32>>,
    clock: Option<Clock>,
}

fn text(buffer: &[c_char]) -> Option<String> {
    CStr::from_bytes_until_nul(bytemuck::cast_slice(buffer))
        .ok()?
        .to_str()
        .ok()
        .map(str::to_owned)
}

impl Meter {
    pub fn open(name: &str) -> Option<Self> {
        let system = PathBuf::from(std::env::var_os("SystemRoot")?).join("System32");
        unsafe {
            let library = Library::new(system.join("nvml.dll")).ok()?;
            let init = library
                .get::<unsafe extern "C" fn() -> i32>(b"nvmlInit_v2")
                .ok()?;
            if init() != 0 {
                return None;
            }
            let mut meter = Self {
                utilization: library
                    .get(b"nvmlDeviceGetUtilizationRates")
                    .ok()
                    .map(|f| *f),
                memory: library.get(b"nvmlDeviceGetMemoryInfo").ok().map(|f| *f),
                state: library.get(b"nvmlDeviceGetPowerState").ok().map(|f| *f),
                clock: library.get(b"nvmlDeviceGetClockInfo").ok().map(|f| *f),
                library,
                device: std::ptr::null_mut(),
                driver: None,
            };
            let lib = &meter.library;
            let count = lib
                .get::<unsafe extern "C" fn(*mut u32) -> i32>(b"nvmlDeviceGetCount_v2")
                .ok()?;
            let get = lib
                .get::<unsafe extern "C" fn(u32, *mut Device) -> i32>(
                    b"nvmlDeviceGetHandleByIndex_v2",
                )
                .ok()?;
            let describe = lib
                .get::<unsafe extern "C" fn(Device, *mut c_char, u32) -> i32>(b"nvmlDeviceGetName")
                .ok()?;
            let mut n = 0;
            if count(&mut n) != 0 {
                return None;
            }
            let mut buf = [0; 128];
            for i in 0..n {
                let mut device = std::ptr::null_mut();
                if get(i, &mut device) == 0
                    && describe(device, buf.as_mut_ptr(), 128) == 0
                    && text(&buf)?.eq_ignore_ascii_case(name)
                {
                    if !meter.device.is_null() {
                        return None;
                    }
                    meter.device = device;
                }
            }
            if meter.device.is_null() {
                return None;
            }
            if let Ok(version) = lib
                .get::<unsafe extern "C" fn(*mut c_char, u32) -> i32>(b"nvmlSystemGetDriverVersion")
                && version(buf.as_mut_ptr(), 128) == 0
            {
                meter.driver = text(&buf);
            }
            Some(meter)
        }
    }

    pub fn sample(&self) -> Value {
        fn read<T: Default>(device: Device, f: Option<Read<T>>) -> Option<T> {
            let mut value = T::default();
            (unsafe { f?(device, &mut value) } == 0).then_some(value)
        }
        let clock = |kind| -> Option<u32> {
            let mut mhz = 0;
            (unsafe { self.clock?(self.device, kind, &mut mhz) } == 0).then_some(mhz)
        };
        let mem = read(self.device, self.memory);
        json!({"gpu_percent":read(self.device, self.utilization).map(|u|u.gpu),
            "graphics_mhz":clock(0), "memory_mhz":clock(2), "pstate":read(self.device, self.state),
            "free_bytes":mem.as_ref().map(|m|m.free), "used_bytes":mem.map(|m|m.used)})
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        unsafe {
            if let Ok(shutdown) = self
                .library
                .get::<unsafe extern "C" fn() -> i32>(b"nvmlShutdown")
            {
                shutdown();
            }
        }
    }
}
