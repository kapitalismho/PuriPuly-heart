use super::Result;
use puripuly_heart_overlay::CaptionRenderer;
use serde_json::{json, Value};
use std::{cell::Cell, time::Instant};
use windows::{
    core::{Interface, BOOL},
    Win32::{
        Foundation::{FILETIME, HANDLE, S_FALSE},
        Graphics::Direct3D11::*,
        System::Threading::{GetCurrentProcess, GetCurrentThread, GetProcessTimes},
    },
};

pub(super) struct Sample {
    at: Instant,
    process_ticks: Option<u64>,
    thread_cycles: Option<u64>,
}

impl Sample {
    pub(super) fn now() -> Self {
        windows_core::link!("kernel32.dll" "system" fn QueryThreadCycleTime(thread: HANDLE, cycles: *mut u64) -> BOOL);
        let mut cycles = 0;
        let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        let at = Instant::now();
        let thread_cycles = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) }
            .as_bool()
            .then_some(cycles);
        let process_ticks = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            )
        }
        .ok()
        .map(|()| ticks(kernel) + ticks(user));
        Self {
            at,
            process_ticks,
            thread_cycles,
        }
    }

    pub(super) fn elapsed(&self) -> Value {
        let after = Sample::now();
        let delta = |end: Option<u64>, start: Option<u64>| end?.checked_sub(start?);
        json!({
            "cpu_us": delta(after.process_ticks, self.process_ticks).map(|t| t as f64 / 10.0),
            "cpu_cycles": delta(after.thread_cycles, self.thread_cycles),
            "wall_us": (after.at - self.at).as_secs_f64() * 1e6,
        })
    }
}

pub struct Costs {
    context: ID3D11DeviceContext,
    disjoint: ID3D11Query,
    start: ID3D11Query,
    stop: ID3D11Query,
    before: Cell<Option<Sample>>,
}

impl Costs {
    pub fn new(renderer: &CaptionRenderer) -> Result<Self> {
        let primary = renderer
            .viewport_images()
            .into_iter()
            .find(|(name, _)| *name == "primary")
            .ok_or("missing initial output")?
            .1;
        let device = unsafe { primary.GetDevice()? };
        let query = |kind| -> Result<ID3D11Query> {
            let mut result = None;
            let desc = D3D11_QUERY_DESC {
                Query: kind,
                MiscFlags: 0,
            };
            unsafe { device.CreateQuery(&desc, Some(&mut result))? };
            result.ok_or_else(|| "missing D3D11 timing query".into())
        };
        Ok(Self {
            context: unsafe { device.GetImmediateContext()? },
            disjoint: query(D3D11_QUERY_TIMESTAMP_DISJOINT)?,
            start: query(D3D11_QUERY_TIMESTAMP)?,
            stop: query(D3D11_QUERY_TIMESTAMP)?,
            before: Cell::new(None),
        })
    }

    pub fn begin(&self) {
        self.before.set(Some(Sample::now()));
        unsafe {
            self.context.Begin(&self.disjoint);
            self.context.End(&self.start);
        }
    }

    pub fn end(&self) {
        unsafe {
            self.context.End(&self.stop);
            self.context.End(&self.disjoint);
        }
    }

    unsafe fn data<T: Default>(&self, query: &ID3D11Query) -> Result<Option<T>> {
        let mut value = T::default();
        let status = unsafe {
            (self.context.vtable().GetData)(
                self.context.as_raw(),
                query.as_raw(),
                std::ptr::from_mut(&mut value).cast(),
                std::mem::size_of::<T>() as u32,
                D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
            )
        };
        status.ok()?;
        Ok((status != S_FALSE).then_some(value))
    }

    fn gpu_time(&self) -> Result<(Option<f64>, &'static str)> {
        let clock = unsafe { self.data::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(&self.disjoint)? };
        let Some(clock) = clock else {
            return Ok((None, "pending"));
        };
        if clock.Disjoint.as_bool() {
            return Ok((None, "disjoint"));
        }
        if clock.Frequency == 0 {
            return Ok((None, "invalid_frequency"));
        }
        let start = unsafe { self.data::<u64>(&self.start)? };
        let stop = unsafe { self.data::<u64>(&self.stop)? };
        let (Some(start), Some(stop)) = (start, stop) else {
            return Ok((None, "pending"));
        };
        let Some(delta) = stop.checked_sub(start) else {
            return Ok((None, "reversed"));
        };
        Ok((Some(delta as f64 * 1e6 / clock.Frequency as f64), "ok"))
    }

    pub fn finish(&self) -> Result<Value> {
        let mut cost = self
            .before
            .take()
            .ok_or("missing frame cost baseline")?
            .elapsed();
        let (gpu_us, gpu_status) = self.gpu_time()?;
        cost["gpu_us"] = json!(gpu_us);
        cost["gpu_status"] = json!(gpu_status);
        Ok(cost)
    }
}
