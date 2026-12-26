use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
    PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetProcessInformation,
};

static CONTAINED: AtomicBool = AtomicBool::new(false);

pub(crate) fn end_children_with_this_process() -> io::Result<()> {
    if CONTAINED.load(Ordering::Relaxed) {
        return Ok(());
    }
    unsafe {
        let job = CreateJobObjectW(None, None)?;
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let contained = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        )
        .and_then(|()| AssignProcessToJobObject(job, GetCurrentProcess()));
        if let Err(error) = contained {
            let _ = CloseHandle(job);
            return Err(error.into());
        }
    }
    CONTAINED.store(true, Ordering::Relaxed);
    Ok(())
}

pub(crate) fn run_at_full_speed() {
    let never_throttle = |kinds| {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: kinds,
            StateMask: 0,
        };
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                (&raw const state).cast(),
                size_of_val(&state) as u32,
            )
        }
    };
    let speed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    if never_throttle(speed | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION).is_err() {
        let _ = never_throttle(speed);
    }
}
