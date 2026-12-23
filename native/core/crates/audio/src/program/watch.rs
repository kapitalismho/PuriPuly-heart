use std::time::{Duration, Instant};

use windows::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, HANDLE, STILL_ACTIVE, WAIT_OBJECT_0,
};
use windows::Win32::System::Threading::{
    GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
    WaitForSingleObject,
};
use windows::core::{Error, Owned, Result};

use super::Instance;
use super::table::{listed, started};

const LOOK_EVERY: Duration = Duration::from_millis(50);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gone {
    Exited,
    Replaced,
    Unknown(Error),
}

impl From<Error> for Gone {
    fn from(error: Error) -> Self {
        Self::Unknown(error)
    }
}

pub struct Watch {
    pid: u32,
    process: Owned<HANDLE>,
    waits: bool,
    looked: Instant,
}

unsafe impl Send for Watch {}

impl Watch {
    pub fn open(instance: Instance) -> std::result::Result<Self, Gone> {
        let open = |access| unsafe { OpenProcess(access, false, instance.pid) };
        let (process, waits) = match open(PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION) {
            Err(error) if error.code() == ERROR_ACCESS_DENIED.to_hresult() => {
                (open(PROCESS_QUERY_LIMITED_INFORMATION), false)
            }
            opened => (opened, true),
        };
        let process = process.map_err(|error| {
            if error.code() == ERROR_INVALID_PARAMETER.to_hresult() {
                Gone::Exited
            } else {
                Gone::Unknown(error)
            }
        })?;
        let watch = Self {
            pid: instance.pid,
            process: unsafe { Owned::new(process) },
            waits,
            looked: Instant::now(),
        };
        if started(*watch.process)? != instance.started {
            return Err(Gone::Replaced);
        }
        if watch.exited()? {
            return Err(Gone::Exited);
        }
        Ok(watch)
    }

    pub fn gone(&mut self) -> Option<Gone> {
        if self.looked.elapsed() < LOOK_EVERY {
            return None;
        }
        self.looked = Instant::now();
        match self.exited() {
            Ok(false) => None,
            Ok(true) => Some(Gone::Exited),
            Err(error) => Some(Gone::Unknown(error)),
        }
    }

    fn exited(&self) -> Result<bool> {
        if self.waits {
            return Ok(unsafe { WaitForSingleObject(*self.process, 0) } == WAIT_OBJECT_0);
        }
        let mut code = 0;
        unsafe { GetExitCodeProcess(*self.process, &mut code) }?;
        Ok(code != STILL_ACTIVE.0 as u32 || !listed(self.pid)?)
    }
}
