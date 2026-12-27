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

    pub fn exit(&self) -> Option<HANDLE> {
        self.waits.then_some(*self.process)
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

#[cfg(test)]
mod tests {
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::thread::sleep;

    use windows::Win32::System::Threading::CREATE_NO_WINDOW;

    use super::super::{Process, processes};
    use super::*;

    fn found(child: &Child) -> Process {
        let mut all = processes().unwrap().into_iter();
        all.find(|process| process.pid == child.id()).unwrap()
    }

    #[test]
    fn the_end_of_a_program_is_noticed_whatever_its_exit_code() {
        for waits in [true, false] {
            let mut child = Command::new("cmd")
                .args(["/c", "set /p x= & exit 259"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW.0)
                .spawn()
                .unwrap();
            let process = found(&child);
            let path = process.path.unwrap().to_lowercase();
            assert!(path.ends_with(r":\windows\system32\cmd.exe"), "{path}");
            assert_eq!(process.parent, std::process::id());
            assert!(process.own_user);

            let instance = Instance {
                pid: child.id(),
                started: process.started.unwrap(),
            };
            let mut watch = Watch::open(instance).unwrap();
            watch.waits = waits;
            let reused = Instance {
                started: instance.started + 1,
                ..instance
            };
            assert_eq!(Watch::open(reused).err(), Some(Gone::Replaced));
            sleep(LOOK_EVERY);
            assert_eq!(watch.gone(), None);

            drop(child.stdin.take());
            assert_eq!(child.wait().unwrap().code(), Some(259));
            sleep(LOOK_EVERY);
            assert_eq!(watch.gone(), Some(Gone::Exited), "waits: {waits}");
            assert_eq!(Watch::open(instance).err(), Some(Gone::Exited));
        }
    }
}
