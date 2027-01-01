use std::ffi::OsString;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Console::{
    CTRL_BREAK_EVENT, CTRL_C_EVENT, GetConsoleProcessList, SetConsoleCtrlHandler,
};
use windows::Win32::System::Threading::{
    CREATE_NEW_PROCESS_GROUP, CreateProcessW, DETACHED_PROCESS, GetExitCodeProcess, OpenProcess,
    PROCESS_INFORMATION, PROCESS_SYNCHRONIZE, STARTUPINFOW, WaitForSingleObject,
};
use windows::core::{BOOL, PCWSTR, PWSTR};

const INTERRUPTED: i32 = 130;
const NO_CORE: u32 = 0;

static CORE: AtomicU32 = AtomicU32::new(NO_CORE);

pub fn exit_on_interrupt() {
    let _ = unsafe { SetConsoleCtrlHandler(Some(on_console_event), true) };
}

pub fn leave_console_events_to(core: u32) {
    CORE.store(core, Ordering::Relaxed);
}

pub fn interrupted() -> ! {
    std::process::exit(INTERRUPTED)
}

unsafe extern "system" fn on_console_event(event: u32) -> BOOL {
    let core = CORE.load(Ordering::Relaxed);
    match event {
        CTRL_C_EVENT if !shares_this_console(core) => interrupted(),
        CTRL_C_EVENT => true.into(),
        CTRL_BREAK_EVENT => false.into(),
        _ if core == NO_CORE => false.into(),
        _ => loop {
            std::thread::park();
        },
    }
}

fn shares_this_console(process: u32) -> bool {
    let mut attached = vec![0; 64];
    loop {
        let count = unsafe { GetConsoleProcessList(&mut attached) } as usize;
        if count <= attached.len() {
            return attached[..count].contains(&process);
        }
        attached.resize(count, 0);
    }
}

pub struct Process {
    handle: OwnedHandle,
    pub id: u32,
}

impl Process {
    pub fn open(id: u32) -> io::Result<Option<Self>> {
        match unsafe { OpenProcess(PROCESS_SYNCHRONIZE, false, id) } {
            Ok(handle) => {
                let process = Self {
                    handle: unsafe { owned(handle) },
                    id,
                };
                Ok((!process.has_exited()).then_some(process))
            }
            Err(error) if error.code() == ERROR_INVALID_PARAMETER.to_hresult() => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn start_detached(program: &Path, arguments: &[OsString]) -> io::Result<Self> {
        let application = wide(program.as_os_str().encode_wide());
        let mut command_line = Vec::new();
        for argument in std::iter::once(program.as_os_str()).chain(arguments.iter().map(|a| &**a)) {
            quote(&mut command_line, argument.encode_wide());
        }
        command_line.push(0);
        let startup = STARTUPINFOW {
            cb: size_of::<STARTUPINFOW>() as u32,
            ..Default::default()
        };
        let mut started = PROCESS_INFORMATION::default();
        unsafe {
            CreateProcessW(
                PCWSTR(application.as_ptr()),
                Some(PWSTR(command_line.as_mut_ptr())),
                None,
                None,
                false,
                DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                None,
                PCWSTR::null(),
                &startup,
                &mut started,
            )?;
            CloseHandle(started.hThread)?;
            Ok(Self {
                handle: owned(started.hProcess),
                id: started.dwProcessId,
            })
        }
    }

    pub fn has_exited(&self) -> bool {
        unsafe { WaitForSingleObject(self.raw(), 0) == WAIT_OBJECT_0 }
    }

    pub fn exit_code(&self) -> io::Result<Option<u32>> {
        if !self.has_exited() {
            return Ok(None);
        }
        let mut code = 0;
        unsafe { GetExitCodeProcess(self.raw(), &mut code)? };
        Ok(Some(code))
    }

    fn raw(&self) -> HANDLE {
        HANDLE(self.handle.as_raw_handle())
    }
}

unsafe fn owned(handle: HANDLE) -> OwnedHandle {
    unsafe { OwnedHandle::from_raw_handle(handle.0) }
}

fn wide(text: impl Iterator<Item = u16>) -> Vec<u16> {
    text.chain([0]).collect()
}

fn quote(line: &mut Vec<u16>, argument: impl Iterator<Item = u16>) {
    const QUOTE: u16 = b'"' as u16;
    const BACKSLASH: u16 = b'\\' as u16;
    if !line.is_empty() {
        line.push(b' ' as u16);
    }
    line.push(QUOTE);
    let mut backslashes = 0;
    for unit in argument {
        if unit == QUOTE {
            line.extend(std::iter::repeat_n(BACKSLASH, backslashes + 1));
        }
        backslashes = if unit == BACKSLASH {
            backslashes + 1
        } else {
            0
        };
        line.push(unit);
    }
    line.extend(std::iter::repeat_n(BACKSLASH, backslashes));
    line.push(QUOTE);
}
