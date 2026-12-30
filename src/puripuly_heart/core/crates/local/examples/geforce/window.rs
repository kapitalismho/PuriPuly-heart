use std::cell::Cell;
use std::io;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{DEFAULT_GUI_FONT, GetStockObject};
use windows_sys::Win32::System::Diagnostics::Debug::{
    GetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode,
};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::Win32::UI::WindowsAndMessaging::*;
use windows_sys::core::w;

const TITLE: *const u16 = w!("PuriPuly · GeForce ASR");
thread_local! { static STOP: Cell<Option<&'static str>> = const { Cell::new(None) }; }

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

pub fn message(text: &str, consent: bool) -> bool {
    let style = if consent {
        MB_OKCANCEL | MB_ICONQUESTION
    } else {
        MB_OK | MB_ICONINFORMATION
    };
    unsafe { MessageBoxW(null_mut(), wide(text).as_ptr(), TITLE, style) == IDOK }
}

unsafe extern "system" fn receive(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_COMMAND if w == 1 => STOP.set(Some("cancelled")),
        WM_CLOSE => STOP.set(Some("closed")),
        _ => return unsafe { DefWindowProcW(hwnd, msg, w, l) },
    }
    0
}

pub struct Window {
    frame: HWND,
    label: HWND,
}

impl Window {
    pub fn open(cancel: &str) -> io::Result<Self> {
        unsafe {
            let class = WNDCLASSW {
                lpfnWndProc: Some(receive),
                lpszClassName: TITLE,
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbrBackground: 16 as _,
                ..Default::default()
            };
            if RegisterClassW(&class) == 0 {
                return Err(io::Error::last_os_error());
            }
            let frame = CreateWindowExW(
                0,
                TITLE,
                TITLE,
                WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                430,
                155,
                null_mut(),
                null_mut(),
                null_mut(),
                null(),
            );
            if frame.is_null() {
                return Err(io::Error::last_os_error());
            }
            let child = |class, text, x, y, width, id| {
                let handle = CreateWindowExW(
                    0,
                    class,
                    text,
                    WS_CHILD | WS_VISIBLE,
                    x,
                    y,
                    width,
                    30,
                    frame,
                    id,
                    null_mut(),
                    null(),
                );
                if handle.is_null() {
                    return Err(io::Error::last_os_error());
                }
                SendMessageW(
                    handle,
                    WM_SETFONT,
                    GetStockObject(DEFAULT_GUI_FONT) as usize,
                    1,
                );
                Ok(handle)
            };
            let label = child(w!("STATIC"), null(), 18, 20, 370, null_mut())?;
            child(w!("BUTTON"), wide(cancel).as_ptr(), 150, 60, 110, 1 as _)?;
            Ok(Self { frame, label })
        }
    }

    pub fn show(&self, text: &str) {
        unsafe {
            SetWindowTextW(self.label, wide(text).as_ptr());
        }
    }

    pub fn pump(&self) -> Option<&'static str> {
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        STOP.get()
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            DestroyWindow(self.frame);
        }
    }
}

pub fn contain() -> io::Result<()> {
    unsafe {
        SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        let job = CreateJobObjectW(null(), null());
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if job.is_null()
            || SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of_val(&limits) as u32,
            ) == 0
            || AssignProcessToJobObject(job, GetCurrentProcess()) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}
