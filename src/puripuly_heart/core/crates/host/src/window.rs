use std::cell::RefCell;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::Duration;

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, FindWindowExW, GetMessageW,
    GetWindowThreadProcessId, MSG, PostMessageW, RegisterClassW, WM_CLOSE, WM_ENDSESSION,
    WM_QUERYENDSESSION, WNDCLASSW, WS_EX_TOOLWINDOW, WS_POPUP,
};
use windows::core::{PCWSTR, w};

const CLASS: PCWSTR = w!("PuriPulyHeartCore");
const LAST_WORK: Duration = Duration::from_secs(4);

struct Requests {
    ask: Option<Box<dyn Fn()>>,
    finished: Receiver<()>,
}

thread_local! {
    static REQUESTS: RefCell<Option<Requests>> = const { RefCell::new(None) };
}

pub struct CloseWindow {
    _finished: Sender<()>,
}

impl CloseWindow {
    pub fn open(ask: Option<Box<dyn Fn() + Send>>) -> std::io::Result<Self> {
        let (sender, finished) = channel();
        std::thread::Builder::new()
            .name("close-window".to_owned())
            .spawn(move || {
                let ask = ask.map(|ask| ask as Box<dyn Fn()>);
                REQUESTS.set(Some(Requests { ask, finished }));
                serve();
            })?;
        Ok(Self { _finished: sender })
    }
}

pub fn ask_to_close(process: u32) {
    let mut window = None;
    while let Ok(next) = unsafe { FindWindowExW(None, window, CLASS, None) } {
        let mut owner = 0;
        unsafe {
            GetWindowThreadProcessId(next, Some(&mut owner));
            if owner == process {
                let _ = PostMessageW(Some(next), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        window = Some(next);
    }
}

fn serve() {
    unsafe {
        let Ok(module) = GetModuleHandleW(None) else {
            return;
        };
        let class = WNDCLASSW {
            lpfnWndProc: Some(receive),
            hInstance: module.into(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassW(&class);
        let window = CreateWindowExW(
            WS_EX_TOOLWINDOW,
            class.lpszClassName,
            w!("PuriPuly <3 Core"),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(module.into()),
            None,
        );
        if let Err(error) = window {
            log::warn!(
                "[Lifecycle] close_window_missing winerror={}",
                error.code().0
            );
            return;
        }
        let mut message = MSG::default();
        while GetMessageW(&mut message, None, 0, 0).0 > 0 {
            DispatchMessageW(&message);
        }
    }
}

fn ask() {
    REQUESTS.with_borrow(|requests| {
        if let Some(Requests {
            ask: Some(ask),
            finished,
        }) = requests
            && finished.try_recv() == Err(TryRecvError::Empty)
        {
            ask();
        }
    });
}

fn wait_for_the_end() {
    REQUESTS.with_borrow(|requests| {
        if let Some(requests) = requests {
            let _ = requests.finished.recv_timeout(LAST_WORK);
        }
    });
}

unsafe extern "system" fn receive(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_QUERYENDSESSION => LRESULT(1),
        WM_ENDSESSION => {
            if wparam.0 != 0 {
                ask();
                wait_for_the_end();
            }
            LRESULT(0)
        }
        WM_CLOSE => {
            ask();
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
}
