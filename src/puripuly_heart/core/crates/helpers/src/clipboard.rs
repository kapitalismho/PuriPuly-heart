use std::sync::Arc;
use std::thread;

use clipboard_win::{Clipboard, ErrorCode, formats, get, is_format_avail, register_format};
use puripuly_base::{Failure, FailureCategory};
use tokio::sync::{mpsc, oneshot, watch};
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::DataExchange::{
    AddClipboardFormatListener, GetClipboardSequenceNumber, RemoveClipboardFormatListener,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, GetMessageW, HWND_MESSAGE, MSG, PostMessageW, WINDOW_EX_STYLE,
    WINDOW_STYLE, WM_APP, WM_CLIPBOARDUPDATE,
};
use windows::core::{PCWSTR, w};

const LONGEST_LINE: usize = 300;
const ATTEMPTS: usize = 10;
const STOP: u32 = WM_APP;
const PRIVATE: &str = "ExcludeClipboardContentFromMonitorProcessing";

#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    Line(String),
    Failed(Failure),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Wanted {
    Off,
    On,
    Closed,
}

#[derive(Clone)]
pub struct ClipboardHandle(Arc<watch::Sender<Wanted>>);

struct Window {
    handle: HWND,
    read_at: Option<u32>,
}

struct Watching {
    window: isize,
    stopped: oneshot::Receiver<()>,
}

pub fn start(on: bool) -> (ClipboardHandle, mpsc::UnboundedReceiver<Report>) {
    let (reports, reported) = mpsc::unbounded_channel();
    let (wanted, wishes) = watch::channel(Wanted::of(on));
    tokio::spawn(own(wishes, reports));
    (ClipboardHandle(Arc::new(wanted)), reported)
}

pub fn line(copied: &str) -> Option<&str> {
    let line = copied.trim_matches(|character: char| {
        character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
    });
    (!line.is_empty() && line.chars().nth(LONGEST_LINE).is_none()).then_some(line)
}

impl Wanted {
    fn of(on: bool) -> Self {
        if on { Self::On } else { Self::Off }
    }
}

impl ClipboardHandle {
    pub fn configure(&self, on: bool) {
        self.0.send_modify(|wanted| {
            if *wanted != Wanted::Closed {
                *wanted = Wanted::of(on);
            }
        });
    }

    pub async fn close(&self) {
        self.0.send_replace(Wanted::Closed);
        self.0.closed().await;
    }
}

async fn own(mut wishes: watch::Receiver<Wanted>, reports: mpsc::UnboundedSender<Report>) {
    let mut watching: Option<Watching> = None;
    loop {
        let wanted = *wishes.borrow_and_update();
        if wanted == Wanted::On {
            if watching.is_none() {
                match begin(wishes.clone(), reports.clone()).await {
                    Ok(begun) => watching = Some(begun),
                    Err(failure) => _ = reports.send(Report::Failed(failure)),
                }
            }
        } else if let Some(Watching { window, stopped }) = watching.take() {
            let window = HWND(window as *mut _);
            let _ = unsafe { PostMessageW(Some(window), STOP, WPARAM(0), LPARAM(0)) };
            let _ = stopped.await;
        }
        if wanted == Wanted::Closed || wishes.changed().await.is_err() {
            return;
        }
    }
}

async fn begin(
    wishes: watch::Receiver<Wanted>,
    reports: mpsc::UnboundedSender<Report>,
) -> Result<Watching, Failure> {
    let (ready, begun) = oneshot::channel();
    let (stopping, stopped) = oneshot::channel();
    let watch = move || {
        let mut window = match Window::listening() {
            Ok(window) => {
                let _ = ready.send(Ok(window.handle.0 as isize));
                window
            }
            Err(error) => {
                let _ = ready.send(Err(failed("watcher_start", error)));
                return;
            }
        };
        if let Err(failure) = follow(&mut window, &wishes, &reports) {
            let _ = reports.send(Report::Failed(failure));
        }
        drop((window, wishes));
        let _ = stopping.send(());
    };
    let named = thread::Builder::new().name("clipboard".to_owned());
    if let Err(error) = named.spawn(watch) {
        let failure = failure("watcher_start");
        return Err(match error.raw_os_error() {
            Some(code) => failure.with("winerror", code),
            None => failure,
        });
    }
    let window = begun
        .await
        .unwrap_or_else(|_| Err(failure("watcher_start")))?;
    Ok(Watching { window, stopped })
}

impl Window {
    fn listening() -> windows::core::Result<Self> {
        let handle = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                w!("STATIC"),
                PCWSTR::null(),
                WINDOW_STYLE::default(),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                None,
                None,
            )
        }?;
        let window = Self {
            handle,
            read_at: None,
        };
        unsafe { AddClipboardFormatListener(handle) }?;
        Ok(window)
    }

    fn next(&self) -> windows::core::Result<bool> {
        loop {
            let mut message = MSG::default();
            if unsafe { GetMessageW(&mut message, Some(self.handle), 0, 0) }.0 == -1 {
                return Err(windows::core::Error::from_thread());
            }
            match message.message {
                WM_CLIPBOARDUPDATE => return Ok(true),
                STOP => return Ok(false),
                _ => {}
            }
        }
    }

    fn read(&mut self) -> Result<Option<String>, ErrorCode> {
        let is_new_text = |read_at| {
            read_at != Some(unsafe { GetClipboardSequenceNumber() })
                && is_format_avail(formats::CF_UNICODETEXT)
        };
        if !is_new_text(self.read_at) {
            return Ok(None);
        }
        let _open = Clipboard::new_attempts_for(self.handle.0.cast(), ATTEMPTS)?;
        if !is_new_text(self.read_at) {
            return Ok(None);
        }
        let private = register_format(PRIVATE).is_some_and(|mark| is_format_avail(mark.get()));
        let text = if private {
            None
        } else {
            Some(get(formats::Unicode)?)
        };
        self.read_at = Some(unsafe { GetClipboardSequenceNumber() });
        Ok(text)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let _ = unsafe { RemoveClipboardFormatListener(self.handle) };
        let _ = unsafe { DestroyWindow(self.handle) };
    }
}

fn follow(
    window: &mut Window,
    wishes: &watch::Receiver<Wanted>,
    reports: &mpsc::UnboundedSender<Report>,
) -> Result<(), Failure> {
    while window
        .next()
        .map_err(|error| failed("clipboard_loop", error))?
    {
        let report = match window.read() {
            Ok(copied) => match copied.as_deref().and_then(line) {
                Some(line) => Report::Line(line.to_owned()),
                None => continue,
            },
            Err(error) => {
                Report::Failed(failure("clipboard_read").with("winerror", error.raw_code()))
            }
        };
        if *wishes.borrow() == Wanted::On {
            let _ = reports.send(report);
        }
    }
    Ok(())
}

fn failed(operation: &str, error: windows::core::Error) -> Failure {
    failure(operation).with("winerror", error.code().0 & 0xffff)
}

fn failure(operation: &str) -> Failure {
    Failure::new(
        "clipboard",
        operation,
        "clipboard_failed",
        FailureCategory::Internal,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stand_in::exported;

    #[test]
    fn a_copied_text_becomes_the_line_it_becomes_in_python() {
        for (copied, expected) in exported::<Vec<(String, Option<String>)>>("clipboard.json") {
            assert_eq!(line(&copied), expected.as_deref(), "{copied:?}");
        }
    }
}
