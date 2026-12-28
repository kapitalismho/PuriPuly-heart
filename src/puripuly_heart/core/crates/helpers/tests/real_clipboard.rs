use std::time::Duration;

use clipboard_win::{Clipboard, formats, raw, register_format, set_clipboard};
use puripuly_helpers::{ClipboardReport, start_clipboard};
use tokio::time::{sleep, timeout};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
use windows::Win32::System::DataExchange::GetClipboardSequenceNumber;
use windows::Win32::System::StationsAndDesktops::{
    CloseDesktop, CloseWindowStation, CreateDesktopW, CreateWindowStationW, DESKTOP_CONTROL_FLAGS,
    GetProcessWindowStation, GetUserObjectInformationW, SetProcessWindowStation, UOI_NAME,
};
use windows::Win32::System::Threading::{
    CREATE_NO_WINDOW, CreateProcessW, GetExitCodeProcess, PROCESS_INFORMATION,
    STARTF_USESTDHANDLES, STARTUPINFOW, TerminateProcess, WaitForSingleObject,
};
use windows::core::{HSTRING, PCWSTR, PWSTR, w};

const STATION_ACCESS: u32 = 0x000F_037F;
const DESKTOP_ACCESS: u32 = 0x000F_01FF;
const PATIENCE: Duration = Duration::from_secs(5);

fn name_of(station: HANDLE) -> String {
    let mut name = [0_u16; 128];
    let mut needed = 0;
    unsafe {
        GetUserObjectInformationW(
            station,
            UOI_NAME,
            Some(name.as_mut_ptr().cast()),
            size_of_val(&name) as u32,
            Some(&mut needed),
        )
        .unwrap();
    }
    let name = String::from_utf16_lossy(&name);
    name.trim_end_matches('\0').to_owned()
}

fn own_station() -> String {
    name_of(HANDLE(unsafe { GetProcessWindowStation() }.unwrap().0))
}

fn run_elsewhere(test: &str) -> u32 {
    unsafe {
        let ours = GetProcessWindowStation().unwrap();
        let station = CreateWindowStationW(PCWSTR::null(), 0, STATION_ACCESS, None).unwrap();
        SetProcessWindowStation(station).unwrap();
        let desktop = CreateDesktopW(
            w!("puripuly"),
            PCWSTR::null(),
            None,
            DESKTOP_CONTROL_FLAGS(0),
            DESKTOP_ACCESS,
            None,
        );
        SetProcessWindowStation(ours).unwrap();
        let desktop = desktop.unwrap();
        let place = format!("{}\\puripuly", name_of(HANDLE(station.0)));
        let mut place: Vec<u16> = place.encode_utf16().chain([0]).collect();
        let start = STARTUPINFOW {
            cb: size_of::<STARTUPINFOW>() as u32,
            lpDesktop: PWSTR(place.as_mut_ptr()),
            dwFlags: STARTF_USESTDHANDLES,
            hStdOutput: GetStdHandle(STD_OUTPUT_HANDLE).unwrap(),
            hStdError: GetStdHandle(STD_ERROR_HANDLE).unwrap(),
            ..STARTUPINFOW::default()
        };
        let program = std::env::current_exe().unwrap();
        let line = format!("\"{}\" --exact {test}", program.display());
        let mut line: Vec<u16> = line.encode_utf16().chain([0]).collect();
        let mut child = PROCESS_INFORMATION::default();
        CreateProcessW(
            &HSTRING::from(program.as_path()),
            Some(PWSTR(line.as_mut_ptr())),
            None,
            None,
            true,
            CREATE_NO_WINDOW,
            None,
            PCWSTR::null(),
            &start,
            &mut child,
        )
        .unwrap();
        let mut code = u32::MAX;
        if WaitForSingleObject(child.hProcess, 30_000) == WAIT_OBJECT_0 {
            GetExitCodeProcess(child.hProcess, &mut code).unwrap();
        } else {
            TerminateProcess(child.hProcess, 1).unwrap();
        }
        CloseHandle(child.hThread).unwrap();
        CloseHandle(child.hProcess).unwrap();
        CloseDesktop(desktop).unwrap();
        CloseWindowStation(station).unwrap();
        code
    }
}

fn copy(text: &str) {
    assert_ne!(
        own_station(),
        "WinSta0",
        "this is the clipboard of the user"
    );
    set_clipboard(formats::Unicode, text).unwrap();
}

fn copy_private(text: &str) {
    assert_ne!(
        own_station(),
        "WinSta0",
        "this is the clipboard of the user"
    );
    let mark = register_format("ExcludeClipboardContentFromMonitorProcessing").unwrap();
    let _open = Clipboard::new_attempts(10).unwrap();
    raw::empty().unwrap();
    raw::set_without_clear(mark.get(), &[0; 4]).unwrap();
    let text: Vec<u8> = text
        .encode_utf16()
        .chain([0])
        .flat_map(u16::to_le_bytes)
        .collect();
    raw::set_without_clear(formats::CF_UNICODETEXT, &text).unwrap();
}

#[tokio::test]
async fn copied_texts_arrive_only_while_it_is_on() {
    if own_station() == "WinSta0" {
        let before = unsafe { GetClipboardSequenceNumber() };
        assert_eq!(run_elsewhere("copied_texts_arrive_only_while_it_is_on"), 0);
        assert_eq!(unsafe { GetClipboardSequenceNumber() }, before);
        return;
    }
    let (clipboard, mut reports) = start_clipboard(false);
    copy("off");
    clipboard.configure(true);
    sleep(Duration::from_millis(200)).await;
    copy("  first \r\n");
    let mut next = async || timeout(PATIENCE, reports.recv()).await.unwrap();
    let line = |text: &str| Some(ClipboardReport::Line(text.to_owned()));
    assert_eq!(next().await, line("first"));
    copy("first");
    assert_eq!(next().await, line("first"));
    copy_private("private");
    sleep(Duration::from_millis(500)).await;
    copy("after private");
    assert_eq!(next().await, line("after private"));
    for round in 0..50 {
        copy(&"x".repeat(301));
        let (first, second) = (format!("{round} one"), format!("{round} two"));
        copy(&first);
        copy(&second);
        let mut heard = next().await;
        if heard == line(&first) {
            heard = next().await;
        }
        assert_eq!(heard, line(&second));
    }
    clipboard.configure(false);
    sleep(Duration::from_millis(200)).await;
    copy("off again");
    clipboard.configure(true);
    sleep(Duration::from_millis(200)).await;
    copy("third");
    assert_eq!(next().await, line("third"));
    timeout(PATIENCE, clipboard.close()).await.unwrap();
    copy("closed");
    assert_eq!(next().await, None);
}
