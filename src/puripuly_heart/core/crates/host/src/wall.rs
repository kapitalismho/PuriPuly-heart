use std::fmt;

use windows::Win32::Foundation::SYSTEMTIME;
use windows::Win32::System::SystemInformation::{GetLocalTime, GetSystemTime};

#[derive(Clone, Copy)]
pub(crate) struct Stamp(SYSTEMTIME);

impl Stamp {
    pub(crate) fn local() -> Self {
        Self(unsafe { GetLocalTime() })
    }

    pub(crate) fn time_of_day(&self) -> impl fmt::Display {
        let at = self.0;
        fmt::from_fn(move |formatter| {
            write!(
                formatter,
                "{:02}:{:02}:{:02}.{:03}",
                at.wHour, at.wMinute, at.wSecond, at.wMilliseconds
            )
        })
    }
}

impl fmt::Display for Stamp {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = self.0;
        write!(
            formatter,
            "{:04}-{:02}-{:02} {}",
            at.wYear,
            at.wMonth,
            at.wDay,
            self.time_of_day()
        )
    }
}

pub(crate) fn utc_iso() -> String {
    let at = unsafe { GetSystemTime() };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}+00:00",
        at.wYear, at.wMonth, at.wDay, at.wHour, at.wMinute, at.wSecond, at.wMilliseconds
    )
}
