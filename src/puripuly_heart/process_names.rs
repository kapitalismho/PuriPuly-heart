use std::collections::BTreeSet;
use std::mem::{size_of, size_of_val};

use windows::Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS};
use windows::Win32::Foundation::{
    ERROR_NO_MORE_FILES, STATUS_INFO_LENGTH_MISMATCH, STATUS_INVALID_INFO_CLASS, UNICODE_STRING,
};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::core::{Owned, Result};

const SYSTEM_BASIC_PROCESS_INFORMATION: SYSTEM_INFORMATION_CLASS = SYSTEM_INFORMATION_CLASS(252);

#[repr(C)]
struct BasicProcess {
    next: u32,
    pid: usize,
    parent: usize,
    sequence: u64,
    image: UNICODE_STRING,
}

pub fn running(program: &str) -> Result<BTreeSet<u32>> {
    let mut found = BTreeSet::new();
    let length = program.encode_utf16().count();
    let matches = |name: &[u16]| {
        name.len() == length
            && char::decode_utf16(name.iter().copied())
                .map(|c| c.map(|c| c.to_ascii_lowercase()))
                .eq(program.chars().map(|c| Ok(c.to_ascii_lowercase())))
    };
    let scanned = basic(|pid, name| {
        if matches(name) {
            found.insert(pid);
        }
    });
    if !matches!(scanned, Ok(true)) {
        found.clear();
        snapshot(|entry| {
            let name = entry.szExeFile.split(|unit| *unit == 0).next().unwrap();
            if matches(name) {
                found.insert(entry.th32ProcessID);
            }
        })?;
    }
    Ok(found)
}

fn basic(mut inspect: impl FnMut(u32, &[u16])) -> Result<bool> {
    let invalid = || {
        windows::core::Error::from_hresult(
            windows::Win32::Foundation::ERROR_INVALID_DATA.to_hresult(),
        )
    };
    let mut buffer = vec![0_u64; 8192];
    let mut used = 0;
    loop {
        let status = unsafe {
            NtQuerySystemInformation(
                SYSTEM_BASIC_PROCESS_INFORMATION,
                buffer.as_mut_ptr().cast(),
                size_of_val(&buffer[..]) as u32,
                &mut used,
            )
        };
        match status {
            STATUS_INVALID_INFO_CLASS => return Ok(false),
            STATUS_INFO_LENGTH_MISMATCH => {
                let words = (used as usize).div_ceil(size_of::<u64>());
                buffer.resize(words.max(buffer.len()) * 2, 0);
            }
            _ => {
                status.ok()?;
                break;
            }
        }
    }
    let units =
        unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u16>(), used as usize / 2) };
    let mut rest = units;
    loop {
        if size_of_val(rest) < size_of::<BasicProcess>() {
            return Err(invalid());
        }
        let entry = unsafe { rest.as_ptr().cast::<BasicProcess>().read_unaligned() };
        if entry.image.Length != 0 {
            let offset = (entry.image.Buffer.0 as usize).wrapping_sub(units.as_ptr() as usize) / 2;
            let name = units
                .get(offset..offset + usize::from(entry.image.Length) / 2)
                .ok_or_else(invalid)?;
            inspect(entry.pid as u32, name);
        }
        if entry.next == 0 {
            return Ok(true);
        }
        if (entry.next as usize) < size_of::<BasicProcess>() {
            return Err(invalid());
        }
        rest = rest.get(entry.next as usize / 2..).ok_or_else(invalid)?;
    }
}

pub fn snapshot(mut each: impl FnMut(&PROCESSENTRY32W)) -> Result<()> {
    let snapshot = unsafe { Owned::new(CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)?) };
    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut found = unsafe { Process32FirstW(*snapshot, &mut entry) };
    while found.is_ok() {
        each(&entry);
        found = unsafe { Process32NextW(*snapshot, &mut entry) };
    }
    match found {
        Err(error) if error.code() != ERROR_NO_MORE_FILES.to_hresult() => Err(error),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_lists_recognize_the_current_process() {
        let me = std::process::id();
        let exe = std::env::current_exe().unwrap();
        let name = exe.file_name().unwrap().to_str().unwrap();
        let mut from_snapshot = None;
        snapshot(|entry| {
            if entry.th32ProcessID == me {
                let units = entry.szExeFile.split(|unit| *unit == 0).next().unwrap();
                from_snapshot = Some(String::from_utf16(units).unwrap());
            }
        })
        .unwrap();
        assert_eq!(from_snapshot.as_deref(), Some(name));
        let mut from_basic = None;
        if basic(|pid, units| {
            if pid == me {
                from_basic = Some(String::from_utf16(units).unwrap());
            }
        })
        .unwrap()
        {
            assert_eq!(from_basic.as_deref(), Some(name));
        }
        assert!(running(&name.to_ascii_uppercase()).unwrap().contains(&me));
        assert!(!running(&format!("{name}.bak")).unwrap().contains(&me));
    }
}
