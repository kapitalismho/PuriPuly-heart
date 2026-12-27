use std::collections::BTreeSet;
use std::ffi::c_void;
use std::mem::size_of;

use windows::Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS};
use windows::Wdk::System::SystemServices::RtlGetVersion;
use windows::Win32::Foundation::{ERROR_NO_MORE_FILES, FILETIME, HANDLE, UNICODE_STRING};
use windows::Win32::Security::{EqualSid, GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser};
use windows::Win32::Storage::FileSystem::QueryDosDeviceW;
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::ProcessStatus::K32EnumProcesses;
use windows::Win32::System::SystemInformation::OSVERSIONINFOW;
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetProcessTimes, OpenProcess, OpenProcessToken,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::core::{HSTRING, Owned, PWSTR, Result};

use super::Process;

const LEAST_BUILD: u32 = 20_348;
const PROCESS_ID_INFORMATION: SYSTEM_INFORMATION_CLASS = SYSTEM_INFORMATION_CLASS(0x58);
const LONGEST_PATH: usize = 32_767;

#[repr(C)]
struct ProcessIdInformation {
    process: usize,
    image: UNICODE_STRING,
}

#[repr(C, align(8))]
struct User([u8; 256]);

pub fn supported() -> bool {
    let mut version = OSVERSIONINFOW {
        dwOSVersionInfoSize: size_of::<OSVERSIONINFOW>() as u32,
        ..Default::default()
    };
    unsafe { RtlGetVersion(&mut version) }.is_ok() && supported_on(version.dwBuildNumber)
}

pub fn supported_on(build: u32) -> bool {
    build >= LEAST_BUILD
}

pub fn processes() -> Result<Vec<Process>> {
    let drives = drives();
    let me = user(unsafe { GetCurrentProcess() });
    let mut buffer = vec![0; LONGEST_PATH + 1];
    let mut processes = Vec::new();
    each_process(|pid, parent| {
        let path = native_path(pid, &mut buffer).map(|path| dos_path(path, &drives));
        let handle = open(pid);
        processes.push(Process {
            pid,
            parent,
            path,
            own_user: handle.as_ref().is_some_and(|handle| {
                user(**handle)
                    .zip(me.as_ref())
                    .is_some_and(|(theirs, mine)| theirs.same(mine))
            }),
            started: handle.and_then(|handle| started(*handle).ok()),
        });
    })?;
    Ok(processes)
}

pub fn everyone() -> Result<Vec<u32>> {
    let mut pids = vec![0; 1024];
    loop {
        let size = size_of_val(pids.as_slice()) as u32;
        let mut used = 0;
        unsafe { K32EnumProcesses(pids.as_mut_ptr(), size, &mut used).ok()? };
        if used < size {
            pids.truncate(used as usize / size_of::<u32>());
            return Ok(pids);
        }
        pids.resize(pids.len() * 2, 0);
    }
}

pub fn running(program: &str) -> Result<BTreeSet<u32>> {
    let mut buffer = vec![0; LONGEST_PATH + 1];
    let mut runs = |pid: &u32| {
        native_path(*pid, &mut buffer).is_some_and(|path| name(&path).eq_ignore_ascii_case(program))
    };
    Ok(everyone()?.into_iter().filter(|pid| runs(pid)).collect())
}

pub fn file_name(pid: u32) -> Option<String> {
    let path = native_path(pid, &mut vec![0; LONGEST_PATH + 1])?;
    Some(name(&path).to_owned())
}

fn name(path: &str) -> &str {
    path.rsplit_once('\\').map_or(path, |(_, name)| name)
}

pub(super) fn listed(pid: u32) -> Result<bool> {
    let mut found = false;
    each_process(|listed, _| found |= listed == pid)?;
    Ok(found)
}

pub(super) fn started(process: HANDLE) -> Result<u64> {
    let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
    unsafe { GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user) }?;
    Ok(u64::from(created.dwHighDateTime) << 32 | u64::from(created.dwLowDateTime))
}

fn each_process(mut each: impl FnMut(u32, u32)) -> Result<()> {
    let snapshot = unsafe { Owned::new(CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)?) };
    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut found = unsafe { Process32FirstW(*snapshot, &mut entry) };
    while found.is_ok() {
        each(entry.th32ProcessID, entry.th32ParentProcessID);
        found = unsafe { Process32NextW(*snapshot, &mut entry) };
    }
    match found {
        Err(error) if error.code() != ERROR_NO_MORE_FILES.to_hresult() => Err(error),
        _ => Ok(()),
    }
}

fn open(pid: u32) -> Option<Owned<HANDLE>> {
    unsafe {
        OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
            .ok()
            .map(|handle| Owned::new(handle))
    }
}

fn native_path(pid: u32, buffer: &mut [u16]) -> Option<String> {
    let mut information = ProcessIdInformation {
        process: pid as usize,
        image: UNICODE_STRING {
            Length: 0,
            MaximumLength: (LONGEST_PATH * size_of::<u16>()) as u16,
            Buffer: PWSTR(buffer.as_mut_ptr()),
        },
    };
    let mut written = 0;
    unsafe {
        NtQuerySystemInformation(
            PROCESS_ID_INFORMATION,
            (&raw mut information).cast::<c_void>(),
            size_of::<ProcessIdInformation>() as u32,
            &mut written,
        )
    }
    .is_ok()
    .then(|| String::from_utf16_lossy(&buffer[..usize::from(information.image.Length) / 2]))
}

fn dos_path(path: String, drives: &[(String, char)]) -> String {
    drives
        .iter()
        .find_map(|(device, drive)| {
            let start = path.get(..device.len())?;
            let rest = &path[device.len()..];
            (start.eq_ignore_ascii_case(device) && rest.starts_with('\\'))
                .then(|| format!("{drive}:{rest}"))
        })
        .unwrap_or(path)
}

fn drives() -> Vec<(String, char)> {
    let mut buffer = [0; 1_024];
    ('A'..='Z')
        .filter_map(|drive| {
            let name = HSTRING::from(format!("{drive}:"));
            let written = unsafe { QueryDosDeviceW(&name, Some(&mut buffer)) };
            let device = buffer[..written as usize].split(|unit| *unit == 0).next()?;
            (!device.is_empty()).then(|| (String::from_utf16_lossy(device), drive))
        })
        .collect()
}

fn user(process: HANDLE) -> Option<User> {
    let mut token = HANDLE::default();
    unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut token) }.ok()?;
    let token = unsafe { Owned::new(token) };
    let mut user = User([0; 256]);
    let mut written = 0;
    unsafe {
        GetTokenInformation(
            *token,
            TokenUser,
            Some(user.0.as_mut_ptr().cast()),
            user.0.len() as u32,
            &mut written,
        )
    }
    .ok()?;
    Some(user)
}

impl User {
    fn same(&self, other: &Self) -> bool {
        let sid = |user: &Self| unsafe { (*user.0.as_ptr().cast::<TOKEN_USER>()).User.Sid };
        unsafe { EqualSid(sid(self), sid(other)) }.is_ok()
    }
}
