use std::ffi::OsString;
use std::fs::File;
use std::io;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use windows::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_IO_PENDING, ERROR_NO_MORE_FILES,
    ERROR_NOTIFY_ENUM_DIR, ERROR_PATH_NOT_FOUND, HANDLE, WAIT_EVENT, WAIT_FAILED, WAIT_OBJECT_0,
    WAIT_TIMEOUT, WIN32_ERROR,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ACTION, FILE_ACTION_ADDED, FILE_ACTION_RENAMED_NEW_NAME,
    FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OVERLAPPED, FILE_ID_EXTD_DIR_INFO, FILE_LIST_DIRECTORY,
    FILE_NOTIFY_CHANGE_CREATION, FILE_NOTIFY_CHANGE_DIR_NAME, FILE_NOTIFY_CHANGE_FILE_NAME,
    FILE_NOTIFY_CHANGE_LAST_WRITE, FILE_NOTIFY_CHANGE_SECURITY, FILE_NOTIFY_CHANGE_SIZE,
    FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    FileIdExtdDirectoryInfo, GetFileInformationByHandleEx, OPEN_EXISTING, ReadDirectoryChangesW,
};
use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows::Win32::System::Threading::{
    CreateEventW, INFINITE, ResetEvent, SetEvent, WaitForMultipleObjects,
};
use windows::core::PCWSTR;

use crate::file::{FileId, look};

const BUFFER: usize = 64 * 1024;
const RECOVERIES: u32 = 2;
const HEADER: usize = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Change {
    Created(PathBuf),
    Changed(PathBuf),
    Everything,
}

#[derive(Clone)]
pub(crate) struct Waker(Arc<OwnedHandle>);

pub(crate) struct Folder {
    root: PathBuf,
    anchor: Anchor,
    asked: Asked,
    woken: Waker,
    recoveries: u32,
}

struct Anchor {
    path: PathBuf,
    id: FileId,
    handle: Option<OwnedHandle>,
}

struct Asked {
    buffer: Box<[u32; BUFFER / 4]>,
    overlapped: Box<OVERLAPPED>,
    done: OwnedHandle,
}

unsafe impl Send for Folder {}

impl Waker {
    pub(crate) fn new() -> io::Result<Self> {
        Ok(Self(Arc::new(event(false)?)))
    }

    pub(crate) fn wake(&self) {
        let _ = unsafe { SetEvent(raw(&self.0)) };
    }
}

fn raw(handle: &OwnedHandle) -> HANDLE {
    HANDLE(handle.as_raw_handle())
}

fn event(manual: bool) -> io::Result<OwnedHandle> {
    let event = unsafe { CreateEventW(None, manual, false, None) }?;
    Ok(unsafe { OwnedHandle::from_raw_handle(event.0) })
}

impl Anchor {
    fn open(root: &Path) -> io::Result<Self> {
        let mut path = root.parent().unwrap_or(root);
        let about = loop {
            match look(path) {
                Ok(found) if !found.is_file => break found,
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Err(error),
                _ => path = path.parent().ok_or(io::ErrorKind::NotFound)?,
            }
        };
        let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let handle = unsafe {
            CreateFileW(
                PCWSTR(name.as_ptr()),
                FILE_LIST_DIRECTORY.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                None,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
                None,
            )
        }?;
        Ok(Self {
            path: path.to_path_buf(),
            id: about.id,
            handle: Some(unsafe { OwnedHandle::from_raw_handle(handle.0) }),
        })
    }

    fn raw(&self) -> HANDLE {
        self.handle.as_ref().map(raw).unwrap_or_default()
    }

    fn is_gone(&self) -> bool {
        look(&self.path).map_or(true, |found| found.id != self.id)
    }
}

impl Asked {
    fn ask(&mut self, anchor: &Anchor) -> io::Result<()> {
        *self.overlapped = OVERLAPPED {
            hEvent: raw(&self.done),
            ..Default::default()
        };
        unsafe {
            ResetEvent(raw(&self.done))?;
            let asked = ReadDirectoryChangesW(
                anchor.raw(),
                self.buffer.as_mut_ptr().cast(),
                BUFFER as u32,
                true,
                FILE_NOTIFY_CHANGE_FILE_NAME
                    | FILE_NOTIFY_CHANGE_DIR_NAME
                    | FILE_NOTIFY_CHANGE_SIZE
                    | FILE_NOTIFY_CHANGE_LAST_WRITE
                    | FILE_NOTIFY_CHANGE_CREATION
                    | FILE_NOTIFY_CHANGE_SECURITY,
                None,
                Some(&mut *self.overlapped),
                None,
            );
            match asked {
                Err(error) if WIN32_ERROR::from_error(&error) != Some(ERROR_IO_PENDING) => {
                    Err(error.into())
                }
                _ => Ok(()),
            }
        }
    }

    fn answer(&self, anchor: &Anchor) -> Result<usize, WIN32_ERROR> {
        let mut length = 0;
        let result =
            unsafe { GetOverlappedResult(anchor.raw(), &*self.overlapped, &mut length, false) };
        match result {
            Ok(()) => Ok(length as usize),
            Err(error) => Err(WIN32_ERROR::from_error(&error).unwrap_or_default()),
        }
    }

    fn bytes(&self, length: usize) -> &[u8] {
        let bytes = self.buffer.as_ptr().cast::<u8>();
        unsafe { std::slice::from_raw_parts(bytes, length.min(BUFFER)) }
    }
}

impl Folder {
    pub(crate) fn watch(root: &Path, woken: Waker) -> io::Result<Self> {
        let anchor = Anchor::open(root)?;
        let mut asked = Asked {
            buffer: Box::new([0; BUFFER / 4]),
            overlapped: Box::default(),
            done: event(true)?,
        };
        asked.ask(&anchor)?;
        Ok(Self {
            root: root.to_path_buf(),
            anchor,
            asked,
            woken,
            recoveries: 0,
        })
    }

    pub(crate) fn wait(&mut self, within: Option<Duration>) -> io::Result<Vec<Change>> {
        const WOKEN: WAIT_EVENT = WAIT_OBJECT_0;
        const CHANGED: WAIT_EVENT = WAIT_EVENT(WAIT_OBJECT_0.0 + 1);
        let within = within.map_or(INFINITE, |within| within.as_millis() as u32);
        let handles = [raw(&self.woken.0), raw(&self.asked.done)];
        match unsafe { WaitForMultipleObjects(&handles, false, within) } {
            WOKEN | WAIT_TIMEOUT => Ok(Vec::new()),
            CHANGED => self.changes(),
            WAIT_FAILED => Err(io::Error::last_os_error()),
            other => Err(io::Error::other(format!(
                "unexpected wait result {}",
                other.0
            ))),
        }
    }

    fn changes(&mut self) -> io::Result<Vec<Change>> {
        let changes = match self.asked.answer(&self.anchor) {
            Ok(0) | Err(ERROR_NOTIFY_ENUM_DIR) => None,
            Ok(length) => Some(read(self.asked.bytes(length), &self.anchor.path)?),
            Err(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND | ERROR_ACCESS_DENIED)
                if self.anchor.is_gone() =>
            {
                None
            }
            Err(error) => return Err(io::Error::from_raw_os_error(error.0 as i32)),
        };
        let Some(mut changes) = changes else {
            return self.recover();
        };
        self.recoveries = 0;
        match self.asked.ask(&self.anchor) {
            Err(_) if self.anchor.is_gone() => return self.recover(),
            asked => asked?,
        }
        changes.retain(|change| match change {
            Change::Created(path) | Change::Changed(path) => {
                path.starts_with(&self.root) || self.root.starts_with(path)
            }
            Change::Everything => true,
        });
        Ok(changes)
    }

    fn recover(&mut self) -> io::Result<Vec<Change>> {
        loop {
            self.recoveries += 1;
            if self.recoveries > RECOVERIES {
                return Err(io::Error::other("the folder does not answer any more"));
            }
            self.anchor.handle = None;
            self.anchor = Anchor::open(&self.root)?;
            match self.asked.ask(&self.anchor) {
                Err(_) if self.anchor.is_gone() => {}
                asked => return asked.map(|()| vec![Change::Everything]),
            }
        }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let mut length = 0;
        unsafe {
            if CancelIoEx(self.anchor.raw(), Some(&*self.asked.overlapped)).is_ok() {
                let _ = GetOverlappedResult(
                    self.anchor.raw(),
                    &*self.asked.overlapped,
                    &mut length,
                    true,
                );
            }
        }
    }
}

pub(crate) fn entries(
    folder: &Path,
    buffer: &mut [u64],
    mut visit: impl FnMut(&FILE_ID_EXTD_DIR_INFO, &[u16], FileId),
) -> io::Result<()> {
    let directory = File::options()
        .access_mode(FILE_LIST_DIRECTORY.0 | FILE_READ_ATTRIBUTES.0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0)
        .open(folder)?;
    let volume = FileId::of(&directory)?.volume;
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    loop {
        let read = unsafe {
            GetFileInformationByHandleEx(
                HANDLE(directory.as_raw_handle()),
                FileIdExtdDirectoryInfo,
                buffer.as_mut_ptr().cast(),
                size_of_val(buffer) as u32,
            )
        };
        if let Err(error) = read {
            return if error.code() == ERROR_NO_MORE_FILES.to_hresult() {
                Ok(())
            } else {
                Err(error.into())
            };
        }
        let mut rows = unsafe {
            std::slice::from_raw_parts(buffer.as_ptr().cast::<u16>(), size_of_val(buffer) / 2)
        };
        loop {
            if size_of_val(rows) < size_of::<FILE_ID_EXTD_DIR_INFO>() {
                return Err(invalid());
            }
            let row = unsafe {
                rows.as_ptr()
                    .cast::<FILE_ID_EXTD_DIR_INFO>()
                    .read_unaligned()
            };
            let start = std::mem::offset_of!(FILE_ID_EXTD_DIR_INFO, FileName) / 2;
            let name = rows
                .get(start..start + row.FileNameLength as usize / 2)
                .ok_or_else(invalid)?;
            let file = u128::from_le_bytes(row.FileId.Identifier);
            visit(&row, name, FileId { volume, file });
            if row.NextEntryOffset == 0 {
                break;
            }
            let next = row.NextEntryOffset as usize / 2;
            if next < start + name.len() {
                return Err(invalid());
            }
            rows = rows.get(next..).ok_or_else(invalid)?;
        }
    }
}

fn read(mut notices: &[u8], anchor: &Path) -> io::Result<Vec<Change>> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidData);
    let mut changes = Vec::new();
    loop {
        let number = |at: usize| {
            let bytes = notices.get(at..at + 4)?;
            Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
        };
        let next = number(0).ok_or_else(invalid)?;
        let action = FILE_ACTION(number(4).ok_or_else(invalid)? as u32);
        let length = number(8).ok_or_else(invalid)?;
        let name = notices.get(HEADER..HEADER + length).ok_or_else(invalid)?;
        let name: Vec<u16> = name
            .as_chunks()
            .0
            .iter()
            .map(|unit| u16::from_le_bytes(*unit))
            .collect();
        let path = anchor.join(OsString::from_wide(&name));
        changes.push(match action {
            FILE_ACTION_ADDED | FILE_ACTION_RENAMED_NEW_NAME => Change::Created(path),
            _ => Change::Changed(path),
        });
        if next == 0 {
            return Ok(changes);
        }
        notices = notices.get(next..).ok_or_else(invalid)?;
    }
}
