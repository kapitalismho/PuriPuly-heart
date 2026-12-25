use std::fs::OpenOptions;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::time::SystemTime;

use windows::Win32::Storage::FileSystem::{FILE_FLAG_BACKUP_SEMANTICS, FILE_READ_ATTRIBUTES};
use windows::Win32::UI::Shell::{
    FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, FOF_WANTNUKEWARNING,
    SHFILEOPSTRUCTW, SHFileOperationW,
};
use windows::core::PCWSTR;

pub use puripuly_base::FileId;

pub(crate) struct Found {
    pub id: FileId,
    pub length: u64,
    pub created: SystemTime,
    pub modified: SystemTime,
    pub is_file: bool,
}

pub(crate) fn look(path: &Path) -> io::Result<Found> {
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES.0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0)
        .open(path)?;
    let about = file.metadata()?;
    Ok(Found {
        id: FileId::of(&file)?,
        length: about.len(),
        created: about.created()?,
        modified: about.modified()?,
        is_file: about.is_file(),
    })
}

pub(crate) fn recycle(path: &Path, id: FileId) -> bool {
    if !look(path).is_ok_and(|found| found.is_file && found.id == id) {
        return false;
    }
    let from: Vec<u16> = path.as_os_str().encode_wide().chain([0, 0]).collect();
    let flags = FOF_SILENT.0
        | FOF_NOCONFIRMATION.0
        | FOF_ALLOWUNDO.0
        | FOF_NOERRORUI.0
        | FOF_WANTNUKEWARNING.0;
    let mut operation = SHFILEOPSTRUCTW {
        wFunc: FO_DELETE,
        pFrom: PCWSTR(from.as_ptr()),
        fFlags: flags as u16,
        ..Default::default()
    };
    let result = unsafe { SHFileOperationW(&mut operation) };
    result == 0 && !operation.fAnyOperationsAborted.as_bool()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_took_the_place_of_the_photo_is_not_recycled() {
        let folder = tempfile::tempdir().unwrap();
        let [photo, other] = ["photo.png", "other.png"].map(|name| folder.path().join(name));
        std::fs::write(&photo, b"photo").unwrap();
        std::fs::write(&other, b"other").unwrap();
        let id = look(&photo).unwrap().id;
        std::fs::remove_file(&photo).unwrap();
        assert!(!recycle(&photo, id));
        std::fs::rename(&other, &photo).unwrap();
        assert!(!recycle(&photo, id));
        assert_eq!(std::fs::read(&photo).unwrap(), b"other");
        assert!(!recycle(folder.path(), look(folder.path()).unwrap().id));
    }
}
