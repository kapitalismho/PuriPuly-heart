use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ID_INFO, FileIdInfo, GetFileInformationByHandle,
    GetFileInformationByHandleEx,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    pub volume: u64,
    pub file: u128,
}

impl FileId {
    pub fn of(file: &File) -> io::Result<Self> {
        let handle = HANDLE(file.as_raw_handle());
        let mut long = FILE_ID_INFO::default();
        let found = unsafe {
            GetFileInformationByHandleEx(
                handle,
                FileIdInfo,
                (&raw mut long).cast(),
                size_of::<FILE_ID_INFO>() as u32,
            )
        };
        if found.is_ok() {
            return Ok(Self {
                volume: long.VolumeSerialNumber,
                file: u128::from_le_bytes(long.FileId.Identifier),
            });
        }
        let mut short = BY_HANDLE_FILE_INFORMATION::default();
        unsafe { GetFileInformationByHandle(handle, &mut short) }?;
        Ok(Self {
            volume: short.dwVolumeSerialNumber.into(),
            file: u128::from(short.nFileIndexHigh) << 32 | u128::from(short.nFileIndexLow),
        })
    }

    pub fn written(self) -> [String; 2] {
        [self.volume.to_string(), self.file.to_string()]
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn a_file_is_known_through_every_handle_and_from_every_other() {
        let id = |name| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
            FileId::of(&File::open(path).unwrap()).unwrap()
        };
        assert_eq!(id("Cargo.toml"), id("Cargo.toml"));
        assert_ne!(id("Cargo.toml"), id("src/lib.rs"));
    }
}
