use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

const GENERIC_READ_WRITE: u32 = 0xC000_0000;
const DELETE: u32 = 0x0001_0000;
const SHARE_ALL: u32 = 0x7;
const TEMPORARY: u32 = 0x0000_0100;
const DELETE_ON_CLOSE: u32 = 0x0400_0000;

pub struct Grants {
    directory: TempDir,
    files: HashMap<u64, File>,
}

impl Grants {
    pub fn new() -> io::Result<Self> {
        let directory = tempfile::Builder::new().prefix("puri-writer-").tempdir()?;
        Ok(Self {
            directory,
            files: HashMap::new(),
        })
    }

    pub fn path(&self) -> &Path {
        self.directory.path()
    }

    pub fn give(&mut self, grant: u64) -> io::Result<()> {
        let file = OpenOptions::new()
            .access_mode(GENERIC_READ_WRITE | DELETE)
            .write(true)
            .create_new(true)
            .share_mode(SHARE_ALL)
            .attributes(TEMPORARY)
            .custom_flags(DELETE_ON_CLOSE)
            .open(file(self.path(), grant))?;
        self.files.insert(grant, file);
        Ok(())
    }

    pub fn revoke(&mut self, grant: u64) -> io::Result<()> {
        self.files.remove(&grant);
        match fs::remove_file(file(self.path(), grant)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    pub fn close(self) -> io::Result<()> {
        drop(self.files);
        self.directory.close()
    }
}

pub fn file(directory: &Path, grant: u64) -> PathBuf {
    directory.join(grant.to_string())
}
