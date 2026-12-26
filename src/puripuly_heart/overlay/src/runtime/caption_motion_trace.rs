use std::collections::VecDeque;
use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;

use crate::presentation::PresentationDiagnosticRecord;

pub(super) const FILE_NAME: &str = "caption-motion-timing.json";
const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

pub(super) fn requested(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

#[derive(Serialize)]
pub(super) struct ShutdownTrace {
    pub schema_version: u8,
    pub records: VecDeque<PresentationDiagnosticRecord>,
    pub dropped_records: u64,
    pub logger_dropped_records: u64,
    pub reliable_delivery_failures: u64,
    pub completed: bool,
    pub primary_failure_reason: Option<&'static str>,
    pub cleanup_failure_reason: Option<&'static str>,
}

impl ShutdownTrace {
    pub(super) fn write_to(mut self, directory: &Path) -> io::Result<()> {
        for record in &mut self.records {
            record.content_identity = None;
        }
        let bytes = serde_json::to_vec(&self)?;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trace file limit",
            ));
        }
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(FILE_NAME))?;
        output.write_all(&bytes)
    }
}
