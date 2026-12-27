use std::fs::File;
use std::os::windows::io::AsRawHandle;

use puripuly_audio::program::{Gone, Instance, Watch, own_program, running};
use puripuly_settings::ProcessTarget;
use windows::Wdk::Storage::FileSystem::{FILE_INFORMATION_CLASS, NtQueryInformationFile};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::IO_STATUS_BLOCK;

const EPOCH_100NS: u64 = 116_444_736_000_000_000;
const PROCESSES_USING_FILE: FILE_INFORMATION_CLASS = FILE_INFORMATION_CLASS(47);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub instance: Instance,
    pub target: Option<ProcessTarget>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Games {
    pub count: usize,
    pub newest: Option<Found>,
}

pub fn games(program: &str, current: Option<&Game>) -> windows::core::Result<Games> {
    let running = running(program)?;
    let count = running.len();
    let newest = if count == 0 {
        None
    } else if let Some(current) = current
        && current.watch.is_some()
        && count == 1
        && running.contains(&current.found.instance.pid)
    {
        Some(current.found.clone())
    } else {
        running
            .into_iter()
            .filter_map(own_program)
            .filter_map(|(instance, path)| game(instance, &path, program))
            .max_by_key(|found| found.instance.started)
    };
    Ok(Games { count, newest })
}

fn game(instance: Instance, path: &str, program: &str) -> Option<Found> {
    if !path.rsplit('\\').next()?.eq_ignore_ascii_case(program) {
        return None;
    }
    Some(Found {
        instance,
        target: ProcessTarget::vrchat(path).ok(),
    })
}

pub struct Game {
    pub found: Found,
    pub watch: Option<Watch>,
    pub unwatchable: bool,
}

impl Game {
    pub fn new(found: Found) -> Self {
        Self {
            found,
            watch: None,
            unwatchable: false,
        }
    }

    pub fn watch(&mut self) -> Result<(), Gone> {
        self.watch = Some(Watch::open(self.found.instance)?);
        Ok(())
    }

    pub fn started(&self) -> f64 {
        self.found.instance.started.saturating_sub(EPOCH_100NS) as f64 / 10_000_000.0
    }

    pub fn holds(&self, file: &File) -> bool {
        let mut io = IO_STATUS_BLOCK::default();
        let mut using = [0_usize; 129];
        let status = unsafe {
            NtQueryInformationFile(
                HANDLE(file.as_raw_handle()),
                &mut io,
                using.as_mut_ptr().cast(),
                size_of_val(&using) as u32,
                PROCESSES_USING_FILE,
            )
        };
        let pid = self.found.instance.pid as usize;
        status.is_ok() && using[1..].iter().take(using[0]).any(|user| *user == pid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_that_took_over_a_number_is_looked_at() {
        let original = Instance {
            pid: 12,
            started: 100,
        };
        let replacement = Instance {
            pid: 12,
            started: 200,
        };
        let path = r"C:\games\VRChat.exe";
        let first = game(original, path, "vrchat.exe").unwrap();
        assert!(game(replacement, r"C:\games\other.exe", "vrchat.exe").is_none());
        let next = game(replacement, path, "vrchat.exe").unwrap();
        assert_ne!(first.instance, next.instance);
    }
}
