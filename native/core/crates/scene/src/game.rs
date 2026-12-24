use std::collections::BTreeSet;
use std::fs::File;
use std::os::windows::io::AsRawHandle;

use puripuly_audio::program::{Gone, Instance, Process, Watch, processes};
use puripuly_settings::ProcessTarget;
use windows::Wdk::Storage::FileSystem::{FILE_INFORMATION_CLASS, NtQueryInformationFile};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::IO_STATUS_BLOCK;
use windows::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE};
use windows::core::Owned;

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

pub struct Scout {
    program: String,
    known: Option<(BTreeSet<u32>, Games)>,
}

impl Scout {
    pub fn new(program: String) -> Self {
        Self {
            program,
            known: None,
        }
    }

    pub fn forget(&mut self) {
        self.known = None;
    }

    pub fn look(&mut self) -> windows::core::Result<Games> {
        let running = puripuly_vrchat::running(&self.program)?;
        if running.is_empty() {
            self.known = None;
            return Ok(Games::default());
        }
        if let Some((_, games)) = self.known.as_ref().filter(|(known, _)| *known == running) {
            return Ok(games.clone());
        }
        let found: Vec<_> = processes()?
            .into_iter()
            .filter(|process| running.contains(&process.pid))
            .collect();
        let games = Games {
            count: running.len(),
            newest: found
                .iter()
                .filter_map(game)
                .max_by_key(|found| found.instance.started),
        };
        let whole = |process: &Process| process.path.is_some() && process.started.is_some();
        self.known = (found.len() == running.len() && found.iter().all(whole))
            .then(|| (running, games.clone()));
        Ok(games)
    }
}

fn game(process: &Process) -> Option<Found> {
    let path = process.path.as_deref().filter(|_| process.own_user)?;
    Some(Found {
        instance: Instance {
            pid: process.pid,
            started: process.started?,
        },
        target: ProcessTarget::vrchat(path).ok(),
    })
}

pub struct Game {
    pub found: Found,
    pub watch: Option<Watch>,
    pub exit: Option<Owned<HANDLE>>,
    pub unwatchable: bool,
}

impl Game {
    pub fn new(found: Found) -> Self {
        Self {
            found,
            watch: None,
            exit: None,
            unwatchable: false,
        }
    }

    pub fn watch(&mut self) -> Result<(), Gone> {
        self.watch = Some(Watch::open(self.found.instance)?);
        self.exit = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, false, self.found.instance.pid) }
            .ok()
            .map(|handle| unsafe { Owned::new(handle) });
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
