use std::collections::BTreeSet;
use std::fs::File;
use std::os::windows::io::AsRawHandle;

use puripuly_audio::program::{Gone, Instance, Process, Watch, file_name, processes};
use puripuly_settings::ProcessTarget;
use windows::Wdk::Storage::FileSystem::{FILE_INFORMATION_CLASS, NtQueryInformationFile};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::IO::IO_STATUS_BLOCK;
use windows::Win32::System::ProcessStatus::K32EnumProcesses;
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
    known: Option<Known>,
}

struct Known {
    everyone: Vec<u32>,
    running: BTreeSet<u32>,
    games: Games,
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
        let everyone = everyone()?;
        if let Some(known) = &mut self.known
            && known.holds(&everyone, &self.program)
        {
            known.everyone = everyone;
            return Ok(known.games.clone());
        }
        let running = puripuly_vrchat::running(&self.program)?;
        let games = match self.known.take() {
            Some(known) if known.running == running => known.games,
            _ if running.is_empty() => Games::default(),
            _ => {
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
                if found.len() != running.len() || !found.iter().all(whole) {
                    return Ok(games);
                }
                games
            }
        };
        self.known = Some(Known {
            everyone,
            running,
            games: games.clone(),
        });
        Ok(games)
    }
}

impl Known {
    fn holds(&self, everyone: &[u32], program: &str) -> bool {
        let mut before = self.everyone.iter();
        self.running.iter().all(|pid| everyone.contains(pid))
            && everyone
                .iter()
                .filter(|pid| !before.any(|known| known == *pid))
                .all(|pid| {
                    !self.running.contains(pid)
                        && file_name(*pid).is_some_and(|name| !name.eq_ignore_ascii_case(program))
                })
    }
}

fn everyone() -> windows::core::Result<Vec<u32>> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_that_took_over_a_number_is_looked_at() {
        let me = std::process::id();
        let program = file_name(me).unwrap();
        let known = Known {
            everyone: vec![0, me, 4],
            running: BTreeSet::new(),
            games: Games::default(),
        };
        assert!(known.holds(&[0, me, 4], &program));
        assert!(!known.holds(&[0, 4, me], &program));
        assert!(known.holds(&[0, 4, me], "another.exe"));
        assert!(!known.holds(&[0, 4, u32::MAX - 3], "another.exe"));
        let watched = Known {
            running: BTreeSet::from([me]),
            ..known
        };
        assert!(watched.holds(&[0, me, 4], "another.exe"));
        assert!(!watched.holds(&[0, 4, me], "another.exe"));
    }
}
