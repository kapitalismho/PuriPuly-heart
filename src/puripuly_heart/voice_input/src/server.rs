#[cfg(windows)]
use windows::{
    core::PWSTR,
    Wdk::System::SystemInformation::{NtQuerySystemInformation, SYSTEM_INFORMATION_CLASS},
    Win32::{Foundation::UNICODE_STRING, System::ProcessStatus::K32EnumProcesses},
};

pub struct Watch {
    #[cfg(windows)]
    program: &'static str,
    #[cfg(windows)]
    others: Vec<u32>,
}

impl Watch {
    #[cfg(windows)]
    pub fn new(program: &'static str) -> Self { Self { program, others: Vec::new() } }

    #[cfg(not(windows))]
    pub fn new(_program: &'static str) -> Self { Self {} }

    #[cfg(windows)]
    pub fn may_run(&mut self) -> bool {
        let Some(running) = running() else { return true };
        let mut others = self.others.iter();
        let found = running.iter()
            .filter(|pid| !others.any(|other| other == *pid))
            .any(|pid| name(*pid).is_some_and(|name| name.eq_ignore_ascii_case(self.program)));
        if !found { self.others = running; }
        found
    }

    #[cfg(not(windows))]
    pub fn may_run(&mut self) -> bool { true }
}

#[cfg(windows)]
fn running() -> Option<Vec<u32>> {
    let mut pids = vec![0; 1024];
    loop {
        let size = size_of_val(&pids[..]) as u32;
        let mut filled = 0;
        unsafe { K32EnumProcesses(pids.as_mut_ptr(), size, &mut filled) }.ok().ok()?;
        if filled < size {
            pids.truncate(filled as usize / size_of::<u32>());
            return Some(pids);
        }
        pids.resize(pids.len() * 2, 0);
    }
}

#[cfg(windows)]
fn name(pid: u32) -> Option<String> {
    #[repr(C)]
    struct ProcessIdInformation { process: usize, image: UNICODE_STRING }
    const PROCESS_ID_INFORMATION: SYSTEM_INFORMATION_CLASS = SYSTEM_INFORMATION_CLASS(0x58);
    let mut path = vec![0_u16; 32_767];
    let mut information = ProcessIdInformation {
        process: pid as usize,
        image: UNICODE_STRING {
            Length: 0,
            MaximumLength: size_of_val(&path[..]) as u16,
            Buffer: PWSTR(path.as_mut_ptr()),
        },
    };
    unsafe {
        NtQuerySystemInformation(
            PROCESS_ID_INFORMATION, (&raw mut information).cast(),
            size_of::<ProcessIdInformation>() as u32, &mut 0,
        )
    }.ok().ok()?;
    let path = String::from_utf16_lossy(&path[..usize::from(information.image.Length) / 2]);
    path.rsplit('\\').next().map(str::to_owned)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::{env, fs, process::{Command, Stdio}};

    #[test]
    fn the_program_is_noticed_for_as_long_as_it_runs() {
        const PROGRAM: &str = "puripuly-stand-in-server.exe";
        let folder = env::temp_dir().join(format!("puripuly-server-{}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        let system = env::var("SystemRoot").unwrap();
        fs::copy(format!("{system}\\System32\\ping.exe"), folder.join(PROGRAM)).unwrap();
        let mut watch = Watch::new(PROGRAM);
        assert!(!watch.may_run());
        assert!(!watch.may_run());
        let mut child = Command::new(folder.join(PROGRAM)).args(["-n", "30", "127.0.0.1"])
            .stdout(Stdio::null()).spawn().unwrap();
        let seen = [watch.may_run(), watch.may_run(), Watch::new(PROGRAM).may_run()];
        child.kill().unwrap();
        child.wait().unwrap();
        drop(child);
        let after = watch.may_run();
        fs::remove_dir_all(&folder).unwrap();
        assert_eq!((seen, after), ([true; 3], false));
    }
}
