use std::collections::{HashMap, HashSet};

use caseless::default_case_fold_str;
use puripuly_settings::{DiscordChannel, ProcessTarget};

#[path = "../../../../process_names.rs"]
mod names;
mod source;
mod table;
mod watch;

pub use names::running;
pub(crate) use source::ProgramSource;
pub use table::{own_program, processes, supported, supported_on};
pub use watch::{Gone, Watch};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    pub parent: u32,
    pub path: Option<String>,
    pub own_user: bool,
    pub started: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Instance {
    pub pid: u32,
    pub started: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub target: ProcessTarget,
    pub name: String,
    pub count: Option<u32>,
    pub selectable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Missing {
    UnsupportedPlatform,
    NoProcess,
    Ambiguous,
    Ineligible,
}

impl Missing {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedPlatform => "unsupported_platform",
            Self::NoProcess => "no_process",
            Self::Ambiguous => "ambiguous",
            Self::Ineligible => "ineligible",
        }
    }
}

struct Root<'a> {
    place: usize,
    instance: Instance,
    path: &'a str,
}

#[derive(Default)]
struct Running<'a> {
    roots: HashMap<ProcessTarget, Vec<Root<'a>>>,
    ineligible: HashSet<ProcessTarget>,
}

pub fn programs(processes: &[Process]) -> Vec<Program> {
    let mut found: Vec<_> = Running::of(processes)
        .roots
        .into_iter()
        .map(|(target, roots)| {
            let name = name(&target, &roots);
            let order = (order(&target, &name), roots[0].place);
            (order, target, name, roots.len() == 1)
        })
        .collect();
    found.sort_by(|left, right| left.0.cmp(&right.0));
    found
        .into_iter()
        .map(|(_, target, name, selectable)| Program {
            target,
            count: count(&name),
            name,
            selectable,
        })
        .collect()
}

pub fn find(target: &ProcessTarget, processes: &[Process]) -> Result<Instance, Missing> {
    let running = Running::of(processes);
    match running.roots.get(target).map(Vec::as_slice) {
        Some([root]) => Ok(root.instance),
        Some(_) => Err(Missing::Ambiguous),
        None if running.ineligible.contains(target) => Err(Missing::Ineligible),
        None => Err(Missing::NoProcess),
    }
}

impl<'a> Running<'a> {
    fn of(processes: &'a [Process]) -> Self {
        let targets: HashMap<u32, (u32, Option<ProcessTarget>)> = processes
            .iter()
            .filter(|process| process.pid > 0)
            .map(|process| (process.pid, (process.parent, target(process))))
            .collect();
        let mut running = Self::default();
        for (place, process) in processes.iter().enumerate() {
            let Some((_, Some(target))) = targets.get(&process.pid) else {
                continue;
            };
            let path = process.path.as_deref().unwrap_or_default();
            let Some(started) = process
                .started
                .filter(|_| process.own_user && !excluded(path))
            else {
                running.ineligible.insert(target.clone());
                continue;
            };
            if !below_same_program(process, target, &targets) {
                running.roots.entry(target.clone()).or_default().push(Root {
                    place,
                    instance: Instance {
                        pid: process.pid,
                        started,
                    },
                    path,
                });
            }
        }
        running
    }
}

fn below_same_program(
    process: &Process,
    target: &ProcessTarget,
    targets: &HashMap<u32, (u32, Option<ProcessTarget>)>,
) -> bool {
    let mut visited = HashSet::from([process.pid]);
    let mut parent = process.parent;
    while visited.insert(parent) {
        let Some((above, found)) = targets.get(&parent) else {
            return false;
        };
        if found.as_ref() == Some(target) {
            return true;
        }
        parent = *above;
    }
    false
}

fn target(process: &Process) -> Option<ProcessTarget> {
    let path = process
        .path
        .as_deref()
        .filter(|path| !path.trim().is_empty())?;
    let name = default_case_fold_str(basename(path));
    if name == "vrchat.exe" {
        return ProcessTarget::vrchat(path).ok();
    }
    DiscordChannel::ALL
        .iter()
        .find(|channel| channel.executable().eq_ignore_ascii_case(&name))
        .map(|channel| ProcessTarget::Discord(*channel))
        .or_else(|| ProcessTarget::generic(path).ok())
}

fn excluded(path: &str) -> bool {
    let name = default_case_fold_str(basename(path));
    name.is_empty()
        || name.starts_with("discord")
            && ["development", "internal"]
                .iter()
                .any(|part| name.contains(part))
        || [
            "install.exe",
            "launch.exe",
            "steam.exe",
            "steamservice.exe",
            "steamwebhelper.exe",
        ]
        .contains(&name.as_str())
        || name.ends_with("launcher.exe")
        || ["updater", "update", "installer", "setup", "uninstall"]
            .iter()
            .any(|part| name.contains(part))
}

fn basename(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

fn name(target: &ProcessTarget, roots: &[Root<'_>]) -> String {
    let name = match target {
        ProcessTarget::Vrchat(_) => "VRChat",
        ProcessTarget::Discord(DiscordChannel::Stable) => "Discord Stable",
        ProcessTarget::Discord(DiscordChannel::Ptb) => "Discord PTB",
        ProcessTarget::Discord(DiscordChannel::Canary) => "Discord Canary",
        ProcessTarget::Generic(_) => {
            let file = basename(roots[0].path);
            match file.rsplit_once('.') {
                Some((stem, _)) if stem.contains(|character| character != '.') => stem,
                _ => file,
            }
        }
    };
    if roots.len() > 1 {
        format!("{name} ({})", roots.len())
    } else {
        name.to_owned()
    }
}

fn count(name: &str) -> Option<u32> {
    let (_, count) = name.rsplit_once(" (")?;
    count.strip_suffix(')')?.parse().ok()
}

fn order(target: &ProcessTarget, name: &str) -> (u8, String, String) {
    match target {
        ProcessTarget::Vrchat(_) => (0, String::new(), String::new()),
        ProcessTarget::Discord(channel) => {
            let place = match channel {
                DiscordChannel::Stable => 1,
                DiscordChannel::Ptb => 2,
                DiscordChannel::Canary => 3,
            };
            (place, String::new(), String::new())
        }
        ProcessTarget::Generic(path) => (4, default_case_fold_str(name), path.clone()),
    }
}
