use serde::{Deserialize, Serialize};
use windows::Win32::Globalization::{LCMAP_LOWERCASE, LCMapStringEx, LOCALE_NAME_INVARIANT};

use crate::Invalid;
use crate::ids::DiscordChannel;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawTarget", into = "RawTarget")]
pub enum CaptureTarget {
    #[default]
    DefaultOutput,
    NamedOutput(String),
    Process(ProcessTarget),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProcessTarget {
    Generic(String),
    Vrchat(String),
    Discord(DiscordChannel),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TargetKind {
    #[default]
    DefaultOutputDevice,
    NamedOutputDevice,
    Process,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct RawTarget {
    kind: TargetKind,
    device_name: Option<String>,
    process: Option<RawProcess>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ProcessKind {
    GenericExecutable,
    Vrchat,
    Discord,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawProcess {
    kind: ProcessKind,
    #[serde(default)]
    executable_identity: Option<String>,
    #[serde(default)]
    discord_channel: Option<String>,
    #[serde(default)]
    executable_basename: Option<String>,
}

const INVALID: Invalid = Invalid("intent.desktop_audio.capture_target");

impl TryFrom<RawTarget> for CaptureTarget {
    type Error = Invalid;

    fn try_from(raw: RawTarget) -> Result<Self, Invalid> {
        match (raw.kind, raw.device_name, raw.process) {
            (TargetKind::DefaultOutputDevice, None, None) => Ok(Self::DefaultOutput),
            (TargetKind::NamedOutputDevice, Some(name), None) if !name.trim().is_empty() => {
                Ok(Self::NamedOutput(name))
            }
            (TargetKind::Process, None, Some(process)) => process.try_into().map(Self::Process),
            _ => Err(INVALID),
        }
    }
}

impl TryFrom<RawProcess> for ProcessTarget {
    type Error = Invalid;

    fn try_from(raw: RawProcess) -> Result<Self, Invalid> {
        let path = raw.executable_identity.as_deref();
        match (raw.kind, path, raw.discord_channel, raw.executable_basename) {
            (ProcessKind::GenericExecutable, Some(path), None, None) => Self::generic(path),
            (ProcessKind::Vrchat, Some(path), None, None) => Self::vrchat(path),
            (ProcessKind::Discord, None, Some(channel), basename) => {
                let channel =
                    DiscordChannel::parse(&channel.trim().to_lowercase()).ok_or(INVALID)?;
                match basename {
                    Some(name) if name != channel.executable() => Err(INVALID),
                    _ => Ok(Self::Discord(channel)),
                }
            }
            _ => Err(INVALID),
        }
    }
}

impl From<CaptureTarget> for RawTarget {
    fn from(target: CaptureTarget) -> Self {
        let (kind, device_name, process) = match target {
            CaptureTarget::DefaultOutput => (TargetKind::DefaultOutputDevice, None, None),
            CaptureTarget::NamedOutput(name) => (TargetKind::NamedOutputDevice, Some(name), None),
            CaptureTarget::Process(process) => (TargetKind::Process, None, Some(process.into())),
        };
        Self {
            kind,
            device_name,
            process,
        }
    }
}

impl From<ProcessTarget> for RawProcess {
    fn from(target: ProcessTarget) -> Self {
        let raw = |kind, executable_identity| Self {
            kind,
            executable_identity,
            discord_channel: None,
            executable_basename: None,
        };
        match target {
            ProcessTarget::Generic(path) => raw(ProcessKind::GenericExecutable, Some(path)),
            ProcessTarget::Vrchat(path) => raw(ProcessKind::Vrchat, Some(path)),
            ProcessTarget::Discord(channel) => Self {
                discord_channel: Some(channel.as_str().to_owned()),
                executable_basename: Some(channel.executable().to_owned()),
                ..raw(ProcessKind::Discord, None)
            },
        }
    }
}

impl DiscordChannel {
    pub fn executable(self) -> &'static str {
        match self {
            Self::Stable => "Discord.exe",
            Self::Ptb => "DiscordPTB.exe",
            Self::Canary => "DiscordCanary.exe",
        }
    }
}

impl ProcessTarget {
    pub fn generic(path: &str) -> Result<Self, Invalid> {
        let path = executable_identity(path)?;
        let name = basename(&path);
        if DiscordChannel::ALL
            .iter()
            .any(|channel| channel.executable().eq_ignore_ascii_case(name))
        {
            return Err(INVALID);
        }
        Ok(Self::Generic(path))
    }

    pub fn vrchat(path: &str) -> Result<Self, Invalid> {
        let path = executable_identity(path)?;
        if basename(&path) != "vrchat.exe" {
            return Err(INVALID);
        }
        Ok(Self::Vrchat(path))
    }
}

fn basename(path: &str) -> &str {
    path.rsplit('\\').next().unwrap_or(path)
}

pub fn executable_identity(path: &str) -> Result<String, Invalid> {
    let path = path.trim().replace('/', "\\");
    if [r"\\.\", r"\\?\", r"\??\", r"\Device\"]
        .iter()
        .any(|prefix| {
            path.get(..prefix.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(prefix))
        })
    {
        return Err(INVALID);
    }
    let (root, tail) = split_root(&path).ok_or(INVALID)?;
    let mut parts: Vec<&str> = Vec::new();
    for part in tail.split('\\') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    let path = lowercase(&format!("{root}\\{}", parts.join("\\")));
    if !basename(&path).ends_with(".exe") {
        return Err(INVALID);
    }
    Ok(path)
}

fn split_root(path: &str) -> Option<(&str, &str)> {
    if let Some(rest) = path.strip_prefix(r"\\") {
        let server = rest.find('\\')?;
        let share = rest[server + 1..].find('\\')?;
        let end = 2 + server + 1 + share;
        return (server > 0 && share > 0).then(|| (&path[..end], &path[end + 1..]));
    }
    let mut characters = path.char_indices();
    let (_, drive) = characters.next()?;
    let (colon, _) = characters.next().filter(|(_, next)| *next == ':')?;
    let tail = path[colon + 1..].strip_prefix('\\')?;
    drive.is_alphabetic().then(|| (&path[..=colon], tail))
}

fn lowercase(text: &str) -> String {
    let source: Vec<u16> = text.encode_utf16().collect();
    let mut target = vec![0; source.len()];
    let written = unsafe {
        LCMapStringEx(
            LOCALE_NAME_INVARIANT,
            LCMAP_LOWERCASE,
            &source,
            Some(&mut target),
            None,
            None,
            Default::default(),
        )
    };
    target.truncate(written as usize);
    String::from_utf16_lossy(&target)
}
