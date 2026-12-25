use puripuly_settings::{CaptureTarget, DiscordChannel, Invalid, ProcessTarget};

use crate::evidence::{LoopbackName, LoopbackTarget};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub target: ProcessTarget,
    pub name: String,
    pub count: Option<u32>,
    pub selectable: bool,
}

pub fn loopback_value(target: &CaptureTarget) -> String {
    match target {
        CaptureTarget::DefaultOutput => "device:".to_owned(),
        CaptureTarget::NamedOutput(name) => format!("device:{name}"),
        CaptureTarget::Process(process) => process_value(process),
    }
}

pub fn loopback_target(value: &str) -> Result<CaptureTarget, Invalid> {
    let Some(process) = value.strip_prefix("process:") else {
        let name = value.strip_prefix("device:").unwrap_or(value);
        return Ok(if name.is_empty() {
            CaptureTarget::DefaultOutput
        } else {
            CaptureTarget::NamedOutput(name.to_owned())
        });
    };
    let (kind, rest) = process.split_once(':').unwrap_or((process, ""));
    Ok(CaptureTarget::Process(match kind {
        "discord" => ProcessTarget::Discord(
            DiscordChannel::parse(rest).ok_or(Invalid("audio.loopback_target"))?,
        ),
        "vrchat" => ProcessTarget::vrchat(rest)?,
        _ => ProcessTarget::generic(rest)?,
    }))
}

pub fn loopback_options(
    programs: &[Program],
    outputs: &[String],
    current: &CaptureTarget,
) -> Vec<LoopbackTarget> {
    let missing = match current {
        CaptureTarget::Process(process)
            if programs.iter().all(|program| program.target != *process) =>
        {
            Some(process)
        }
        _ => None,
    };
    let mut options: Vec<LoopbackTarget> = Vec::with_capacity(programs.len() + outputs.len() + 2);
    options.extend(missing.map(|process| LoopbackTarget {
        value: process_value(process),
        name: process_name(process, None),
        selectable: true,
        count: None,
    }));
    options.extend(programs.iter().map(|program| LoopbackTarget {
        value: process_value(&program.target),
        name: process_name(&program.target, Some(&program.name)),
        selectable: program.selectable,
        count: program.count,
    }));
    options.sort_by_key(|option| !option.selectable);
    options.push(LoopbackTarget {
        value: "device:".to_owned(),
        name: LoopbackName::Known("settings.default_option"),
        selectable: true,
        count: None,
    });
    options.extend(outputs.iter().map(|output| LoopbackTarget {
        value: format!("device:{output}"),
        name: LoopbackName::Plain(output.clone()),
        selectable: true,
        count: None,
    }));
    options
}

fn process_value(process: &ProcessTarget) -> String {
    match process {
        ProcessTarget::Generic(path) => format!("process:generic:{path}"),
        ProcessTarget::Vrchat(path) => format!("process:vrchat:{path}"),
        ProcessTarget::Discord(channel) => format!("process:discord:{channel}"),
    }
}

fn process_name(process: &ProcessTarget, found: Option<&str>) -> LoopbackName {
    match process {
        ProcessTarget::Vrchat(_) => LoopbackName::Known("settings.desktop_audio.process.vrchat"),
        ProcessTarget::Discord(channel) => LoopbackName::Known(match channel {
            DiscordChannel::Stable => "settings.desktop_audio.process.discord_stable",
            DiscordChannel::Ptb => "settings.desktop_audio.process.discord_ptb",
            DiscordChannel::Canary => "settings.desktop_audio.process.discord_canary",
        }),
        ProcessTarget::Generic(path) => {
            LoopbackName::Plain(found.filter(|name| !name.is_empty()).map_or_else(
                || {
                    let name = path.rsplit('\\').next().unwrap_or(path);
                    name.strip_suffix(".exe").unwrap_or(name).to_owned()
                },
                str::to_owned,
            ))
        }
    }
}
