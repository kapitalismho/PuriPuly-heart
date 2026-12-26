use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;

const SCREENSHOT: &str = "[VRC Camera] Took screenshot to:";

#[derive(Clone, PartialEq, Eq)]
pub enum Line {
    Joining(Option<Place>),
    Entering,
    LeftRoom,
    Joined { id: String, name: Option<String> },
    Left(String),
    LocalReady(Option<String>),
    LoggedIn(Option<String>),
    Nameless,
    Unreadable,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Place {
    pub instance: String,
    pub eligible: bool,
}

const UUID: &str = "[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}";

fn pattern(pattern: &str) -> Regex {
    Regex::new(pattern).expect("the pattern is fixed")
}

static ENVELOPE: LazyLock<Regex> = LazyLock::new(|| {
    pattern(
        r"^\d{4}\.\d{2}\.\d{2} \d{2}:\d{2}:\d{2} (?:Log|Warning|Error|Debug)\s+-\s+\[Behaviour\] ?",
    )
});
static USER: LazyLock<Regex> = LazyLock::new(|| pattern(r"^usr_[A-Za-z0-9\-]+$"));
static MEMBER: LazyLock<Regex> = LazyLock::new(|| pattern(&format!("^usr_{UUID}$")));
static LOCATION: LazyLock<Regex> = LazyLock::new(|| {
    pattern(&format!(
        r"^wrld_{UUID}:[0-9]+(?:~[A-Za-z0-9_-]+(?:\([A-Za-z0-9_-]+\))?)*$"
    ))
});
static ACCESS: LazyLock<Regex> =
    LazyLock::new(|| pattern(&format!(r"^(friends|hidden|private)\(usr_{UUID}\)$")));
static METADATA: LazyLock<Regex> = LazyLock::new(|| pattern(r"^(region|nonce)\([a-zA-Z0-9_-]+\)$"));
static LOGIN: LazyLock<Regex> =
    LazyLock::new(|| pattern("(?i)^(?:performing )?post login checks for "));

impl Line {
    pub fn read(line: &str) -> Option<Self> {
        let payload = &line[ENVELOPE.find(line)?.end()..];
        if payload.starts_with("Entering Room:") {
            return Some(Self::Entering);
        }
        if payload.starts_with("Joining wrld_") {
            return Some(Self::Joining(place(&payload["Joining ".len()..])));
        }
        match payload {
            "OnLeftRoom" => return Some(Self::LeftRoom),
            "OnPlayerLeftRoom" => return None,
            _ if payload.starts_with("OnPlayerLeftRoom") => return Some(Self::Nameless),
            _ => {}
        }
        if let Some(player) = payload.strip_prefix("OnPlayerJoined ") {
            return Some(match split_user(player) {
                Some((name, id)) => Self::Joined {
                    name: MEMBER.is_match(id).then(|| known_name(name)).flatten(),
                    id: id.to_owned(),
                },
                None => Self::Nameless,
            });
        }
        if let Some(player) = payload.strip_prefix("OnPlayerLeft ") {
            return Some(match split_user(player) {
                Some((_, id)) => Self::Left(id.to_owned()),
                None => Self::Nameless,
            });
        }
        if let Some(name) = payload
            .strip_prefix("Initialized PlayerAPI \"")
            .and_then(|rest| rest.strip_suffix("\" is local"))
        {
            return Some(Self::LocalReady(known_name(name)));
        }
        if let Some(login) = LOGIN.find(payload) {
            let user = split_user(&payload[login.end()..]).map(|(_, id)| id.to_owned());
            return Some(Self::LoggedIn(user));
        }
        [
            "OnPlayerJoined",
            "OnPlayerLeft",
            "OnLeftRoom",
            "Joining wrld",
        ]
        .iter()
        .any(|verb| payload.starts_with(verb))
        .then_some(Self::Unreadable)
    }
}

fn split_user(player: &str) -> Option<(&str, &str)> {
    let (name, id) = player.strip_suffix(')')?.rsplit_once(" (")?;
    USER.is_match(id).then_some((name, id))
}

fn known_name(name: &str) -> Option<String> {
    (!name.is_empty() && !name.contains(char::REPLACEMENT_CHARACTER)).then(|| name.to_owned())
}

fn place(instance: &str) -> Option<Place> {
    LOCATION.is_match(instance).then(|| Place {
        eligible: eligible(instance),
        instance: instance.to_owned(),
    })
}

fn eligible(instance: &str) -> bool {
    let mut access = None;
    let mut modifiers = Vec::new();
    for token in instance.split('~').skip(1) {
        if access.is_none()
            && let Some(found) = ACCESS.captures(token)
        {
            access = found.get(1).map(|kind| kind.as_str());
            continue;
        }
        let modifier = match METADATA.captures(token).and_then(|found| found.get(1)) {
            Some(kind) => kind.as_str(),
            None if token == "canRequestInvite" => token,
            None => return false,
        };
        if modifiers.contains(&modifier) {
            return false;
        }
        modifiers.push(modifier);
    }
    access.is_some_and(|access| access == "private" || !modifiers.contains(&"canRequestInvite"))
}

pub fn screenshot(line: &str) -> Option<PathBuf> {
    let (_, path) = line.split_once(SCREENSHOT)?;
    let path = Path::new(path.trim().trim_matches(['"', '\r']));
    let picture = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"));
    (picture && path.is_absolute()).then(|| path.to_owned())
}
