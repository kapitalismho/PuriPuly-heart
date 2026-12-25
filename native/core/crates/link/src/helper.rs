use std::path::Path;

use data_encoding::{BASE64, HEXLOWER};
use serde_json::{Map, Value, json};

use crate::wire::{Handshake, Key, LONGEST_FRAME, Secret, bytes};

pub const LONGEST_LINE: usize = LONGEST_FRAME.div_ceil(3) * 4 + 128;
const LARGEST_NUMBER: u64 = (1 << 53) - 1;

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Command {
    Topic(Option<Secret>),
    Retain {
        link: u64,
        current: bool,
    },
    Drop {
        link: u64,
    },
    Send {
        link: u64,
        grant: Option<u64>,
        body: Vec<u8>,
    },
    Stop,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Event {
    Identity(Key),
    Bootstrapped,
    Listening,
    Connected {
        link: u64,
        key: Key,
        handshake: Box<Handshake>,
    },
    Frame {
        link: u64,
        body: Vec<u8>,
    },
    Sent {
        link: u64,
    },
    Disconnected {
        link: u64,
    },
    Failed(Reason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reason {
    InvalidCommand,
    StdinFailed,
    InternalError,
    StartupTimeout,
    BootstrapFailed,
    ListenFailed,
    TopicFailed,
    AccessDenied,
}

const REASONS: [Reason; 8] = [
    Reason::InvalidCommand,
    Reason::StdinFailed,
    Reason::InternalError,
    Reason::StartupTimeout,
    Reason::BootstrapFailed,
    Reason::ListenFailed,
    Reason::TopicFailed,
    Reason::AccessDenied,
];

impl Reason {
    fn code(self) -> &'static str {
        match self {
            Self::InvalidCommand => "invalid_command",
            Self::StdinFailed => "stdin_failed",
            Self::InternalError => "internal_error",
            Self::StartupTimeout => "startup_timeout",
            Self::BootstrapFailed => "bootstrap_failed",
            Self::ListenFailed => "listen_failed",
            Self::TopicFailed => "topic_failed",
            Self::AccessDenied => "access_denied",
        }
    }
}

pub struct Init {
    pub seed: Secret,
    pub grants: String,
}

fn row(line: &[u8]) -> Option<Map<String, Value>> {
    match serde_json::from_slice(line).ok()? {
        Value::Object(row) => Some(row),
        _ => None,
    }
}

fn number(row: &Map<String, Value>, name: &str) -> Option<u64> {
    let number = row.get(name)?.as_u64()?;
    (1..=LARGEST_NUMBER).contains(&number).then_some(number)
}

fn hex<const LENGTH: usize>(row: &Map<String, Value>, name: &str) -> Option<[u8; LENGTH]> {
    bytes(row.get(name)?.as_str()?)
}

fn body(row: &Map<String, Value>) -> Option<Vec<u8>> {
    let body = BASE64.decode(row.get("body")?.as_str()?.as_bytes()).ok()?;
    (1..=LONGEST_FRAME).contains(&body.len()).then_some(body)
}

impl Init {
    pub fn read(line: &[u8]) -> Option<Self> {
        let row = row(line).filter(|row| row.len() == 3)?;
        if row.get("op")?.as_str()? != "init" {
            return None;
        }
        let grants = row.get("grants")?.as_str()?;
        Path::new(grants).is_absolute().then_some(Self {
            seed: hex(&row, "seed")?,
            grants: grants.to_owned(),
        })
    }

    pub fn write(&self) -> String {
        json!({
            "op": "init",
            "seed": HEXLOWER.encode(&self.seed),
            "grants": self.grants,
        })
        .to_string()
    }
}

impl Command {
    pub fn read(line: &[u8]) -> Option<Self> {
        let row = row(line)?;
        let (fields, command) = match row.get("op")?.as_str()? {
            "stop" => (1, Self::Stop),
            "topic" => {
                let topic = match row.get("topic")? {
                    Value::Null => None,
                    _ => Some(hex(&row, "topic")?),
                };
                (2, Self::Topic(topic))
            }
            "retain" => {
                let current = row.get("current")?.as_bool()?;
                let link = number(&row, "link")?;
                (3, Self::Retain { link, current })
            }
            "drop" => {
                let link = number(&row, "link")?;
                (2, Self::Drop { link })
            }
            "send" => {
                let grant = Some(number(&row, "grant")?);
                let (link, body) = (number(&row, "link")?, body(&row)?);
                (4, Self::Send { link, grant, body })
            }
            "control" => {
                let (link, body) = (number(&row, "link")?, body(&row)?);
                let grant = None;
                (3, Self::Send { link, grant, body })
            }
            _ => return None,
        };
        (row.len() == fields).then_some(command)
    }

    pub fn write(&self) -> String {
        match self {
            Self::Topic(topic) => {
                let topic = topic.map(|topic| HEXLOWER.encode(&topic));
                json!({"op": "topic", "topic": topic})
            }
            Self::Retain { link, current } => {
                json!({"op": "retain", "link": link, "current": current})
            }
            Self::Drop { link } => json!({"op": "drop", "link": link}),
            Self::Send { link, grant, body } => {
                let body = BASE64.encode(body);
                match grant {
                    Some(grant) => {
                        json!({"op": "send", "link": link, "grant": grant, "body": body})
                    }
                    None => json!({"op": "control", "link": link, "body": body}),
                }
            }
            Self::Stop => json!({"op": "stop"}),
        }
        .to_string()
    }
}

impl Event {
    pub fn write(&self) -> String {
        match self {
            Self::Identity(key) => json!({"event": "identity", "key": key.to_string()}),
            Self::Bootstrapped => json!({"event": "bootstrapped"}),
            Self::Listening => json!({"event": "listening"}),
            Self::Connected {
                link,
                key,
                handshake,
            } => json!({
                "event": "connected",
                "link": link,
                "key": key.to_string(),
                "handshake": HEXLOWER.encode(handshake.as_slice()),
            }),
            Self::Frame { link, body } => {
                json!({"event": "frame", "link": link, "body": BASE64.encode(body)})
            }
            Self::Sent { link } => json!({"event": "sent", "link": link}),
            Self::Disconnected { link } => json!({"event": "disconnected", "link": link}),
            Self::Failed(reason) => json!({"event": "error", "reason": reason.code()}),
        }
        .to_string()
    }

    pub fn read(line: &[u8]) -> Option<Self> {
        let row = row(line)?;
        let link = || number(&row, "link");
        Some(match row.get("event")?.as_str()? {
            "identity" => Self::Identity(Key(hex(&row, "key")?)),
            "bootstrapped" => Self::Bootstrapped,
            "listening" => Self::Listening,
            "connected" => Self::Connected {
                link: link()?,
                key: Key(hex(&row, "key")?),
                handshake: Box::new(hex(&row, "handshake")?),
            },
            "frame" => Self::Frame {
                link: link()?,
                body: body(&row)?,
            },
            "sent" => Self::Sent { link: link()? },
            "disconnected" => Self::Disconnected { link: link()? },
            "error" => {
                let reason = row.get("reason")?.as_str()?;
                Self::Failed(REASONS.into_iter().find(|known| known.code() == reason)?)
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_helper_is_spoken_to_in_its_own_words() {
        let hex = "ab".repeat(32);
        let init = Init {
            seed: [0xab; 32],
            grants: r"C:\grants".into(),
        };
        assert_eq!(
            init.write(),
            format!(r#"{{"op":"init","seed":"{hex}","grants":"C:\\grants"}}"#)
        );
        let send = |grant| Command::Send {
            link: 3,
            grant,
            body: b"{}".to_vec(),
        };
        for (command, line) in [
            (
                Command::Topic(Some([0xab; 32])),
                format!(r#"{{"op":"topic","topic":"{hex}"}}"#).as_str(),
            ),
            (Command::Topic(None), r#"{"op":"topic","topic":null}"#),
            (
                Command::Retain {
                    link: 3,
                    current: true,
                },
                r#"{"op":"retain","link":3,"current":true}"#,
            ),
            (Command::Drop { link: 3 }, r#"{"op":"drop","link":3}"#),
            (
                send(Some(7)),
                r#"{"op":"send","link":3,"grant":7,"body":"e30="}"#,
            ),
            (send(None), r#"{"op":"control","link":3,"body":"e30="}"#),
            (Command::Stop, r#"{"op":"stop"}"#),
        ] {
            assert_eq!(command.write(), line);
        }
    }

    #[test]
    fn the_shipped_helper_is_understood() {
        let (hex, long) = ("ab".repeat(32), "cd".repeat(64));
        let connected = Event::Connected {
            link: 3,
            key: Key([0xab; 32]),
            handshake: Box::new([0xcd; 64]),
        };
        for (line, event) in [
            (
                format!(r#"{{"event":"identity","key":"{hex}"}}"#).as_str(),
                Event::Identity(Key([0xab; 32])),
            ),
            (r#"{"event":"bootstrapped"}"#, Event::Bootstrapped),
            (r#"{"event":"listening"}"#, Event::Listening),
            (
                &format!(r#"{{"event":"connected","link":3,"key":"{hex}","handshake":"{long}"}}"#),
                connected,
            ),
            (
                r#"{"event":"frame","link":3,"body":"e30="}"#,
                Event::Frame {
                    link: 3,
                    body: b"{}".to_vec(),
                },
            ),
            (r#"{"event":"sent","link":3}"#, Event::Sent { link: 3 }),
            (
                r#"{"event":"disconnected","link":3}"#,
                Event::Disconnected { link: 3 },
            ),
        ] {
            assert!(Event::read(line.as_bytes()) == Some(event), "{line}");
        }
        for reason in [
            "invalid_command",
            "stdin_failed",
            "internal_error",
            "startup_timeout",
            "bootstrap_failed",
            "listen_failed",
            "topic_failed",
            "access_denied",
        ] {
            let line = format!(r#"{{"event":"error","reason":"{reason}"}}"#);
            assert!(matches!(
                Event::read(line.as_bytes()),
                Some(Event::Failed(known)) if known.code() == reason
            ));
        }
    }
}
