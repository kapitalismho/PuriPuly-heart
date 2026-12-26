use std::fmt::{self, Write};
use std::sync::Arc;

use data_encoding::HEXLOWER;
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

pub const VERSION: u64 = 1;
pub const LONGEST_FRAME: usize = 32 * 1024;
const LONGEST_ID: usize = 256;
const LONGEST_SCOPE: usize = 80;
const LARGEST_GENERATION: u64 = (1 << 53) - 1;
const LONGEST_SECONDS: f64 = 1e308;

pub type Secret = [u8; 32];
pub type Handshake = [u8; 64];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(pub [u8; 32]);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Token(pub [u8; 16]);

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Unit {
    pub id: Arc<str>,
    pub text: Arc<str>,
    pub delay_ms: u64,
    pub sealed: Option<Sealed>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sealed {
    pub gap_ms: Option<u64>,
    pub at_pause: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Frame {
    OtherVersion,
    Register(Option<Register>),
    Challenge(Option<Token>),
    Proof(Option<Secret>),
    Hello(Option<Hello>),
    State { generation: u64, says: Option<Says> },
    Heartbeat { generation: u64 },
    Withdraw { left: bool },
    Original(Original),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Register {
    pub run: Token,
    pub mac: Secret,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Hello {
    pub member: Arc<str>,
    pub instance: Arc<str>,
    pub run: Token,
    pub scope: Arc<str>,
    pub mac: Secret,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Says {
    pub ready: bool,
    pub wants: bool,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Original {
    pub scope: Arc<str>,
    pub sender: Arc<str>,
    pub run: Token,
    pub generation: u64,
    pub unit: Option<Unit>,
}

pub enum Field<'a> {
    Text(&'a str),
    List(&'a [&'a str]),
}

impl Token {
    pub fn read(text: &str) -> Option<Self> {
        bytes(text).map(Self)
    }
}

impl fmt::Display for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        HEXLOWER.encode_display(&self.0).fmt(formatter)
    }
}

impl fmt::Display for Token {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        HEXLOWER.encode_display(&self.0).fmt(formatter)
    }
}

macro_rules! hidden {
    ($($name:ident),*) => {
        $(impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(stringify!($name))
            }
        })*
    };
}

hidden!(Key, Token, Unit, Hello, Original);

pub fn bytes<const LENGTH: usize>(text: &str) -> Option<[u8; LENGTH]> {
    if text.len() != LENGTH * 2 {
        return None;
    }
    let mut bytes = [0; LENGTH];
    HEXLOWER.decode_mut(text.as_bytes(), &mut bytes).ok()?;
    Some(bytes)
}

pub fn packed(fields: &[Field]) -> String {
    let mut packed = format!("[\"puripuly-source\",{VERSION}");
    for field in fields {
        packed.push(',');
        match field {
            Field::Text(text) => quote(text, &mut packed),
            Field::List(texts) => {
                packed.push('[');
                for (index, text) in texts.iter().enumerate() {
                    if index > 0 {
                        packed.push(',');
                    }
                    quote(text, &mut packed);
                }
                packed.push(']');
            }
        }
    }
    packed.push(']');
    packed
}

fn quote(text: &str, packed: &mut String) {
    packed.push('"');
    for character in text.chars() {
        match character {
            '"' => packed.push_str("\\\""),
            '\\' => packed.push_str("\\\\"),
            '\n' => packed.push_str("\\n"),
            '\r' => packed.push_str("\\r"),
            '\t' => packed.push_str("\\t"),
            '\u{8}' => packed.push_str("\\b"),
            '\u{c}' => packed.push_str("\\f"),
            ' '..='~' => packed.push(character),
            _ => {
                for unit in character.encode_utf16(&mut [0; 2]) {
                    let _ = write!(packed, "\\u{unit:04x}");
                }
            }
        }
    }
    packed.push('"');
}

pub fn digest(fields: &[Field]) -> Secret {
    Sha256::digest(packed(fields)).into()
}

pub fn derive(secret: &[u8], fields: &[Field]) -> Secret {
    keyed(secret, &[], fields).finalize().into_bytes().into()
}

pub fn proof(secret: &[u8], binding: &Handshake, fields: &[Field]) -> Secret {
    keyed(secret, binding, fields)
        .finalize()
        .into_bytes()
        .into()
}

pub fn proves(mac: &Secret, secret: &[u8], binding: &Handshake, fields: &[Field]) -> bool {
    keyed(secret, binding, fields).verify_slice(mac).is_ok()
}

fn keyed(secret: &[u8], binding: &[u8], fields: &[Field]) -> Hmac<Sha256> {
    let mut mac = Hmac::new_from_slice(secret).expect("a key of any length is accepted");
    mac.update(binding);
    mac.update(packed(fields).as_bytes());
    mac
}

pub fn is_space(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

impl Unit {
    pub fn valid(&self) -> bool {
        text_within(&self.id, LONGEST_ID)
            && text_within(&self.text, LONGEST_FRAME)
            && !self.text.chars().all(is_space)
    }

    fn read(frame: &Map<String, Value>) -> Option<Self> {
        let (gap, seal) = (frame.get("gap")?, frame.get("seal")?);
        let gap_ms = match gap {
            Value::Null => None,
            gap => Some(milliseconds(gap)?),
        };
        let sealed = match (frame.get("estimated")?.as_bool()?, seal) {
            (true, Value::Null) if gap_ms.is_none() => None,
            (false, seal) => Some(Sealed {
                gap_ms,
                at_pause: match seal.as_str()? {
                    "silence" => false,
                    "decay" => true,
                    _ => return None,
                },
            }),
            _ => return None,
        };
        let unit = Self {
            id: frame.get("id")?.as_str()?.into(),
            text: frame.get("text")?.as_str()?.into(),
            delay_ms: milliseconds(frame.get("delay")?)?,
            sealed,
        };
        unit.valid().then_some(unit)
    }
}

fn text_within(text: &str, longest: usize) -> bool {
    !text.is_empty() && text.chars().nth(longest).is_none()
}

fn milliseconds(seconds: &Value) -> Option<u64> {
    let seconds = seconds.as_f64()?;
    (0.0..=LONGEST_SECONDS)
        .contains(&seconds)
        .then(|| (seconds * 1_000.0).round() as u64)
}

fn seconds(milliseconds: u64) -> f64 {
    milliseconds as f64 / 1_000.0
}

impl Frame {
    pub fn read(body: &[u8]) -> Option<Self> {
        let Value::Object(frame) = serde_json::from_slice(body).ok()? else {
            return None;
        };
        let text = |name: &str| frame.get(name).and_then(Value::as_str);
        let token = |name: &str| text(name).and_then(Token::read);
        let mac = || text("mac").and_then(bytes);
        let generation = || {
            let generation = frame.get("generation")?.as_u64()?;
            (1..=LARGEST_GENERATION)
                .contains(&generation)
                .then_some(generation)
        };
        let kind = text("type")?;
        if matches!(kind, "register" | "challenge" | "proof" | "hello")
            && frame.get("v").and_then(Value::as_u64) != Some(VERSION)
        {
            return Some(Self::OtherVersion);
        }
        Some(match kind {
            "register" => Self::Register(
                token("run")
                    .zip(mac())
                    .map(|(run, mac)| Register { run, mac }),
            ),
            "challenge" => Self::Challenge(token("nonce")),
            "proof" => Self::Proof(mac()),
            "hello" => Self::Hello((|| {
                Some(Hello {
                    member: text("member")?.into(),
                    instance: text("instance")?.into(),
                    run: token("run")?,
                    scope: text("scope")
                        .filter(|scope| text_within(scope, LONGEST_SCOPE))?
                        .into(),
                    mac: mac()?,
                })
            })()),
            "state" => {
                let flag = |name: &str| frame.get(name).and_then(Value::as_bool);
                Self::State {
                    generation: generation()?,
                    says: flag("ready")
                        .zip(flag("want"))
                        .map(|(ready, wants)| Says { ready, wants }),
                }
            }
            "heartbeat" => Self::Heartbeat {
                generation: generation()?,
            },
            "withdraw" => Self::Withdraw {
                left: frame.get("left") == Some(&Value::Bool(true)),
            },
            "original" => Self::Original(Original {
                scope: text("session")?.into(),
                sender: text("sender")?.into(),
                run: token("run")?,
                generation: generation()?,
                unit: Unit::read(&frame),
            }),
            _ => return None,
        })
    }

    pub fn write(&self) -> Vec<u8> {
        let mac = |mac: &Secret| HEXLOWER.encode(mac);
        let frame = match self {
            Self::Register(Some(Register { run, mac: proof })) => json!({
                "type": "register", "v": VERSION, "run": run.to_string(), "mac": mac(proof),
            }),
            Self::Challenge(Some(nonce)) => json!({
                "type": "challenge", "v": VERSION, "nonce": nonce.to_string(),
            }),
            Self::Proof(Some(proof)) => json!({
                "type": "proof", "v": VERSION, "mac": mac(proof),
            }),
            Self::Hello(Some(hello)) => json!({
                "type": "hello",
                "v": VERSION,
                "member": &*hello.member,
                "instance": &*hello.instance,
                "run": hello.run.to_string(),
                "scope": &*hello.scope,
                "mac": mac(&hello.mac),
            }),
            Self::State {
                generation,
                says: Some(Says { ready, wants }),
            } => json!({
                "type": "state", "generation": generation, "ready": ready, "want": wants,
            }),
            Self::Heartbeat { generation } => json!({
                "type": "heartbeat", "generation": generation,
            }),
            Self::Withdraw { left } => json!({"type": "withdraw", "left": left}),
            Self::Original(Original {
                scope,
                sender,
                run,
                generation,
                unit: Some(unit),
            }) => json!({
                "type": "original",
                "session": &**scope,
                "sender": &**sender,
                "run": run.to_string(),
                "generation": generation,
                "id": &*unit.id,
                "text": &*unit.text,
                "gap": unit.sealed.and_then(|sealed| sealed.gap_ms).map(seconds),
                "seal": unit.sealed.map(|sealed| if sealed.at_pause { "decay" } else { "silence" }),
                "delay": seconds(unit.delay_ms),
                "estimated": unit.sealed.is_none(),
            }),
            _ => unreachable!("only whole frames are written"),
        };
        frame.to_string().into_bytes()
    }

    pub fn sensitive(&self) -> bool {
        matches!(self, Self::Hello(_) | Self::Original(_))
    }
}
