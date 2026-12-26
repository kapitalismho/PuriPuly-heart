use std::fmt;

use data_encoding::BASE32_NOPAD;
use sha2::{Digest, Sha256};

use crate::wire::{Secret, Token, VERSION, is_space};

const PREFIX: &str = "PURI";
const CODE: usize = 60;
const BODY: usize = 1 + 32 + 16 + 8;
const CHECK: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Group {
    pub secret: Secret,
    pub session: Token,
    pub until_ms: u64,
}

impl fmt::Debug for Group {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Group")
    }
}

impl Group {
    pub fn read(text: &str) -> Option<Self> {
        let code: String = text
            .chars()
            .filter(|character| !is_space(*character))
            .flat_map(char::to_uppercase)
            .collect();
        let raw = BASE32_NOPAD
            .decode(code.strip_prefix(PREFIX)?.trim_end_matches('=').as_bytes())
            .ok()?;
        let (body, check) = raw.split_at_checked(BODY)?;
        if check != &Sha256::digest(body)[..CHECK] || u64::from(body[0]) != VERSION {
            return None;
        }
        let until = u64::from_be_bytes(body[49..].try_into().ok()?);
        Some(Self {
            secret: body[1..33].try_into().ok()?,
            session: Token(body[33..49].try_into().ok()?),
            until_ms: until.saturating_mul(1_000),
        })
    }

    pub fn write(&self) -> String {
        let mut body = Vec::with_capacity(BODY + CHECK);
        body.push(VERSION as u8);
        body.extend(self.secret);
        body.extend(self.session.0);
        body.extend((self.until_ms / 1_000).to_be_bytes());
        let check = Sha256::digest(&body);
        body.extend(&check[..CHECK]);
        PREFIX.to_owned() + &BASE32_NOPAD.encode(&body)
    }
}

pub fn contains_invitation(text: &str) -> bool {
    let code: String = text
        .chars()
        .filter(|character| !is_space(*character))
        .collect();
    code.match_indices(PREFIX).any(|(at, _)| {
        let mut letters = code[at + PREFIX.len()..].bytes();
        letters
            .by_ref()
            .take(CODE)
            .filter(|letter| matches!(letter, b'A'..=b'Z' | b'2'..=b'7'))
            .count()
            == CODE
    })
}
