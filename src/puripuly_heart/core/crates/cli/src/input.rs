use std::io::{self, BufRead, IsTerminal, Read};
use std::path::{Path, PathBuf};

use puripuly_messages::Map;
use serde_json::{Value, json};
use windows::Win32::Globalization::{CP_ACP, MB_ERR_INVALID_CHARS, MultiByteToWideChar};

use crate::arguments::Input;
use crate::output::Error;
use crate::process::interrupted;

const MAX_TRANSCRIPT: usize = 512;
const PRIVATE_NAMES: [&str; 12] = [
    "secret",
    "password",
    "api_key",
    "credential",
    "token",
    "transcript",
    "translation_text",
    "text",
    "prompt",
    "vocabulary",
    "referral",
    "identity",
];

pub fn object(input: Input) -> Result<Map, Error> {
    if let Some(path) = input.file {
        return Ok(serde_json::from_str(&file(&path)?)?);
    }
    let Some(text) = input.arguments else {
        return Ok(Map::new());
    };
    let values: Map = serde_json::from_str(&text)?;
    if holds_private_names(&values) {
        Err(Error::invalid_input())
    } else {
        Ok(values)
    }
}

fn holds_private_names(values: &Map) -> bool {
    fn inside(value: &Value) -> bool {
        match value {
            Value::Object(values) => holds_private_names(values),
            Value::Array(values) => values.iter().any(inside),
            _ => false,
        }
    }
    values.iter().any(|(name, value)| {
        let name = name.to_lowercase();
        PRIVATE_NAMES.iter().any(|private| name.contains(private)) || inside(value)
    })
}

pub fn transcript() -> Result<String, Error> {
    let mut text: String = all_of_stdin()?.chars().take(MAX_TRANSCRIPT + 3).collect();
    if text.ends_with('\n') {
        text.pop();
    }
    Ok(text)
}

pub fn text(stdin: bool, path: Option<PathBuf>) -> Result<String, Error> {
    match (stdin, path) {
        (true, None) => all_of_stdin(),
        (false, Some(path)) => file(&path),
        _ => Err(Error::invalid_input()),
    }
}

pub fn credential(stdin: bool) -> Result<String, Error> {
    if !stdin {
        return hidden("Credential: ");
    }
    let mut line = Vec::new();
    io::stdin().lock().read_until(b'\n', &mut line)?;
    let mut line = decoded(line)?;
    if let Some(end) = line.find(['\r', '\n']) {
        line.truncate(end);
    }
    Ok(line)
}

pub fn account(provider: &str, stdin: bool) -> Result<Map, Error> {
    let mut fields = Map::new();
    if stdin {
        fields = serde_json::from_str(&all_of_stdin()?)?;
    } else if provider == "qq" {
        fields.insert("qq_identity".into(), json!(hidden("QQ identity: ")?));
        fields.insert("credential".into(), json!(hidden("QQ credential: ")?));
    }
    let filled = |name| {
        fields
            .get(name)
            .and_then(Value::as_str)
            .is_some_and(|v| !v.is_empty())
    };
    let accepted = if provider == "qq" {
        fields.len() == 2 && filled("qq_identity") && filled("credential")
    } else {
        fields.is_empty()
    };
    if accepted {
        Ok(fields)
    } else {
        Err(Error::invalid_input())
    }
}

fn file(path: &Path) -> Result<String, Error> {
    Ok(plain_newlines(std::fs::read_to_string(path)?))
}

fn all_of_stdin() -> Result<String, Error> {
    let mut bytes = Vec::new();
    io::stdin().lock().read_to_end(&mut bytes)?;
    Ok(plain_newlines(decoded(bytes)?))
}

fn decoded(bytes: Vec<u8>) -> Result<String, Error> {
    String::from_utf8(bytes).or_else(|error| from_system_code_page(error.as_bytes()))
}

fn from_system_code_page(bytes: &[u8]) -> Result<String, Error> {
    let convert =
        |target| unsafe { MultiByteToWideChar(CP_ACP, MB_ERR_INVALID_CHARS, bytes, target) };
    let mut units = vec![0; convert(None) as usize];
    if units.is_empty() {
        return Err(Error::invalid_input());
    }
    convert(Some(&mut units));
    String::from_utf16(&units).map_err(|_| Error::invalid_input())
}

fn plain_newlines(text: String) -> String {
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    }
}

unsafe extern "C" {
    safe fn _getwch() -> u16;
    safe fn _putwch(unit: u16) -> u16;
}

fn hidden(prompt: &str) -> Result<String, Error> {
    const CONTROL_C: u16 = 3;
    const BACKSPACE: u16 = 8;
    const LINE_FEED: u16 = 10;
    const CARRIAGE_RETURN: u16 = 13;

    if !io::stdin().is_terminal() {
        return Err(Error::invalid_input());
    }
    let show = |text: &str| {
        for unit in text.encode_utf16() {
            _putwch(unit);
        }
    };
    show(prompt);
    let mut typed = Vec::new();
    loop {
        match _getwch() {
            LINE_FEED | CARRIAGE_RETURN => break,
            CONTROL_C => interrupted(),
            BACKSPACE => {
                typed.pop();
            }
            unit => typed.push(unit),
        }
    }
    show("\r\n");
    String::from_utf16(&typed).map_err(|_| Error::invalid_input())
}
