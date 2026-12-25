use std::borrow::Cow;
use std::io::{self, Write};

use puripuly_messages::Map;
use serde::Serialize;
use serde_json::json;
use serde_json::ser::Formatter;

pub struct Error {
    pub code: Cow<'static, str>,
    message: Cow<'static, str>,
}

impl Error {
    pub fn new(code: impl Into<Cow<'static, str>>, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn invalid_input() -> Self {
        Self::new("invalid_input", "Invalid local input or arguments")
    }

    pub fn malformed(message: &'static str) -> Self {
        Self::new("malformed_response", message)
    }

    pub fn leaves_execution_unknown(&self) -> bool {
        matches!(
            &*self.code,
            "unknown_execution" | "instance_unavailable" | "connection_lost"
        )
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::InvalidData {
            Self::invalid_input()
        } else {
            Self::new(
                "invalid_input",
                "Local input or control resource could not be accessed",
            )
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(_: serde_json::Error) -> Self {
        Self::invalid_input()
    }
}

pub fn emit(value: Map) -> Result<(), Error> {
    write_line(io::stdout().lock(), value)?;
    Ok(())
}

pub fn report(error: &Error) -> i32 {
    let mut value = Map::new();
    value.insert(
        "error".into(),
        json!({ "code": error.code, "message": error.message }),
    );
    let _ = write_line(io::stderr().lock(), value);
    if matches!(&*error.code, "unknown_execution" | "startup_unknown") {
        7
    } else {
        3
    }
}

fn write_line(mut target: impl Write, value: Map) -> io::Result<()> {
    let mut line = Map::new();
    line.insert("output_version".into(), json!(1));
    line.extend(value);
    let mut bytes = Vec::new();
    line.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes, Spaced,
    ))?;
    bytes.push(b'\n');
    target.write_all(&bytes)?;
    target.flush()
}

struct Spaced;

impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}
