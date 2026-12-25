use serde_json::Value;
use serde_json::ser::{Formatter, Serializer};

pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(|character: char| {
        character.is_whitespace() || ('\x1c'..='\x1f').contains(&character)
    })
}

pub(crate) fn json(value: &Value) -> Vec<u8> {
    let mut output = Vec::with_capacity(1024);
    let mut serializer = Serializer::with_formatter(&mut output, PythonNumbers);
    serde::Serialize::serialize(value, &mut serializer).expect("JSON values serialize into memory");
    output
}

struct PythonNumbers;

impl Formatter for PythonNumbers {
    fn write_f64<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        writer.write_all(float(value).as_bytes())
    }
}

fn float(value: f64) -> String {
    let scientific = format!("{value:e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent: i32 = exponent.parse().expect("Rust writes a decimal exponent");
    if (-4..16).contains(&exponent) {
        let fixed = value.to_string();
        return if fixed.contains('.') {
            fixed
        } else {
            fixed + ".0"
        };
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

pub(crate) fn form<'a>(fields: impl IntoIterator<Item = (&'a str, String)>) -> String {
    let mut output = String::new();
    for (name, value) in fields {
        if !output.is_empty() {
            output.push('&');
        }
        quote_plus(name, &mut output);
        output.push('=');
        quote_plus(&value, &mut output);
    }
    output
}

fn quote_plus(text: &str, output: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &byte in text.as_bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                output.push(byte as char)
            }
            b' ' => output.push('+'),
            _ => {
                output.push('%');
                output.push(HEX[usize::from(byte >> 4)] as char);
                output.push(HEX[usize::from(byte & 15)] as char);
            }
        }
    }
}

pub(crate) struct SplitUrl<'a> {
    pub(crate) scheme: String,
    pub(crate) authority: &'a str,
    pub(crate) path: &'a str,
    pub(crate) query: &'a str,
    pub(crate) fragment: &'a str,
}

impl<'a> SplitUrl<'a> {
    pub(crate) fn parse(value: &'a str) -> Option<Self> {
        let (scheme, rest) = value.split_once("://")?;
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, rest) = rest.split_at(end);
        let (rest, fragment) = rest.split_once('#').unwrap_or((rest, ""));
        let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
        let has_host = url::Url::parse(value)
            .ok()?
            .host_str()
            .is_some_and(|host| !host.is_empty());
        (has_host && !authority.is_empty()).then(|| Self {
            scheme: scheme.to_ascii_lowercase(),
            authority,
            path,
            query,
            fragment,
        })
    }

    pub(crate) fn is_http(&self) -> bool {
        matches!(self.scheme.as_str(), "http" | "https")
    }

    pub(crate) fn has_credentials(&self) -> bool {
        self.authority.contains('@')
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn floats_are_written_as_python_writes_them() {
        for (value, text) in [
            (0.6, "0.6"),
            (0.0, "0.0"),
            (1.0, "1.0"),
            (-2.5, "-2.5"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.25e100, "1.25e+100"),
            (123456789.125, "123456789.125"),
        ] {
            assert_eq!(super::float(value), text);
        }
    }
}
