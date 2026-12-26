use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use http_body::{Body, Frame, SizeHint};
use puripuly_settings::python_float;
use reqwest::Response;
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use tokio::sync::mpsc::UnboundedSender;

use crate::problem::Problem;
use crate::service::News;

const MOST_READ: usize = 4 * 1024 * 1024;

type Bytes = <reqwest::Body as Body>::Data;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Written {
    Compact,
    Ascii,
    SpacedAscii,
}

impl Formatter for Written {
    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        writer.write_all(python_float(value).as_bytes())
    }

    fn write_string_fragment<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        if *self == Self::Compact {
            return writer.write_all(fragment.as_bytes());
        }
        let mut rest = fragment;
        while let Some(at) = rest.find(|next: char| !(' '..='~').contains(&next)) {
            writer.write_all(&rest.as_bytes()[..at])?;
            let mut following = rest[at..].chars();
            for unit in following
                .next()
                .unwrap_or_default()
                .encode_utf16(&mut [0; 2])
            {
                write!(writer, "\\u{unit:04x}")?;
            }
            rest = following.as_str();
        }
        writer.write_all(rest.as_bytes())
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        match self {
            _ if first => Ok(()),
            Self::SpacedAscii => writer.write_all(b", "),
            _ => writer.write_all(b","),
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        match self {
            Self::SpacedAscii => writer.write_all(b": "),
            _ => writer.write_all(b":"),
        }
    }
}

impl Written {
    pub(crate) fn write(self, value: &serde_json::Value) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(256 * 1024);
        value
            .serialize(&mut Serializer::with_formatter(&mut bytes, self))
            .expect("a JSON value written to memory");
        bytes
    }
}

pub(crate) struct Upload {
    body: Option<Bytes>,
    told: Option<UnboundedSender<News>>,
}

impl Upload {
    pub(crate) fn body(body: Vec<u8>, told: UnboundedSender<News>) -> reqwest::Body {
        reqwest::Body::wrap(Self {
            body: Some(body.into()),
            told: Some(told),
        })
    }
}

impl Body for Upload {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let upload = self.get_mut();
        if let Some(told) = upload.told.take() {
            let _ = told.send(News::Sent(None));
        }
        Poll::Ready(upload.body.take().map(|body| Ok(Frame::data(body))))
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.body.as_ref().map_or(0, |body| body.len() as u64))
    }
}

pub(crate) struct Lines {
    response: Response,
    pending: Vec<u8>,
    searched: usize,
}

impl Lines {
    pub(crate) fn of(response: Response) -> Self {
        Self {
            response,
            pending: Vec::new(),
            searched: 0,
        }
    }

    pub(crate) async fn next(&mut self) -> Result<Option<String>, reqwest::Error> {
        loop {
            let found = self.pending[self.searched..]
                .iter()
                .position(|byte| *byte == b'\n');
            if let Some(at) = found {
                let rest = self.pending.split_off(self.searched + at + 1);
                let line = std::mem::replace(&mut self.pending, rest);
                self.searched = 0;
                return Ok(Some(text(&line)));
            }
            self.searched = self.pending.len();
            match self.response.chunk().await? {
                Some(chunk) => self.pending.extend_from_slice(&chunk),
                None if self.pending.is_empty() => return Ok(None),
                None => {
                    self.searched = 0;
                    return Ok(Some(text(&std::mem::take(&mut self.pending))));
                }
            }
        }
    }

    pub(crate) async fn data(&mut self) -> Result<Option<String>, Broken> {
        let mut data: Option<String> = None;
        while let Some(line) = self.next().await.map_err(Broken::Off)? {
            if let Some(part) = line.strip_prefix("data:") {
                let part = part.strip_prefix(' ').unwrap_or(part);
                match &mut data {
                    Some(data) => {
                        data.push('\n');
                        data.push_str(part);
                    }
                    None => data = Some(part.to_owned()),
                }
            } else if line.is_empty() && data.is_some() {
                return Ok(data);
            }
        }
        match data {
            Some(_) => Err(Broken::Cut),
            None => Ok(None),
        }
    }
}

pub(crate) enum Broken {
    Off(reqwest::Error),
    Cut,
}

fn text(line: &[u8]) -> String {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    String::from_utf8_lossy(line).into_owned()
}

pub(crate) async fn whole(mut response: Response) -> Result<Vec<u8>, reqwest::Error> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        body.extend_from_slice(&chunk);
        if body.len() > MOST_READ {
            break;
        }
    }
    Ok(body)
}

pub(crate) fn lost(error: &reqwest::Error) -> Problem {
    puripuly_network::TransportError::of(error, false).into()
}
