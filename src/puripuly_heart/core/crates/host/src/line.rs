use std::io;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const CHUNK: usize = 16 * 1024;

pub(crate) enum Line {
    Text(Vec<u8>),
    TooLong,
    End,
}

pub(crate) struct Lines<R> {
    reader: R,
    buffer: Vec<u8>,
    searched: usize,
}

impl<R: AsyncRead + Unpin> Lines<R> {
    pub(crate) fn new(reader: R) -> Self {
        Self {
            reader,
            buffer: Vec::new(),
            searched: 0,
        }
    }

    pub(crate) async fn next(&mut self, limit: usize) -> Line {
        loop {
            if let Some(found) = self.buffer[self.searched..]
                .iter()
                .position(|byte| *byte == b'\n')
            {
                let end = self.searched + found;
                if end >= limit {
                    return Line::TooLong;
                }
                let rest = self.buffer.split_off(end + 1);
                let mut line = std::mem::replace(&mut self.buffer, rest);
                line.pop();
                self.searched = 0;
                return Line::Text(line);
            }
            self.searched = self.buffer.len();
            if self.searched >= limit {
                return Line::TooLong;
            }
            self.buffer.reserve(CHUNK);
            match self.reader.read_buf(&mut self.buffer).await {
                Ok(0) | Err(_) => return Line::End,
                Ok(_) => {}
            }
        }
    }

    pub(crate) async fn finish_line(&mut self) {
        while !self.buffer[self.searched..].contains(&b'\n') {
            self.buffer.clear();
            self.searched = 0;
            self.buffer.reserve(CHUNK);
            if matches!(self.reader.read_buf(&mut self.buffer).await, Ok(0) | Err(_)) {
                return;
            }
        }
    }

    pub(crate) async fn ended(&mut self) {
        loop {
            self.buffer.clear();
            self.searched = 0;
            self.buffer.reserve(CHUNK);
            if matches!(self.reader.read_buf(&mut self.buffer).await, Ok(0) | Err(_)) {
                return;
            }
        }
    }
}

pub(crate) struct Wire<W> {
    writer: W,
    patience: Option<Duration>,
}

impl<W: AsyncWrite + Unpin> Wire<W> {
    pub(crate) fn new(writer: W, patience: Option<Duration>) -> Self {
        Self { writer, patience }
    }

    pub(crate) async fn send(&mut self, mut line: String) -> io::Result<()> {
        line.push('\n');
        let write = async {
            self.writer.write_all(line.as_bytes()).await?;
            self.writer.flush().await
        };
        match self.patience {
            Some(patience) => tokio::time::timeout(patience, write).await?,
            None => write.await,
        }
    }
}
