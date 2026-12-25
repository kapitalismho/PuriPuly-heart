use std::io::{BufRead, BufReader, Read, Write};
use std::thread;

use puripuly_messages::photo::{FromPhoto, PhotoStart, ToPhoto};
use puripuly_messages::to_line;
use tokio::sync::mpsc;

use super::setup::PhotoError;

pub struct PhotoPipe {
    messages: mpsc::Receiver<Result<ToPhoto, PhotoError>>,
    output: Box<dyn Write + Send>,
}

impl PhotoPipe {
    pub(crate) fn new(
        input: impl Read + Send + 'static,
        output: impl Write + Send + 'static,
    ) -> Self {
        let (sender, messages) = mpsc::channel(8);
        thread::spawn(move || {
            for line in BufReader::new(input).lines() {
                let message = line
                    .map_err(|_| PhotoError::Pipe)
                    .and_then(|line| serde_json::from_str(&line).map_err(|_| PhotoError::Protocol));
                let broken = message.is_err();
                if sender.blocking_send(message).is_err() || broken {
                    return;
                }
            }
        });
        Self::over(messages, output)
    }

    pub(crate) fn over(
        messages: mpsc::Receiver<Result<ToPhoto, PhotoError>>,
        output: impl Write + Send + 'static,
    ) -> Self {
        Self {
            messages,
            output: Box::new(output),
        }
    }

    pub(crate) async fn start(&mut self) -> Result<Option<PhotoStart>, PhotoError> {
        match self.next().await? {
            None => Ok(None),
            Some(ToPhoto::Start(start)) => Ok(Some(start)),
            Some(_) => Err(PhotoError::Protocol),
        }
    }

    pub(crate) async fn first(&mut self) -> Result<ToPhoto, PhotoError> {
        match self.next().await? {
            Some(first @ ToPhoto::Snapshot { .. }) => Ok(first),
            _ => Err(PhotoError::Protocol),
        }
    }

    pub fn send(&mut self, message: &FromPhoto) -> Result<(), PhotoError> {
        let mut line = to_line(message);
        line.push('\n');
        self.output
            .write_all(line.as_bytes())
            .and_then(|()| self.output.flush())
            .map_err(|_| PhotoError::Pipe)
    }

    pub fn send_timing(
        &mut self,
        photo_id: &str,
        attempt_id: u64,
        block_id: u64,
        stage: &str,
        duration_ms: f64,
    ) -> Result<(), PhotoError> {
        self.send(&FromPhoto::ImageTiming {
            photo_id: photo_id.to_owned(),
            attempt_id,
            block_id,
            stage: stage.to_owned(),
            duration_ms,
        })
    }

    pub async fn next(&mut self) -> Result<Option<ToPhoto>, PhotoError> {
        self.messages.recv().await.transpose()
    }
}
