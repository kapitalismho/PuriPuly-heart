use std::io::{self, BufRead, BufReader, Read, Write};
use std::thread;

use futures_util::{SinkExt, StreamExt};
use puripuly_messages::photo::{FromPhoto, PhotoStart};
use puripuly_messages::to_line;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{
        client::IntoClientRequest, http::HeaderValue, protocol::WebSocketConfig, Message,
    },
    MaybeTlsStream, WebSocketStream,
};

use super::manifest::{PhotoError, PhotoManifest, PHOTO_PROTOCOL_VERSION};

pub use puripuly_messages::photo::ToPhoto as PhotoIncoming;

pub struct PhotoBridge(Transport);

enum Transport {
    Socket(WebSocketStream<MaybeTlsStream<TcpStream>>),
    Pipe {
        messages: mpsc::Receiver<Result<PhotoIncoming, PhotoError>>,
        output: Box<dyn Write + Send>,
    },
}

impl PhotoBridge {
    pub async fn connect(manifest: &PhotoManifest) -> Result<(Self, PhotoIncoming), PhotoError> {
        let mut config = WebSocketConfig::default();
        config.max_message_size = Some(4 * 1024 * 1024);
        config.max_frame_size = Some(4 * 1024 * 1024);
        let mut request = manifest
            .bridge_url
            .as_str()
            .into_client_request()
            .map_err(|_| PhotoError::Bridge)?;
        request
            .headers_mut()
            .insert("x-puripuly-photo-layout", HeaderValue::from_static("1"));
        request
            .headers_mut()
            .insert("x-puripuly-photo-font", HeaderValue::from_static("1"));
        let (mut stream, _) = connect_async_with_config(request, Some(config), false)
            .await
            .map_err(|_| PhotoError::Bridge)?;
        let auth = json!({
            "type": "photo_auth",
            "protocol_version": PHOTO_PROTOCOL_VERSION,
            "role": "photo",
            "session_token": manifest.session_token,
            "instance_id": manifest.instance_id,
            "generation": manifest.generation,
        });
        stream
            .send(Message::Text(auth.to_string().into()))
            .await
            .map_err(|_| PhotoError::Bridge)?;
        let mut bridge = Self(Transport::Socket(stream));
        let first = bridge.first().await?;
        Ok((bridge, first))
    }

    pub(crate) fn over_pipe(
        input: impl Read + Send + 'static,
        output: impl Write + Send + 'static,
    ) -> Self {
        let (sender, messages) = mpsc::channel(8);
        thread::spawn(move || {
            for line in BufReader::new(input).lines() {
                let message = line
                    .map_err(|_| PhotoError::Bridge)
                    .and_then(|line| serde_json::from_str(&line).map_err(|_| PhotoError::Protocol));
                let broken = message.is_err();
                if sender.blocking_send(message).is_err() || broken {
                    return;
                }
            }
        });
        Self(Transport::Pipe {
            messages,
            output: Box::new(output),
        })
    }

    pub(crate) async fn start(&mut self) -> Result<Option<PhotoStart>, PhotoError> {
        match self.next().await? {
            PhotoIncoming::Start(start) => Ok(Some(start)),
            PhotoIncoming::Shutdown => Ok(None),
            _ => Err(PhotoError::Protocol),
        }
    }

    pub(crate) async fn first(&mut self) -> Result<PhotoIncoming, PhotoError> {
        match self.next().await? {
            first @ PhotoIncoming::Snapshot { .. } => Ok(first),
            _ => Err(PhotoError::Protocol),
        }
    }

    pub async fn send(&mut self, message: &FromPhoto) -> Result<(), PhotoError> {
        let mut line = to_line(message);
        match &mut self.0 {
            Transport::Socket(stream) => stream
                .send(Message::Text(line.into()))
                .await
                .map_err(|_| PhotoError::Bridge),
            Transport::Pipe { output, .. } => {
                line.push('\n');
                output
                    .write_all(line.as_bytes())
                    .and_then(|()| output.flush())
                    .map_err(|_: io::Error| PhotoError::Bridge)
            }
        }
    }

    pub async fn send_timing(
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
        .await
    }

    pub async fn next(&mut self) -> Result<PhotoIncoming, PhotoError> {
        let stream = match &mut self.0 {
            Transport::Pipe { messages, .. } => {
                return messages.recv().await.unwrap_or(Ok(PhotoIncoming::Shutdown));
            }
            Transport::Socket(stream) => stream,
        };
        loop {
            let message = stream
                .next()
                .await
                .ok_or(PhotoError::Bridge)?
                .map_err(|_| PhotoError::Bridge)?;
            match message {
                Message::Text(text) => {
                    let value: Value =
                        serde_json::from_str(&text).map_err(|_| PhotoError::Protocol)?;
                    if matches!(
                        value.get("type").and_then(Value::as_str),
                        Some("auth_error" | "photo_auth_error")
                    ) {
                        return Err(PhotoError::Authentication);
                    }
                    return serde_json::from_value(value).map_err(|_| PhotoError::Protocol);
                }
                Message::Close(_) => return Err(PhotoError::Bridge),
                Message::Binary(_) => return Err(PhotoError::Protocol),
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
            }
        }
    }

    pub async fn close(&mut self) -> Result<(), PhotoError> {
        match &mut self.0 {
            Transport::Socket(stream) => stream.close(None).await.map_err(|_| PhotoError::Bridge),
            Transport::Pipe { .. } => Ok(()),
        }
    }
}
