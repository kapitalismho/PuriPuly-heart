use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::io::ErrorKind;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::net::TcpStream;
use tokio::time::Instant;
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{protocol::WebSocketConfig, Message},
    MaybeTlsStream, WebSocketStream,
};

use crate::logging::OverlayLogger;
use crate::manifest::{OverlayManifest, EXPECTED_CONTRACT_VERSION};
use crate::openvr::RuntimeStopReason;
use crate::pipe::Pipe;
use crate::runtime::RuntimeFailure;
use crate::state::{OverlayPresentationSnapshot, OverlayPrivateNotice};

#[derive(Debug, Clone, PartialEq)]
pub enum OverlayBridgeEvent {
    Shutdown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HealthChallenge {
    pub challenge_id: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BridgeIncoming {
    Snapshot(OverlayPresentationSnapshot),
    PrivateNotice(OverlayPrivateNotice),
    Heartbeat,
    Event(OverlayBridgeEvent),
    HealthChallenge(HealthChallenge),
}

#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("bridge connect failed: {0}")]
    Connect(String),
    #[error("bridge auth failed: {0}")]
    Auth(String),
    #[error("bridge protocol error: {0}")]
    Protocol(String),
    #[error("bridge disconnected")]
    Disconnected,
}

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

enum Transport {
    Socket(Box<Socket>),
    Pipe(Pipe),
}

pub struct BridgeClient {
    transport: Transport,
    overlay_instance_id: String,
    runtime_generation: u64,
}

impl BridgeClient {
    pub async fn connect(
        manifest: &OverlayManifest,
    ) -> Result<(Self, OverlayPresentationSnapshot), BridgeError> {
        let mut config = WebSocketConfig::default();
        config.max_message_size = Some(1024 * 1024);
        config.max_frame_size = Some(1024 * 1024);
        config.write_buffer_size = 64 * 1024;
        config.max_write_buffer_size = 1024 * 1024 + 64 * 1024;
        let (mut stream, _response) =
            connect_async_with_config(&manifest.bridge_url, Some(config), false)
                .await
                .map_err(|error| BridgeError::Connect(error.to_string()))?;

        let auth_payload = json!({
            "type": "auth",
            "session_token": manifest.session_token,
            "contract_version": EXPECTED_CONTRACT_VERSION,
            "overlay_instance_id": manifest.overlay_instance_id,
            "runtime_generation": 1,
            "capabilities": {
                "execution_contract": {"version": 1, "revision": "r2"},
                "native_presentation_retry": {"version": 2, "ownership": "exclusive"},
                "speaker_identity_presentation": {"version": 2, "policy": "immutable_first_readable_style"}
            }
        });
        stream
            .send(Message::Text(auth_payload.to_string().into()))
            .await
            .map_err(|error| BridgeError::Connect(error.to_string()))?;

        let snapshot = match Self::read_json_message(&mut stream).await? {
            Value::Object(payload) => match payload.get("type").and_then(Value::as_str) {
                Some("auth_error") => {
                    return Err(BridgeError::Auth("bridge rejected session token".into()))
                }
                Some("snapshot") => Self::decode_snapshot(payload)?,
                other => {
                    return Err(BridgeError::Protocol(format!(
                        "expected snapshot after auth, received {other:?}"
                    )))
                }
            },
            _ => {
                return Err(BridgeError::Protocol(
                    "bridge payload must decode to an object".into(),
                ))
            }
        };

        Ok((
            Self {
                transport: Transport::Socket(Box::new(stream)),
                overlay_instance_id: manifest.overlay_instance_id.clone(),
                runtime_generation: 1,
            },
            snapshot,
        ))
    }

    pub(crate) fn over_pipe(pipe: Pipe, overlay_instance_id: String) -> Self {
        Self {
            transport: Transport::Pipe(pipe),
            overlay_instance_id,
            runtime_generation: 1,
        }
    }

    pub fn overlay_instance_id(&self) -> &str {
        &self.overlay_instance_id
    }

    pub fn runtime_generation(&self) -> u64 {
        self.runtime_generation
    }

    pub(crate) async fn ready(&mut self, event: &Value) -> Result<(), BridgeError> {
        match &mut self.transport {
            Transport::Socket(stream) => Self::send_json(stream, event).await,
            Transport::Pipe(pipe) => pipe.ready(),
        }
    }

    pub(crate) async fn status(&mut self, payload: &Value) -> Result<(), BridgeError> {
        match &mut self.transport {
            Transport::Socket(stream) => Self::send_json(stream, payload).await,
            Transport::Pipe(pipe) => {
                pipe.log_status(payload);
                Ok(())
            }
        }
    }

    pub(crate) fn applied(&mut self, revision: u64) -> Result<(), BridgeError> {
        match &mut self.transport {
            Transport::Socket(_) => Ok(()),
            Transport::Pipe(pipe) => pipe.applied(revision),
        }
    }

    pub(crate) fn stopping(&mut self, reason: RuntimeStopReason) -> Result<(), BridgeError> {
        match &mut self.transport {
            Transport::Socket(_) => Ok(()),
            Transport::Pipe(pipe) => pipe.stopping(reason),
        }
    }

    pub(crate) fn failed(
        &mut self,
        primary: &RuntimeFailure,
        cleanup: Option<&RuntimeFailure>,
    ) -> Result<(), BridgeError> {
        match &mut self.transport {
            Transport::Socket(_) => Ok(()),
            Transport::Pipe(pipe) => pipe.failed(primary, cleanup),
        }
    }

    pub(crate) async fn announce(
        &self,
        logger: &OverlayLogger,
        event: &Value,
    ) -> Result<(), BridgeError> {
        match self.transport {
            Transport::Socket(_) => logger
                .emit_stdout_event(event)
                .await
                .map_err(|error| BridgeError::Connect(error.to_string())),
            Transport::Pipe(_) => Ok(()),
        }
    }

    async fn send_json(stream: &mut Socket, payload: &Value) -> Result<(), BridgeError> {
        stream
            .send(Message::Text(payload.to_string().into()))
            .await
            .map_err(|error| BridgeError::Connect(error.to_string()))
    }

    pub async fn close(&mut self) -> Result<(), BridgeError> {
        let Transport::Socket(stream) = &mut self.transport else {
            return Ok(());
        };
        match stream.close(None).await {
            Ok(()) => Ok(()),
            Err(tokio_tungstenite::tungstenite::Error::ConnectionClosed)
            | Err(tokio_tungstenite::tungstenite::Error::AlreadyClosed) => Ok(()),
            Err(error) => Err(BridgeError::Connect(error.to_string())),
        }
    }

    fn decode_snapshot(
        mut map: serde_json::Map<String, Value>,
    ) -> Result<OverlayPresentationSnapshot, BridgeError> {
        let payload = map.remove("payload")
            .ok_or_else(|| BridgeError::Protocol("snapshot payload missing".into()))?;
        let mut snapshot: OverlayPresentationSnapshot = serde_json::from_value(payload)
            .map_err(|error| BridgeError::Protocol(error.to_string()))?;
        if let Some(times) = map
            .get("caption_expires_at_ms")
            .and_then(Value::as_array)
            .filter(|times| times.len() == snapshot.blocks.len())
        {
            for (block, expiry) in snapshot.blocks.iter_mut().zip(times) {
                block.fade_deadline = expiry.as_u64().and_then(fade_deadline);
            }
        }
        Ok(snapshot)
    }

    pub async fn next_message(&mut self) -> Result<BridgeIncoming, BridgeError> {
        let stream = match &mut self.transport {
            Transport::Socket(stream) => stream,
            Transport::Pipe(pipe) => return pipe.next().await,
        };
        let payload = Self::read_json_message(stream).await?;
        let Value::Object(map) = payload else {
            return Err(BridgeError::Protocol(
                "bridge payload must decode to an object".into(),
            ));
        };

        let event_type = map
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| BridgeError::Protocol("bridge payload is missing type".into()))?;
        if event_type == "health_challenge"
            && (map.get("overlay_instance_id").and_then(Value::as_str)
                != Some(self.overlay_instance_id.as_str())
                || map.get("runtime_generation").and_then(Value::as_u64)
                    != Some(self.runtime_generation))
        {
            return Err(BridgeError::Protocol(
                "reverse control identity mismatch".into(),
            ));
        }

        match event_type {
            "snapshot" => Ok(BridgeIncoming::Snapshot(Self::decode_snapshot(map)?)),
            "health_challenge" => {
                let challenge_id = map
                    .get("challenge_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| BridgeError::Protocol("health challenge id missing".into()))?;
                Ok(BridgeIncoming::HealthChallenge(HealthChallenge {
                    challenge_id,
                }))
            }

            "private_notice" => {
                let notice = serde_json::from_value(Value::Object(map))
                    .map_err(|error| BridgeError::Protocol(error.to_string()))?;
                Ok(BridgeIncoming::PrivateNotice(notice))
            }
            "heartbeat" => Ok(BridgeIncoming::Heartbeat),
            "auth_error" => Err(BridgeError::Auth("bridge rejected session token".into())),
            "shutdown" => Ok(BridgeIncoming::Event(OverlayBridgeEvent::Shutdown)),
            _ => Err(BridgeError::Protocol(format!(
                "unsupported bridge payload type: {event_type}"
            ))),
        }
    }

    async fn read_json_message(
        stream: &mut WebSocketStream<MaybeTlsStream<TcpStream>>,
    ) -> Result<Value, BridgeError> {
        loop {
            let next_item = stream.next().await.ok_or(BridgeError::Disconnected)?;
            let message = next_item.map_err(bridge_error_from_read_error)?;
            match message {
                Message::Text(text) => {
                    let payload = serde_json::from_str::<Value>(&text)
                        .map_err(|error| BridgeError::Protocol(error.to_string()))?;
                    return Ok(payload);
                }
                Message::Binary(_) => {
                    return Err(BridgeError::Protocol(
                        "bridge payload must be text JSON".into(),
                    ))
                }
                Message::Close(_) => return Err(BridgeError::Disconnected),
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
            }
        }
    }
}

pub(crate) fn fade_deadline(expires_at_ms: u64) -> Option<Instant> {
    let epoch = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    let remaining = Duration::from_millis(expires_at_ms).saturating_sub(epoch);
    (remaining <= Duration::from_millis(i32::MAX as u64))
        .then(|| Instant::now().checked_add(remaining))
        .flatten()
}

fn bridge_error_from_read_error(error: tokio_tungstenite::tungstenite::Error) -> BridgeError {
    match error {
        tokio_tungstenite::tungstenite::Error::ConnectionClosed
        | tokio_tungstenite::tungstenite::Error::AlreadyClosed => BridgeError::Disconnected,
        tokio_tungstenite::tungstenite::Error::Io(io_error)
            if matches!(
                io_error.kind(),
                ErrorKind::BrokenPipe
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::ConnectionReset
                    | ErrorKind::NotConnected
                    | ErrorKind::UnexpectedEof
            ) =>
        {
            BridgeError::Disconnected
        }
        other => BridgeError::Protocol(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, connect_async};

    #[tokio::test(start_paused = true)]
    async fn delayed_snapshot_does_not_revive_expired_captions() {
        let block = crate::state::OverlayPresentationBlock::default();
        let message = json!({
            "payload": {"blocks": [block, block]},
            "caption_expires_at_ms": [1, u64::MAX]
        });
        let snapshot =
            BridgeClient::decode_snapshot(serde_json::from_value(message).unwrap()).unwrap();
        assert_eq!(
            snapshot.blocks[0].fade_deadline,
            Some(tokio::time::Instant::now())
        );
        assert_eq!(snapshot.blocks[1].fade_deadline, None);
    }

    #[tokio::test]
    async fn private_notice_message_decodes_with_revision_text_and_lifetime() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            ws.send(Message::Text(
                json!({
                    "type": "private_notice",
                    "revision": 3,
                    "text": "Captions on",
                    "ttl_ms": 1200
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        });
        let (stream, _) = connect_async(format!("ws://{address}")).await.unwrap();
        let mut client = BridgeClient {
            transport: Transport::Socket(Box::new(stream)),
            overlay_instance_id: "test-overlay".into(),
            runtime_generation: 1,
        };
        assert_eq!(
            client.next_message().await.unwrap(),
            BridgeIncoming::PrivateNotice(OverlayPrivateNotice {
                revision: 3,
                text: Some("Captions on".into()),
                ttl_ms: 1200,
            })
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn read_side_errors_map_to_disconnected_or_protocol() {
        fn io(kind: ErrorKind) -> tokio_tungstenite::tungstenite::Error {
            tokio_tungstenite::tungstenite::Error::Io(std::io::Error::new(kind, "probe"))
        }
        for error in [
            tokio_tungstenite::tungstenite::Error::ConnectionClosed,
            tokio_tungstenite::tungstenite::Error::AlreadyClosed,
            io(ErrorKind::BrokenPipe),
            io(ErrorKind::ConnectionAborted),
            io(ErrorKind::ConnectionReset),
            io(ErrorKind::NotConnected),
            io(ErrorKind::UnexpectedEof),
        ] {
            assert!(matches!(
                bridge_error_from_read_error(error),
                BridgeError::Disconnected
            ));
        }
        for error in [
            tokio_tungstenite::tungstenite::Error::Protocol(
                tokio_tungstenite::tungstenite::error::ProtocolError::ResetWithoutClosingHandshake,
            ),
            io(ErrorKind::PermissionDenied),
            io(ErrorKind::TimedOut),
            io(ErrorKind::InvalidData),
        ] {
            assert!(matches!(
                bridge_error_from_read_error(error),
                BridgeError::Protocol(_)
            ));
        }

        for payload in [
            Message::Text("{\"revision\":1}".into()),
            Message::Text("{\"type\":\"snapshot\"}".into()),
            Message::Text("{\"type\":\"unsupported_probe\"}".into()),
            Message::Text("{\"type\":\"validity_challenge\"}".into()),
            Message::Text("{\"type\":\"validity_response\"}".into()),
            Message::Text("{\"type\":\"private_notice\",\"revision\":\"bad\",\"ttl_ms\":5}".into()),
            Message::Binary(vec![1, 2, 3].into()),
            Message::Text("not json".into()),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let mut ws = accept_async(stream).await.unwrap();
                ws.send(payload).await.unwrap();
            });
            let (stream, _) = connect_async(format!("ws://{address}")).await.unwrap();
            let mut client = BridgeClient {
                transport: Transport::Socket(Box::new(stream)),
                overlay_instance_id: "test-overlay".into(),
                runtime_generation: 1,
            };
            assert!(matches!(
                client.next_message().await,
                Err(BridgeError::Protocol(_))
            ));
            server.await.unwrap();
        }
    }
}
