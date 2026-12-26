use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use puripuly_base::speech::{Piece, Position, Recognizer, SourceLanguage};
use puripuly_base::{Clock, Time};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::Service;
use puripuly_services::{Deepgram, GeminiTranscribe, Soniox};
use puripuly_settings::{DeepgramStt, GEMINI_TRANSCRIBE_MODEL, SonioxStt};
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::unbounded_channel;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{WebSocketStream, accept_async};

use crate::plan::{Reason, Said};
use crate::recognize::{ForCommand, recognize_with};

const PATIENCE: Duration = Duration::from_secs(10);

struct Line(WebSocketStream<TcpStream>);

impl Line {
    async fn read(&mut self) -> Value {
        loop {
            let message = timeout(PATIENCE, self.0.next()).await;
            let message = message.expect("the command is silent").unwrap().unwrap();
            if let Message::Text(text) = message {
                return serde_json::from_str(&text).unwrap();
            }
        }
    }

    async fn tell(&mut self, message: Value) {
        let message = Message::Text(message.to_string().into());
        self.0.send(message).await.unwrap();
    }
}

async fn command<Told>(
    service: impl FnOnce(String) -> Arc<dyn Service>,
    far_end: impl AsyncFnOnce(Line) -> Told,
) -> (JoinHandle<Result<Said, Reason>>, Told) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = service(format!("ws://127.0.0.1:{port}"));
    let recognizer = Arc::new(Recognizer {
        provider: service.provider().into(),
        revision: 0,
        source: SourceLanguage::Fixed("en".into()),
    });
    let (speaking, sound) = unbounded_channel();
    let spoken = Piece {
        at: Position(0),
        heard: Time::ZERO,
        samples: vec![0.25; 16_000],
    };
    speaking.send(spoken).unwrap();
    drop(speaking);
    let service = ForCommand {
        service,
        words: ["preset".to_owned()].into(),
    };
    let recognizing = recognize_with(service, recognizer, sound, Clock::default(), false);
    let recognizing = tokio::spawn(recognizing);
    let (stream, _) = timeout(PATIENCE, listener.accept()).await.unwrap().unwrap();
    let told = far_end(Line(accept_async(stream).await.unwrap())).await;
    (recognizing, told)
}

#[tokio::test]
async fn gemini_is_opened_for_a_command() {
    let service = |address: String| -> Arc<dyn Service> {
        let (http, key) = (HttpClients::new(), Secret::new("key"));
        let service = GeminiTranscribe::new(&http, key, GEMINI_TRANSCRIBE_MODEL, Vec::new());
        Arc::new(service.at(&address))
    };
    let far_end = async |mut line: Line| line.read().await;
    let (_, setup) = command(service, far_end).await;
    let input = &setup["setup"]["realtimeInputConfig"];
    assert_eq!(input["automatic_activity_detection"]["disabled"], true);
    let transcription = &setup["setup"]["inputAudioTranscription"];
    assert_eq!(transcription["custom_vocabulary"], json!(["preset"]));
}

#[tokio::test]
async fn soniox_is_opened_for_a_command() {
    let service = |endpoint| -> Arc<dyn Service> {
        let settings = SonioxStt {
            endpoint,
            ..SonioxStt::default()
        };
        let (http, key) = (HttpClients::new(), Secret::new("key"));
        Arc::new(Soniox::new(settings, Vec::new(), key, http))
    };
    let far_end = async |mut line: Line| line.read().await;
    let (_, greeting) = command(service, far_end).await;
    assert_eq!(greeting["enable_reconnect"], false);
    assert_eq!(greeting["context"], json!({"terms": ["preset"]}));
}

#[tokio::test]
async fn deepgram_is_opened_for_a_command() {
    for summed_up in [true, false] {
        let service = |address: String| -> Arc<dyn Service> {
            let (http, key) = (HttpClients::new(), Secret::new("key"));
            let service = Deepgram::new(DeepgramStt::default(), Vec::new(), key, http);
            Arc::new(service.at(address.parse().unwrap()))
        };
        let far_end = async |mut line: Line| {
            assert_eq!(line.read().await["type"], "Finalize");
            line.tell(json!({
                "type": "Results",
                "channel": { "alternatives": [{ "transcript": "Turn on talk" }] },
                "is_final": true,
                "from_finalize": false,
            }))
            .await;
            while line.read().await["type"] != "CloseStream" {}
            if summed_up {
                line.tell(json!({ "type": "Metadata", "duration": 1.0 }))
                    .await;
            }
            line.0.close(None).await.unwrap();
        };
        let (recognizing, ()) = command(service, far_end).await;
        let said = timeout(PATIENCE, recognizing).await.unwrap().unwrap();
        assert_eq!(said.is_ok(), summed_up, "{said:?}");
    }
}
