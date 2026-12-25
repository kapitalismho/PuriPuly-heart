use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use puripuly_base::speech::{Block, Heard, Interruption, Position};
use puripuly_base::voice::{VoiceEnd, Voiced};
use puripuly_base::{Channel, Clock, FailureCategory};
use puripuly_direct::{Direct, Languages, Setup, Trouble, translate};
use puripuly_network::{HttpClients, Secret};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::time::{sleep, timeout};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::{WebSocketStream, accept_async};

const PATIENCE: Duration = Duration::from_secs(12);
const REFUSED: &str = r#"{"error":{"code":403,"message":"no","status":"PERMISSION_DENIED"}}"#;

struct Caller {
    socket: WebSocketStream<TcpStream>,
    target: String,
}

struct Talk {
    server: TcpListener,
    heard: UnboundedSender<Heard>,
    voiced: UnboundedReceiver<Voiced>,
    direct: Direct,
    at: u64,
}

impl Talk {
    async fn new(targets: &[&str]) -> Self {
        Self::on(Channel::Own, targets).await
    }

    async fn on(channel: Channel, targets: &[&str]) -> Self {
        let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("ws://{}", server.local_addr().unwrap());
        let (heard, ear) = unbounded_channel();
        let setup = Setup {
            channel,
            languages: Languages {
                source: "en".into(),
                targets: targets.iter().map(|target| (*target).into()).collect(),
            },
            http: HttpClients::new(),
            key: Secret::new("stand-in-key"),
            clock: Clock::default(),
            address: Some(address),
        };
        let (direct, voiced) = translate(setup, ear);
        Self {
            server,
            heard,
            voiced,
            direct,
            at: 0,
        }
    }

    async fn sound(&mut self, voiced: bool, blocks: usize) {
        self.blocks([0.25; 512].into(), voiced, blocks).await;
    }

    async fn blocks(&mut self, samples: Arc<[f32]>, voiced: bool, blocks: usize) {
        for _ in 0..blocks {
            let block = Block {
                at: Position(self.at),
                heard: Clock::default().now(),
                samples: Arc::clone(&samples),
                likeness: 0.0,
                voiced,
            };
            self.at += 512;
            let segment = None;
            self.heard.send(Heard::Sound { segment, block }).unwrap();
            sleep(Duration::from_millis(10)).await;
        }
    }

    async fn call(&self) -> Caller {
        let (stream, _) = timeout(PATIENCE, self.server.accept())
            .await
            .unwrap()
            .unwrap();
        let mut caller = Caller {
            socket: accept_async(stream).await.unwrap(),
            target: String::new(),
        };
        let setup = caller.read().await;
        let translation = &setup["setup"]["generationConfig"]["translationConfig"];
        caller.target = translation["targetLanguageCode"]
            .as_str()
            .unwrap()
            .to_owned();
        caller.tell(json!({ "setupComplete": {} })).await;
        caller
    }

    async fn call_of_both(&self) -> (Caller, Caller) {
        let (one, other) = (self.call().await, self.call().await);
        if one.target == "ko" {
            (one, other)
        } else {
            (other, one)
        }
    }

    async fn ends(&mut self) -> (VoiceEnd, Vec<Arc<str>>) {
        let mut lines = Vec::new();
        loop {
            match timeout(PATIENCE, self.voiced.recv())
                .await
                .unwrap()
                .unwrap()
            {
                Voiced::Began { .. } => {}
                Voiced::Text { translations, .. } => lines = translations.to_vec(),
                Voiced::Ended { end, .. } => return (end, lines),
            }
        }
    }

    async fn troubles(&self, count: usize) -> Vec<Trouble> {
        let mut troubles = self.direct.troubles();
        let settled = troubles.wait_for(|troubles| troubles.len() == count);
        timeout(PATIENCE, settled).await.unwrap().unwrap().clone()
    }
}

impl Caller {
    async fn read(&mut self) -> Value {
        match timeout(PATIENCE, self.socket.next()).await.unwrap() {
            Some(Ok(Message::Text(text))) => serde_json::from_str(&text).unwrap(),
            Some(Ok(Message::Close(Some(frame)))) => json!({ "left": u16::from(frame.code) }),
            other => panic!("{other:?}"),
        }
    }

    async fn hears_speech(&mut self) {
        assert!(self.read().await["realtime_input"]["audio"].is_object());
    }

    async fn hears_silence(&mut self, times: usize) {
        let mut heard = 0;
        while heard < times {
            let message = self.read().await;
            let data = message["realtime_input"]["audio"]["data"].as_str().unwrap();
            let tail = data.len() > 4_000;
            heard += usize::from(tail && data.trim_matches(['A', '=']).is_empty());
        }
    }

    async fn hangs_up(mut self, reason: &str) {
        let frame = CloseFrame {
            code: 1008.into(),
            reason: reason.into(),
        };
        self.socket.close(Some(frame)).await.unwrap();
    }

    async fn tell(&mut self, message: Value) {
        let message = Message::Binary(message.to_string().into_bytes().into());
        self.socket.send(message).await.unwrap();
    }

    async fn translates(&mut self, text: &str) {
        self.tell(json!({ "serverContent": { "outputTranscription": { "text": text } } }))
            .await;
    }
}

#[tokio::test]
async fn one_language_fails_alone_and_works_again_with_the_next_speech() {
    let mut talk = Talk::new(&["ko", "ja"]).await;
    talk.sound(true, 4).await;
    let (mut korean, mut japanese) = talk.call_of_both().await;
    korean.hears_speech().await;
    korean.socket.get_ref().set_zero_linger().unwrap();
    drop(korean);
    japanese.hears_speech().await;
    japanese.translates("はい。").await;
    let troubles = talk.troubles(1).await;
    assert_eq!(&*troubles[0].target, "ko");
    assert_eq!(
        troubles[0].failure.code,
        "gemini_live_translate.transport_failed"
    );
    assert_eq!(
        troubles[0].action,
        "check_gemini_connection_and_speak_again"
    );
    talk.sound(false, 60).await;
    assert_eq!(
        talk.ends().await,
        (VoiceEnd::Complete, vec!["".into(), "はい。".into()])
    );

    talk.sound(true, 4).await;
    let mut korean = talk.call().await;
    assert_eq!(korean.target, "ko");
    korean.hears_speech().await;
    korean.translates("네.").await;
    talk.troubles(0).await;
    talk.direct.stop().await;
    let mut last = japanese.read().await;
    while last["left"].is_null() {
        last = japanese.read().await;
    }
    assert_eq!(last["left"], 1000);
}

#[tokio::test]
async fn a_language_without_an_answer_does_not_hold_the_other_up() {
    let mut talk = Talk::new(&["ko", "ja"]).await;
    talk.sound(true, 4).await;
    let (mut korean, _japanese) = talk.call_of_both().await;
    korean.hears_speech().await;
    korean.translates("네.").await;
    assert_eq!(
        talk.ends().await,
        (VoiceEnd::Complete, vec!["네.".into(), "".into()])
    );
    let troubles = talk.troubles(1).await;
    assert_eq!(&*troubles[0].target, "ja");
    assert_eq!(
        troubles[0].failure.code,
        "gemini_live_translate.translation_stalled"
    );
    talk.direct.stop().await;
}

#[tokio::test]
async fn a_session_that_must_go_is_replaced_with_the_next_speech() {
    let mut talk = Talk::new(&["ko"]).await;
    talk.sound(true, 4).await;
    let mut korean = talk.call().await;
    korean.hears_speech().await;
    korean
        .tell(json!({ "goAway": { "timeLeft": "50s" } }))
        .await;
    korean.translates("네.").await;
    let leaves = async { while korean.read().await["left"].is_null() {} };
    tokio::select! {
        biased;
        () = leaves => {}
        () = talk.sound(false, 1_000) => panic!("the session stayed until its time was up"),
    }
    assert_eq!(talk.ends().await, (VoiceEnd::Complete, vec!["네.".into()]));
    drop(korean);
    talk.sound(true, 4).await;
    let mut korean = talk.call().await;
    korean.hears_speech().await;
    korean.translates("네.").await;
    assert!(talk.direct.troubles().borrow().is_empty());
    talk.direct.stop().await;
}

#[tokio::test]
async fn a_session_whose_time_runs_out_in_a_sentence_is_a_failure() {
    let mut talk = Talk::new(&["ko"]).await;
    talk.sound(true, 4).await;
    let mut korean = talk.call().await;
    korean.hears_speech().await;
    korean
        .tell(json!({ "goAway": { "timeLeft": "0.2s" } }))
        .await;
    let troubles = talk.troubles(1).await;
    assert_eq!(
        troubles[0].failure.code,
        "gemini_live_translate.transport_failed"
    );
    talk.sound(false, 4).await;
    talk.sound(true, 4).await;
    talk.call().await.hears_speech().await;
    talk.direct.stop().await;
}

#[tokio::test]
async fn a_refused_key_ends_the_attempts() {
    let mut talk = Talk::new(&["ko"]).await;
    talk.sound(true, 1).await;
    let (mut stream, _) = talk.server.accept().await.unwrap();
    let mut asked = Vec::new();
    while !asked.ends_with(b"\r\n\r\n") {
        asked.push(stream.read_u8().await.unwrap());
    }
    let length = REFUSED.len();
    let reply = format!(
        "HTTP/1.1 403 Forbidden\r\nconnection: close\r\ncontent-length: {length}\r\n\r\n{REFUSED}"
    );
    stream.write_all(reply.as_bytes()).await.unwrap();
    drop(stream);
    let troubles = talk.troubles(1).await;
    assert_eq!(
        troubles[0].failure.code,
        "gemini_live_translate.startup_failed"
    );
    let cause = troubles[0].failure.causes.first().unwrap();
    assert_eq!(cause.category, FailureCategory::Authorization);
    assert_eq!(troubles[0].action, "set_gemini_api_key");
    talk.sound(false, 4).await;
    talk.sound(true, 4).await;
    let again = timeout(Duration::from_millis(300), talk.server.accept()).await;
    assert!(again.is_err(), "a refused key was tried again");
    talk.direct.stop().await;
}

#[tokio::test]
async fn a_leaked_key_replaces_an_outage_and_ends_the_attempts() {
    let mut talk = Talk::new(&["ko"]).await;
    talk.sound(true, 1).await;
    talk.call().await.hangs_up("").await;
    let outage = talk.troubles(1).await;
    assert_eq!(outage[0].action, "check_gemini_connection_and_speak_again");
    talk.sound(false, 4).await;
    talk.sound(true, 1).await;
    let leaked = "Your API key was reported as leaked. Please use another API key.";
    talk.call().await.hangs_up(leaked).await;
    let mut troubles = talk.direct.troubles();
    let changed = troubles.wait_for(|troubles| troubles[0].action == "set_gemini_api_key");
    let trouble = timeout(PATIENCE, changed).await.unwrap().unwrap()[0].clone();
    assert_eq!(trouble.failure.category, FailureCategory::Authentication);
    assert!(!format!("{trouble:?}").contains("leaked"));
    talk.sound(false, 4).await;
    talk.sound(true, 4).await;
    let again = timeout(Duration::from_millis(300), talk.server.accept()).await;
    assert!(again.is_err(), "a leaked key was tried again");
}

#[tokio::test]
async fn a_muted_microphone_lets_the_server_finish_and_leave() {
    let mut talk = Talk::new(&["ko"]).await;
    talk.sound(true, 4).await;
    let mut korean = talk.call().await;
    korean.hears_speech().await;
    let muted = Heard::Interrupted(Interruption::Muted);
    talk.heard.send(muted).unwrap();
    tokio::select! {
        biased;
        () = korean.hears_silence(4) => {}
        () = talk.blocks([0.0; 512].into(), false, 100) => {
            panic!("the muted microphone held the silence back");
        }
    }
    korean.translates("네.").await;
    assert_eq!(talk.ends().await.0, VoiceEnd::Complete);
    sleep(Duration::from_millis(300)).await;
    korean
        .hangs_up("Session closed due to client inactivity.")
        .await;
    sleep(Duration::from_millis(200)).await;
    assert!(talk.direct.troubles().borrow().is_empty());
    talk.sound(true, 4).await;
    talk.call().await.hears_speech().await;
}

#[tokio::test]
async fn listen_opens_its_session_before_the_first_sound() {
    let talk = Talk::on(Channel::Peer, &["ko"]).await;
    talk.direct.prepare();
    assert_eq!(talk.call().await.target, "ko");
}
