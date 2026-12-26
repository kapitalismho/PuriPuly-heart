use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::{Channel, Origin, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_vrchat::machine::parameter_packet;
use puripuly_vrchat::{
    Availability, AvatarState, ChatboxSettings, ConnectionMode, ConnectionSettings, Control,
    LanguageId, OwnTurn, Parameter, PresetSlot, RecognizerId, RediscoveryReason, TranslatorId,
    TypingReason, Value as Published, VrchatEvent, VrchatHandle, Wish,
};
use rosc::{OscMessage, OscPacket, OscType, decoder, encoder};
use serde_json::{Value, json};
use tokio::net::UdpSocket;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

const PATIENCE: Duration = Duration::from_secs(5);

struct Vrchat {
    socket: UdpSocket,
}

impl Vrchat {
    async fn start() -> io::Result<Self> {
        Ok(Self {
            socket: UdpSocket::bind("127.0.0.1:0").await?,
        })
    }

    fn port(&self) -> u16 {
        self.socket.local_addr().unwrap().port()
    }

    async fn next(&self) -> (String, Value) {
        let mut buffer = [0; 4_096];
        let length = timeout(PATIENCE, self.socket.recv(&mut buffer))
            .await
            .unwrap()
            .unwrap();
        let (_, packet) = decoder::decode_udp(&buffer[..length]).unwrap();
        let OscPacket::Message(message) = packet else {
            panic!("a bundle")
        };
        let values: Vec<Value> = message
            .args
            .iter()
            .map(|argument| match argument {
                OscType::String(text) => json!(text),
                OscType::Int(number) => json!(number),
                OscType::Bool(on) => json!(on),
                other => panic!("{other:?}"),
            })
            .collect();
        match values.as_slice() {
            [value] => (message.addr, value.clone()),
            _ => (message.addr, json!(values)),
        }
    }

    async fn collect(&self, count: usize, heard: &mut BTreeMap<String, Vec<Value>>) {
        for _ in 0..count {
            let (address, value) = self.next().await;
            heard.entry(address).or_default().push(value);
        }
    }
}

fn first_state() -> AvatarState {
    AvatarState {
        talk: false,
        listen: false,
        translation: false,
        captions: false,
        peer_source_auto: false,
        mute_sync: false,
        chatbox_source: false,
        own_source: LanguageId::from_code("ko").unwrap(),
        own_second_source: None,
        own_target: LanguageId::from_code("en").unwrap(),
        own_second_target: None,
        peer_source: LanguageId::from_code("en").unwrap(),
        peer_target: LanguageId::from_code("ko").unwrap(),
        own_recognizer: RecognizerId::from_name("local_cpu_auto").unwrap(),
        peer_recognizer: RecognizerId::from_name("local_cpu_auto").unwrap(),
        translator: TranslatorId::from_selection("gemma4_26b_31b", "managed").unwrap(),
        preset: None,
    }
}

fn connection(vrchat: &Vrchat) -> ConnectionSettings {
    ConnectionSettings {
        mode: ConnectionMode::Manual,
        host: "127.0.0.1".to_owned(),
        send_port: vrchat.port(),
        receive_port: 0,
        mute_sync: false,
    }
}

async fn manual(vrchat: &Vrchat) -> (VrchatHandle, UnboundedReceiver<VrchatEvent>) {
    let (handle, events) = VrchatHandle::start(connection(vrchat), ChatboxSettings::default());
    handle.publish(first_state());
    (handle, events)
}

fn typed(state: TargetState, phase: TurnPhase) -> OwnTurn {
    let turn = Turn {
        id: TurnId(1),
        place: TurnId(1),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Arc::default(),
        source: Text {
            text: "안녕".into(),
            language: "ko".into(),
        },
        targets: vec![Target {
            language: "en".into(),
            state,
        }],
        phase,
        started: Time::ZERO,
    };
    OwnTurn::new(Arc::new(turn)).unwrap()
}

async fn until<T>(
    events: &mut UnboundedReceiver<VrchatEvent>,
    mut wanted: impl FnMut(VrchatEvent) -> Option<T>,
) -> T {
    timeout(PATIENCE, async {
        loop {
            if let Some(found) = wanted(events.recv().await.unwrap()) {
                return found;
            }
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn typed_line_reaches_vrchat_as_recorded() {
    let vrchat = Vrchat::start().await.unwrap();
    let (handle, mut events) = manual(&vrchat).await;
    let mut heard = BTreeMap::new();
    vrchat.collect(17, &mut heard).await;

    let first = AvatarState {
        preset: PresetSlot::from_number(1),
        ..first_state()
    };
    handle.publish(first);
    let edited = AvatarState {
        translation: true,
        captions: true,
        own_recognizer: RecognizerId::from_name("custom_offline").unwrap(),
        peer_recognizer: RecognizerId::from_name("custom_offline").unwrap(),
        translator: TranslatorId::from_selection("local_llm", "local").unwrap(),
        preset: None,
        ..first
    };
    handle.publish(edited);
    vrchat.collect(7, &mut heard).await;

    handle.turn(typed(TargetState::Pending, TurnPhase::Closed));
    handle.typing(TypingReason::Submitted(TurnId(1)), true);
    let answer = TargetState::Ready("Hi, what are you up to today?".into());
    handle.turn(typed(answer, TurnPhase::Complete));
    handle.typing(TypingReason::Submitted(TurnId(1)), false);
    vrchat.collect(3, &mut heard).await;

    let recording = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/recordings/typed-line.json");
    let recording: Value = serde_json::from_slice(&std::fs::read(recording).unwrap()).unwrap();
    assert_eq!(json!(heard), recording["expected"]["osc"]);
    let sent = until(&mut events, |event| match event {
        VrchatEvent::Sent(turn) => Some(turn),
        _ => None,
    });
    assert_eq!(sent.await, TurnId(1));
    handle.close().await;
    assert_eq!(handle.status().availability, Availability::Closed);
}

#[tokio::test]
async fn refused_control_is_corrected_and_mute_is_reported() {
    let vrchat = Vrchat::start().await.unwrap();
    let (handle, mut events) = manual(&vrchat).await;
    vrchat.collect(17, &mut BTreeMap::new()).await;
    let port = until(&mut events, |event| match event {
        VrchatEvent::Status(status) => status.receive_port,
        _ => None,
    })
    .await;
    let send = async |packet: Vec<u8>| {
        vrchat
            .socket
            .send_to(&packet, ("127.0.0.1", port))
            .await
            .unwrap();
    };

    send(parameter_packet(Parameter::Talk, Published::Bool(false)).unwrap()).await;
    send(vec![0xff; 4_096]).await;
    send(parameter_packet(Parameter::Talk, Published::Bool(true)).unwrap()).await;
    let (ticket, wish) = until(&mut events, |event| match event {
        VrchatEvent::Wish { ticket, wish } => Some((ticket, wish)),
        _ => None,
    })
    .await;
    assert_eq!(wish, Wish::Talk(true));
    handle.decided(ticket, false);
    assert_eq!(
        vrchat.next().await,
        ("/avatar/parameters/PuriPuly_Talk".to_owned(), json!(false))
    );

    let muted = OscMessage {
        addr: "/avatar/parameters/MuteSelf".to_owned(),
        args: vec![OscType::Bool(true)],
    };
    send(encoder::encode(&OscPacket::Message(muted)).unwrap()).await;
    let muted = until(&mut events, |event| match event {
        VrchatEvent::Muted(muted) => Some(muted),
        _ => None,
    });
    assert_eq!(muted.await, Some(true));

    let free = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let another = free.local_addr().unwrap().port();
    drop(free);
    handle.connect(ConnectionSettings {
        receive_port: another,
        ..connection(&vrchat)
    });
    let unknown = until(&mut events, |event| match event {
        VrchatEvent::Muted(muted) => Some(muted),
        _ => None,
    });
    assert_eq!(unknown.await, None);

    let refused = handle.rediscover().await;
    assert_eq!(
        refused.reason,
        Some(RediscoveryReason::AutomaticModeRequired)
    );
    handle.close().await;
}

#[tokio::test]
async fn a_new_avatar_takes_the_values_of_the_app() {
    let vrchat = Vrchat::start().await.unwrap();
    let (handle, mut events) = manual(&vrchat).await;
    handle.publish(AvatarState {
        talk: true,
        ..first_state()
    });
    vrchat.collect(18, &mut BTreeMap::new()).await;
    let port = until(&mut events, |event| match event {
        VrchatEvent::Status(status) => status.receive_port,
        _ => None,
    })
    .await;
    let send = async |address: &str, value: OscType| {
        let message = OscMessage {
            addr: address.to_owned(),
            args: vec![value],
        };
        let packet = encoder::encode(&OscPacket::Message(message)).unwrap();
        let to = ("127.0.0.1", port);
        vrchat.socket.send_to(&packet, to).await.unwrap();
    };
    let talk = "/avatar/parameters/PuriPuly_Talk";
    let language = "/avatar/parameters/PuriPuly_SelfSrcLang";

    send(talk, OscType::Bool(true)).await;
    send("/avatar/change", OscType::String("avtr_other".to_owned())).await;
    send(talk, OscType::Bool(false)).await;
    send(language, OscType::Int(0)).await;
    let mut heard = BTreeMap::new();
    vrchat.collect(17, &mut heard).await;
    assert_eq!(heard[talk], [json!(true)]);
    for (address, values) in heard {
        let value = match values[0] {
            Value::Bool(on) => OscType::Bool(on),
            ref number => OscType::Int(number.as_i64().unwrap() as i32),
        };
        send(&address, value).await;
    }
    send(language, OscType::Int(1)).await;
    send(language, OscType::Int(2)).await;
    send(language, OscType::Int(3)).await;
    send(talk, OscType::Bool(false)).await;

    let mut wishes = Vec::new();
    for _ in 0..2 {
        let wish = until(&mut events, |event| match event {
            VrchatEvent::Wish { ticket, wish } => Some((ticket, wish)),
            _ => None,
        });
        wishes.push(wish.await);
    }
    let code = |id| Control::new(Parameter::OwnSource, Published::Int(id)).unwrap();
    assert_eq!(Some(wishes[0].1), code(1).wish());
    assert_eq!(wishes[1].1, Wish::Talk(false));
    handle.decided(wishes[0].0, true);
    let last = until(&mut events, |event| match event {
        VrchatEvent::Wish { wish, .. } => Some(wish),
        _ => None,
    });
    assert_eq!(Some(last.await), code(3).wish());
    handle.close().await;
}
