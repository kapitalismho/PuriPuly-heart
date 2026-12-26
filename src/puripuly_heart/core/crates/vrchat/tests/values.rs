use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::{Channel, Origin, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_vrchat::machine::{
    Chatbox, ControlEvent, Controls, Effect, Event, Incoming, chatbox_packet, compose, incoming,
    pages, parameter_packet, respond, retention, slices, stack, typing_packet,
};
use puripuly_vrchat::{
    AvatarState, ChatboxSettings, Control, LanguageId, OwnTurn, Parameter, PresetSlot,
    RecognizerId, TranslatorId, TypingReason, Value as Published, Wish, valid_source_format,
};
use serde_json::{Value, json};

fn exported(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn rows(name: &str) -> Vec<Value> {
    let Value::Array(rows) = exported(name) else {
        panic!("{name} is not a list")
    };
    assert!(!rows.is_empty());
    rows
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn number(value: &Value) -> u64 {
    value.as_u64().unwrap()
}

fn hex(bytes: Vec<u8>) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn cuts_pages_like_python() {
    for row in rows("chatbox/pages.json") {
        let width = number(&row["width"]) as usize;
        assert_eq!(
            json!(pages(text(&row["text"]), width)),
            row["pages"],
            "{row}"
        );
        assert_eq!(
            json!(slices(text(&row["text"]), width)),
            row["sliced"],
            "{row}"
        );
    }
}

#[test]
fn fills_formats_like_python() {
    for row in rows("chatbox/formats.json") {
        let format = text(&row["format"]);
        let original: Arc<str> = text(&row["original"]).into();
        let translation: Arc<str> = text(&row["translation"]).into();
        assert_eq!(json!(valid_source_format(format)), row["valid"], "{row}");
        assert_eq!(
            json!(compose(format, &original, &translation)),
            row["composed"],
            "{row}"
        );
        let kept = retention(format, &original, Some(&translation), true);
        assert_eq!(
            json!(kept.map(|kept| kept.seconds)),
            row["seconds"],
            "{row}"
        );
        for case in row["stacked"].as_array().unwrap() {
            let templated = case["templated"].as_bool().unwrap();
            let before: Arc<str> = text(&case["previous"][0]).into();
            let earlier = case["previous"][1].as_str().map(Arc::<str>::from);
            let current = retention(format, &original, Some(&translation), templated).unwrap();
            let previous = retention(format, &before, earlier.as_ref(), false).unwrap();
            assert_eq!(
                json!(stack(&current, "body text", &previous)),
                case["text"],
                "{row}"
            );
        }
    }
}

fn turn(action: &Value) -> OwnTurn {
    let targets = action["targets"]
        .as_array()
        .unwrap()
        .iter()
        .zip(["en", "ja"]);
    let turn = Turn {
        id: TurnId(number(&action["turn"])),
        place: TurnId(number(&action["turn"])),
        after: None,
        channel: Channel::Own,
        origin: if action["spoken"].as_bool().unwrap() {
            Origin::Spoken
        } else {
            Origin::Typed
        },
        heard: Arc::default(),
        source: Text {
            text: text(&action["source"]).into(),
            language: "ko".into(),
        },
        targets: targets
            .map(|(target, language)| Target {
                language: language.into(),
                state: match text(&target["state"]) {
                    "ready" => TargetState::Ready(text(&target["text"]).into()),
                    "failed" => TargetState::Failed,
                    "source_only" => TargetState::SourceOnly,
                    _ => TargetState::Pending,
                },
            })
            .collect(),
        phase: match text(&action["phase"]) {
            "complete" => TurnPhase::Complete,
            "failed" => TurnPhase::Failed,
            "open" => TurnPhase::Open,
            _ => TurnPhase::Closed,
        },
        started: Time::ZERO,
    };
    OwnTurn::new(Arc::new(turn)).unwrap()
}

fn event(action: &Value, width: NonZeroUsize) -> Event {
    match text(&action["do"]) {
        "submitted" | "turn" => Event::Turn(turn(action)),
        "withdrawn" => Event::Withdrawn(TurnId(number(&action["turn"]))),
        "settings" => Event::Settings(Arc::new(ChatboxSettings {
            max_chars: width,
            include_source: action["include_source"].as_bool().unwrap(),
            source_format: text(&action["source_format"]).to_owned(),
            notices: action["notices"].as_bool().unwrap(),
            ..ChatboxSettings::default()
        })),
        "disclosed" => Event::Disclosed(text(&action["text"]).into()),
        "announced" => Event::Announced(text(&action["text"]).into()),
        "typing" => {
            let reason = match text(&action["reason"]) {
                "input" => TypingReason::Input,
                _ => TypingReason::Submitted(TurnId(0)),
            };
            Event::Typing(reason, action["on"].as_bool().unwrap())
        }
        "stop_typing" => Event::TypingCleared,
        "closed" => Event::Closed,
        other => panic!("unknown action {other}"),
    }
}

struct Screen {
    failing: Vec<u64>,
    failing_typing: Vec<u64>,
    sends: u64,
    typings: u64,
    log: Vec<Value>,
}

impl Screen {
    fn play(&mut self, chatbox: &mut Chatbox, now: Time, event: Event) {
        for effect in chatbox.on_event(now, event) {
            let outcome = match effect {
                Effect::Send(text) => {
                    self.sends += 1;
                    let delivered = !self.failing.contains(&self.sends);
                    self.log
                        .push(json!({"at": now.0, "send": text, "delivered": delivered}));
                    Event::Sent(delivered)
                }
                Effect::Typing(on) => {
                    self.typings += 1;
                    let delivered = !self.failing_typing.contains(&self.typings);
                    self.log
                        .push(json!({"at": now.0, "typing": on, "delivered": delivered}));
                    Event::TypingSent(delivered)
                }
                Effect::Shown(_) => continue,
            };
            self.play(chatbox, now, outcome);
        }
    }
}

#[test]
fn sends_the_same_pages_at_the_same_times_as_python() {
    for (seed, row) in rows("chatbox/timelines.json").into_iter().enumerate() {
        let width = NonZeroUsize::new(number(&row["width"]) as usize).unwrap();
        let ordinals = |name: &str| row[name].as_array().unwrap().iter().map(number).collect();
        let mut screen = Screen {
            failing: ordinals("failing"),
            failing_typing: ordinals("failing_typing"),
            sends: 0,
            typings: 0,
            log: Vec::new(),
        };
        let settings = ChatboxSettings {
            max_chars: width,
            ..ChatboxSettings::default()
        };
        let mut chatbox = Chatbox::new(Arc::new(settings));
        for action in row["actions"].as_array().unwrap() {
            let at = Time(number(&action["at"]));
            while let Some(wake) = chatbox.next_wake().filter(|wake| *wake <= at) {
                screen.play(&mut chatbox, wake, Event::Tick);
            }
            screen.play(&mut chatbox, at, event(action, width));
        }
        assert_eq!(
            json!(screen.log).to_string(),
            row["sent"].to_string(),
            "timeline {seed}: {row}"
        );
    }
}

#[test]
fn encodes_packets_like_python() {
    let values = exported("osc/packets.json");
    for row in values["chatbox"].as_array().unwrap() {
        let packet = chatbox_packet(&ChatboxSettings::default(), text(&row["text"])).unwrap();
        assert_eq!(json!(hex(packet)), row["packet"], "{row}");
    }
    assert_eq!(
        json!(hex(typing_packet(true).unwrap())),
        values["typing"]["true"]
    );
    assert_eq!(
        json!(hex(typing_packet(false).unwrap())),
        values["typing"]["false"]
    );
    for row in values["parameters"].as_array().unwrap() {
        let parameter = parameter(text(&row["name"]));
        let packet = parameter_packet(parameter, published(&row["value"])).unwrap();
        let read = incoming(&packet);
        assert_eq!(json!(hex(packet)), row["packet"], "{row}");
        let expected = Control::new(parameter, published(&row["value"]))
            .map_or(Incoming::Unreadable(parameter), Incoming::Control);
        assert_eq!(read, [expected], "{row}");
    }
}

fn parameter(name: &str) -> Parameter {
    Parameter::ALL
        .into_iter()
        .find(|parameter| parameter.name() == name)
        .unwrap()
}

fn published(value: &Value) -> Published {
    value.as_bool().map_or_else(
        || Published::Int(value.as_i64().unwrap() as i32),
        Published::Bool,
    )
}

fn fresh() -> AvatarState {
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

fn values_of(state: AvatarState) -> Value {
    let mut controls = Controls::default();
    controls.on_event(Time::ZERO, ControlEvent::State(state));
    controls.on_event(Time::ZERO, ControlEvent::Announced);
    controls
        .unpublished()
        .into_iter()
        .map(|(parameter, value)| {
            let value = match value {
                Published::Bool(on) => json!(on),
                Published::Int(id) => json!(id),
            };
            (parameter.name().to_owned(), value)
        })
        .collect()
}

#[test]
fn numbers_avatar_parameters_like_python() {
    let values = exported("osc/parameters.json");
    let changed = AvatarState {
        talk: true,
        captions: true,
        chatbox_source: true,
        own_source: LanguageId::from_code("ja").unwrap(),
        own_second_source: LanguageId::from_code("zh-TW"),
        own_target: LanguageId::from_code("zh-CN").unwrap(),
        own_second_target: LanguageId::from_code("fr"),
        peer_source: LanguageId::from_code("de").unwrap(),
        peer_target: LanguageId::from_code("ru").unwrap(),
        own_recognizer: RecognizerId::from_name("soniox").unwrap(),
        peer_recognizer: RecognizerId::from_name("custom_realtime").unwrap(),
        translator: TranslatorId::from_selection("managed_gemma", "gpu").unwrap(),
        preset: PresetSlot::from_number(2),
        ..fresh()
    };
    assert_eq!(values_of(fresh()), values["fresh"]);
    assert_eq!(values_of(changed), values["changed"]);

    for (code, id) in values["languages"].as_object().unwrap() {
        let state = AvatarState {
            own_source: LanguageId::from_code(code).unwrap(),
            ..fresh()
        };
        assert_eq!(values_of(state)["PuriPuly_SelfSrcLang"], *id, "{code}");
    }
    for (name, id) in values["recognizers"].as_object().unwrap() {
        let state = AvatarState {
            own_recognizer: RecognizerId::from_name(name).unwrap(),
            ..fresh()
        };
        assert_eq!(values_of(state)["PuriPuly_SelfASR"], *id, "{name}");
    }
    for row in values["translators"].as_array().unwrap() {
        let id = TranslatorId::from_selection(text(&row["model"]), text(&row["connection"])).map(
            |translator| {
                values_of(AvatarState {
                    translator,
                    ..fresh()
                })["PuriPuly_Translator"]
                    .clone()
            },
        );
        assert_eq!(json!(id), row["id"], "{row}");
    }
    for (name, accepted) in values["accepted"].as_object().unwrap() {
        let ours: Vec<Value> = [json!(false), json!(true)]
            .into_iter()
            .chain((-1..300).map(|id| json!(id)))
            .filter(|value| Control::new(parameter(name), published(value)).is_some())
            .collect();
        assert_eq!(json!(ours), *accepted, "{name}");
    }
}

#[test]
fn answers_oscquery_like_python() {
    for row in rows("osc/oscquery.json") {
        let (status, body) = respond(text(&row["target"]), 49_152);
        assert_eq!(json!(status), row["status"], "{row}");
        assert_eq!(body.to_string(), text(&row["body"]), "{row}");
    }
}

fn wished(wish: Wish) -> Value {
    let code = |language: Option<&str>| language.unwrap_or_default().to_owned();
    match wish {
        Wish::Talk(on) => json!(["set_self_capture", on]),
        Wish::Listen(on) => json!(["set_peer_capture", on]),
        Wish::Translation(on) => json!(["set_translation", on]),
        Wish::Captions(on) => json!(["set_captions", on]),
        Wish::PeerSourceAuto(on) => json!(["set_peer_auto_detect", on]),
        Wish::MuteSync(on) => json!(["set_mute_sync", on]),
        Wish::ChatboxSource(on) => json!(["set_chatbox_source", on]),
        Wish::OwnSource(language) => json!(["self_source", language]),
        Wish::OwnTarget(language) => json!(["self_target", language]),
        Wish::PeerSource(language) => json!(["peer_source", language]),
        Wish::PeerTarget(language) => json!(["peer_target", language]),
        Wish::OwnSecondSource(language) => {
            json!(["set_secondary_source_language", code(language)])
        }
        Wish::OwnSecondTarget(language) => {
            json!(["set_secondary_target_language", code(language)])
        }
        Wish::OwnRecognizer(name) => json!(["set_self_asr", name]),
        Wish::PeerRecognizer(name) => json!(["set_peer_asr", name]),
        Wish::Translator { model, connection } => {
            json!(["set_translation_model", model, connection])
        }
        Wish::Preset(slot) => json!(["apply_preset", slot.number()]),
    }
}

#[test]
fn a_number_from_vrchat_means_what_it_means_in_python() {
    let exported = exported("controls/wishes.json");
    let parameters = exported.as_object().unwrap();
    assert_eq!(parameters.len(), Parameter::ALL.len());
    for (name, rows) in parameters {
        for row in rows.as_array().unwrap() {
            let control = Control::new(parameter(name), published(&row[0])).unwrap();
            assert_eq!(json!(control.wish().map(wished)), row[1], "{name} {row}");
        }
    }
}
