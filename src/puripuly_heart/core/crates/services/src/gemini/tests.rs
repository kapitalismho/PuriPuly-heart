use puripuly_base::speech::{
    Block, Boundary, Interruption, Outcome, Position, SegmentId, SourceLanguage,
};
use puripuly_base::{Channel, FailureCategory, Time};
use puripuly_network::{Closed, Frame, HttpClients, Secret, SocketError};
use puripuly_recognition::{News, Order, Speech};
use serde_json::{Value, json};

use super::command::{self, Command};
use super::live::{self, GoAway, Trouble};
use super::transcribe::{self, GeminiTranscribe, Stream};
use super::translate;
use crate::failure::category_text;
use crate::language;
use crate::samples::{begin, end, heard, sound, told, values};
use crate::session::{Effect, Event, Machine};
use crate::stand_in::{Caller, StandIn, notices_silence};
use crate::wire::WireEvent;

fn strings(value: &Value) -> Vec<String> {
    serde_json::from_value(value.clone()).unwrap()
}

fn read(frame: &Frame) -> Value {
    let Frame::Text(text) = frame else {
        panic!("{frame:?}");
    };
    serde_json::from_str(text).unwrap()
}

#[test]
fn both_services_open_as_python_opens_them() {
    for row in values("gemini/transcribe.json") {
        assert_eq!(row["address"], live::ADDRESS);
        let languages = strings(&row["languages"]);
        let source = SourceLanguage::Detected {
            expected: languages.iter().map(|code| (**code).into()).collect(),
        };
        let hints = language::hints(&source, 32, language::gemini);
        let setup = transcribe::setup(
            puripuly_settings::GEMINI_TRANSCRIBE_MODEL,
            &hints,
            &strings(&row["vocabulary"]),
        );
        assert_eq!(setup, row["setup"], "{languages:?}");
    }
    for row in values("gemini/translate.json") {
        assert_eq!(row["address"], live::ADDRESS);
        let text = |name: &str| row[name].as_str().unwrap();
        let echo = row["echo"].as_bool().unwrap();
        let setup = translate::setup(text("source"), text("target"), echo);
        assert_eq!(setup, row["setup"]);
    }
}

#[test]
fn sound_and_its_end_look_as_in_python() {
    let row = &values("gemini/sounds.json")[0];
    let samples: Vec<f32> = row["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sample| sample.as_i64().unwrap() as f32 / 32_767.0)
        .collect();
    assert_eq!(
        read(&live::sound([&samples[..1], &samples[1..]])),
        row["sound"]
    );
    assert_eq!(read(&live::end_of_stream()), row["end"]);
}

#[test]
fn a_voice_command_is_heard_as_in_python() {
    for row in values("gemini/command.json") {
        let model = puripuly_settings::GEMINI_TRANSCRIBE_MODEL;
        let setup = transcribe::setup(model, &["en".to_owned()], &["VRChat".to_owned()]);
        let mut machine = Command::new(Time::ZERO, command::by_hand(setup));
        let opened = machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        let [Effect::Say(setup)] = &opened[..] else {
            panic!("{opened:?}");
        };
        assert_eq!(read(setup), row["setup"]);
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Said));
        let ready = machine.on_event(Time::ZERO, heard(&json!({ "setupComplete": {} })));
        assert!(
            matches!(&ready[..], [Effect::News(News::Ready(manners))] if !manners.continuous),
            "{ready:?}"
        );
        let steps = row["steps"].as_array().unwrap();
        for (step, expected) in steps.iter().zip(row["told"].as_array().unwrap()) {
            let mut effects = machine.on_event(
                Time::ZERO,
                match step.as_str() {
                    Some("begin") => begin(1),
                    Some("sound") => sound(1, 0, &[1.0 / 32_767.0, 1.0]),
                    Some("end") => end(1, Boundary::SourceEnded, 1_000),
                    _ => heard(step),
                },
            );
            let mut sent = Vec::new();
            for effect in &effects {
                if let Effect::Say(frame) = effect {
                    sent.push(read(frame));
                }
            }
            for _ in 0..sent.len() {
                effects.extend(machine.on_event(Time::ZERO, Event::Wire(WireEvent::Said)));
            }
            assert_eq!(json!(sent), expected["sent"], "{row}");
            let told = told(effects);
            assert!(told.lost.is_none() && !told.leaving, "{row}");
            let ended = &expected["ended"];
            match told.closed {
                None => assert!(expected["closed"].is_null() && ended.is_null(), "{row}"),
                Some(Outcome::Final(said)) => {
                    let whole = json!(["final", &*said.text, "authoritative"]);
                    assert_eq!(whole, expected["closed"], "{row}");
                }
                Some(Outcome::Empty) => assert_eq!(expected["closed"][0], "empty", "{row}"),
                Some(Outcome::Failed(failure)) => {
                    assert_eq!(failure.code, format!("stt.{}", ended.as_str().unwrap()));
                }
                outcome => panic!("{outcome:?}"),
            }
        }
    }
}

#[test]
fn the_time_left_is_read_as_in_python() {
    for row in values("gemini/graces.json") {
        let go_away = GoAway {
            time_left: row["time_left"].as_str().map(str::to_owned),
        };
        assert_eq!(translate::farewell_ms(&go_away), row["ms"], "{row}");
    }
}

#[test]
fn failures_have_pythons_category_except_for_a_wrong_key_and_quota() {
    let trouble = Trouble {
        provider: "gemini_transcribe",
        operation: "readiness",
        cause: "provider_not_ready",
    };
    for row in values("gemini/failures.json") {
        let error = match row["status"].as_u64() {
            Some(status) => SocketError::Refused {
                status: status as u16,
                body: String::new(),
            },
            None => SocketError::Closed(Closed {
                code: Some(row["code"].as_u64().unwrap() as u16),
                reason: row["reason"].as_str().unwrap().to_owned(),
            }),
        };
        let failure = trouble.socket(&error);
        let reason = row["reason"].as_str().unwrap_or_default();
        let known = category_text(failure.category);
        let expected = match reason {
            _ if reason.starts_with("API key not valid") => "auth",
            _ if reason.starts_with("Method doesn't allow unregistered") => "auth",
            _ if reason.starts_with("You exceeded") => "rate_limit",
            _ => row["opening"][2].as_str().unwrap(),
        };
        assert_eq!(known, expected, "{row}");
        assert_eq!(failure.code, row["opening"][0], "{row}");
        assert_eq!(failure.operation, row["opening"][1], "{row}");
        assert_eq!(failure.status.map(u64::from), row["opening"][3].as_u64());
    }
    let quota = |id: &str| {
        let body = json!({ "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{ "quotaId": id }],
            }],
        }});
        let refused = SocketError::Refused {
            status: 429,
            body: body.to_string(),
        };
        trouble.socket(&refused).category
    };
    assert_eq!(quota("RequestsPerDayPerProject"), FailureCategory::Quota);
    assert_eq!(quota("RequestsPerMinute"), FailureCategory::RateLimit);
}

struct Talk {
    now: Time,
    stream: Stream,
    said: Vec<Value>,
    news: Vec<News>,
    hung_up: bool,
    at: u64,
}

impl Talk {
    fn new(channel: Channel) -> Self {
        let mut talk = Self {
            now: Time::ZERO,
            stream: Stream::new(Time::ZERO, channel, json!({ "setup": {} })),
            said: Vec::new(),
            news: Vec::new(),
            hung_up: false,
            at: 0,
        };
        talk.wire(WireEvent::Opened);
        assert_eq!(talk.said, [json!({ "setup": {} })]);
        talk.hear(json!({ "setupComplete": {} }));
        assert!(matches!(&talk.news[..], [News::Ready(manners)] if manners.continuous));
        talk.said.clear();
        talk.news.clear();
        talk
    }

    fn event(&mut self, event: Event) {
        let mut said = 0;
        for effect in self.stream.on_event(self.now, event) {
            match effect {
                Effect::Say(frame) => {
                    self.said.push(read(&frame));
                    said += 1;
                }
                Effect::News(news) => self.news.push(news),
                Effect::Hang(1000) => self.hung_up = true,
                Effect::Note(_) => {}
                other => panic!("{other:?}"),
            }
        }
        for _ in 0..said {
            self.event(Event::Wire(WireEvent::Said));
        }
    }

    fn wire(&mut self, event: WireEvent) {
        self.event(Event::Wire(event));
    }

    fn hear(&mut self, message: Value) {
        self.wire(WireEvent::Heard(Frame::Binary(
            message.to_string().into_bytes().into(),
        )));
    }

    fn guess(&mut self, text: &str) {
        self.hear(json!({ "serverContent": { "interimInputTranscription": { "text": text } } }));
    }

    fn last(&mut self, text: &str) {
        self.hear(json!({ "serverContent": { "inputTranscription": { "text": text } } }));
    }

    fn speak(&mut self, level: f32) {
        let block = Block {
            at: Position(self.at),
            heard: self.now,
            samples: vec![level; 512].into(),
            likeness: 0.0,
            voiced: level > 0.0,
        };
        self.at += 512;
        self.event(Event::Order(Order::Sound {
            segment: None,
            block,
        }));
    }

    fn pause(&mut self, boundary: Boundary, silence_ms: u64) {
        self.event(Event::Order(Order::End {
            segment: SegmentId {
                channel: Channel::Peer,
                number: 0,
            },
            boundary,
            silence_ms,
            length_ms: 1_000,
            expires: Time(u64::MAX),
        }));
    }

    fn wait(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.stream.wake().filter(|wake| *wake <= until) {
            self.now = wake;
            self.event(Event::Tick);
        }
        self.now = until;
    }

    fn ends(&self) -> usize {
        self.said
            .iter()
            .filter(|said| said["realtime_input"]["audioStreamEnd"] == true)
            .count()
    }

    fn sounds(&self) -> usize {
        self.said.len() - self.ends()
    }

    fn take_news(&mut self) -> Vec<News> {
        let mut news = std::mem::take(&mut self.news);
        news.retain(|news| !matches!(news, News::Sent { .. }));
        news
    }
}

#[test]
fn text_becomes_units_as_in_python() {
    for row in values("gemini/transcripts.json") {
        let mut talk = Talk::new(if row["channel"] == "peer" {
            Channel::Peer
        } else {
            Channel::Own
        });
        for message in row["messages"].as_array().unwrap() {
            talk.hear(message.clone());
        }
        let units: Vec<Value> = talk
            .take_news()
            .into_iter()
            .map(|news| {
                let (speech, transcript, last) = match news {
                    News::Guess {
                        speech, transcript, ..
                    } => (speech, transcript, false),
                    News::Closed {
                        speech,
                        outcome: Outcome::Final(transcript),
                        ..
                    } => (speech, transcript, true),
                    News::Closed {
                        speech,
                        outcome: Outcome::Empty,
                        ..
                    } => return json!([number(speech), "", true]),
                    other => panic!("{other:?}"),
                };
                json!([
                    number(speech),
                    &*transcript.text,
                    last,
                    transcript.detected.as_deref()
                ])
            })
            .collect();
        let expected: Vec<Value> = row["units"]
            .as_array()
            .unwrap()
            .iter()
            .map(|unit| {
                let blank = unit[1].as_str().unwrap().trim().is_empty();
                if blank && unit[2] == true {
                    json!([unit[0], "", true])
                } else {
                    unit.clone()
                }
            })
            .collect();
        assert_eq!(units, expected, "{row}");
    }
}

fn number(speech: Speech) -> u64 {
    match speech {
        Speech::Unit(number) => number,
        Speech::Segment(segment) => panic!("{segment:?}"),
    }
}

#[test]
fn a_preview_ends_after_a_clear_pause_and_its_final_still_comes() {
    let mut talk = Talk::new(Channel::Peer);
    talk.speak(0.5);
    talk.guess("one");
    talk.pause(Boundary::Deadline, 0);
    talk.speak(0.5);
    talk.pause(Boundary::Pause, 499);
    talk.wait(5_000);
    assert_eq!(talk.take_news().len(), 1);
    talk.speak(0.5);
    talk.pause(Boundary::Silence, 500);
    talk.wait(599);
    talk.guess("one two");
    assert_eq!(talk.take_news().len(), 1);
    talk.wait(1);
    assert_eq!(talk.take_news(), [News::Frozen { unit: 0 }]);
    talk.guess("one two three");
    assert!(talk.take_news().is_empty());
    talk.last("One, two, three.");
    assert!(matches!(
        &talk.take_news()[..],
        [News::Closed { speech: Speech::Unit(0), outcome: Outcome::Final(text), .. }]
            if &*text.text == "One, two, three."
    ));
    assert_eq!((talk.ends(), talk.hung_up), (3, false));
}

#[test]
fn a_preview_that_outlives_the_next_pause_ends_the_session() {
    let mut talk = Talk::new(Channel::Peer);
    talk.speak(0.5);
    talk.guess("one");
    talk.pause(Boundary::Silence, 500);
    talk.wait(700);
    talk.take_news();
    talk.pause(Boundary::Silence, 500);
    assert!(!talk.hung_up);
    talk.speak(0.5);
    talk.pause(Boundary::Silence, 500);
    assert!(matches!(
        &talk.take_news()[..],
        [News::Closed { speech: Speech::Unit(0), outcome: Outcome::Failed(failure), .. }]
            if failure.code == "stt.gemini_preview_stalled"
    ));
    assert!(talk.hung_up);
    talk.speak(0.5);
    talk.last("late");
    assert!(talk.news.is_empty());
}

#[test]
fn a_mute_is_a_break_and_never_silence() {
    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    talk.event(Event::Order(Order::Interrupted(Interruption::Muted)));
    talk.speak(0.0);
    talk.speak(0.0);
    assert_eq!((talk.sounds(), talk.ends()), (1, 1));
    assert_eq!(
        talk.news.last(),
        Some(&News::Sent {
            segment: None,
            up_to: Position(1_536),
        })
    );
    talk.speak(0.5);
    talk.speak(0.0);
    assert_eq!((talk.sounds(), talk.ends()), (3, 1));
}

#[test]
fn a_go_away_leaves_time_for_the_last_words() {
    let mut talk = Talk::new(Channel::Own);
    let go_away = |left: &str| json!({ "goAway": { "timeLeft": left } });
    talk.speak(0.5);
    talk.hear(go_away("10s"));
    assert_eq!(talk.take_news(), [News::Retiring]);
    talk.wait(5_000);
    talk.hear(go_away("50s"));
    talk.speak(0.5);
    talk.wait(2_999);
    assert_eq!(talk.ends(), 0);
    talk.wait(1);
    assert_eq!((talk.ends(), talk.hung_up), (1, false));
    talk.take_news();
    talk.speak(0.5);
    assert!(talk.news.is_empty());
    talk.last("the end");
    assert_eq!(talk.take_news().len(), 1);
    assert!(talk.hung_up && talk.sounds() == 2);
}

#[test]
fn a_connection_that_said_goodbye_is_not_lost() {
    let lost = || WireEvent::Lost {
        writing: false,
        error: SocketError::Closed(Closed {
            code: Some(1001),
            reason: String::new(),
        }),
    };
    let mut talk = Talk::new(Channel::Own);
    talk.hear(json!({ "goAway": { "timeLeft": "30s" } }));
    talk.take_news();
    talk.wire(lost());
    assert!(talk.take_news().is_empty());

    let mut talk = Talk::new(Channel::Own);
    talk.wire(lost());
    assert!(matches!(
        &talk.take_news()[..],
        [News::Lost(refusal)] if refusal.again && refusal.failure.code == "stt.gemini_receive_failed"
    ));
}

#[test]
fn a_session_stops_by_itself_after_nine_minutes() {
    let mut talk = Talk::new(Channel::Peer);
    talk.wait(9 * 60_000 - 1);
    talk.speak(0.5);
    assert_eq!((talk.sounds(), talk.ends()), (1, 0));
    talk.wait(1);
    assert_eq!((talk.sounds(), talk.ends()), (1, 1));
    talk.wait(2_000);
    assert!(talk.hung_up);
}

const KEY: &str = "stand-in-key";

fn service(server: &StandIn) -> GeminiTranscribe {
    GeminiTranscribe::new(
        &HttpClients::new(),
        Secret::new(KEY),
        "gemini-transcribe-live-1",
        vec!["PuriPuly".to_owned()],
    )
    .at(&format!("ws://127.0.0.1:{}", server.port))
}

async fn talking(server: &StandIn) -> (crate::stand_in::Talk, Caller) {
    let mut talk = crate::stand_in::Talk::open(&service(server), Channel::Own);
    let mut caller = server.answer().await;
    assert_eq!(caller.asked.headers()["x-goog-api-key"], KEY);
    let setup = caller.read().await;
    assert_eq!(setup["setup"]["model"], "models/gemini-transcribe-live-1");
    talk.is_quiet().await;
    caller.tell(json!({ "setupComplete": {} })).await;
    talk.is_ready().await;
    talk.sound(0);
    assert!(caller.read().await["realtime_input"]["audio"].is_object());
    assert!(matches!(
        talk.news().await,
        News::Sent { segment: None, .. }
    ));
    (talk, caller)
}

#[tokio::test]
async fn a_command_says_itself_where_it_begins_and_ends() {
    for parts in [
        &["Turn on talk and turn off captions"][..],
        &["Turn on talk", "and turn off captions"][..],
    ] {
        let server = StandIn::new().await;
        let mut talk = crate::stand_in::Talk::open_command(&service(&server));
        let mut caller = server.answer().await;
        let setup = caller.read().await;
        let input = &setup["setup"]["realtimeInputConfig"];
        assert_eq!(input["automatic_activity_detection"]["disabled"], true);
        caller.tell(json!({ "setupComplete": {} })).await;
        talk.is_ready().await;
        talk.begin(1);
        talk.sound(1);
        assert!(caller.read().await["realtime_input"]["activityStart"].is_object());
        assert!(caller.read().await["realtime_input"]["audio"].is_object());
        assert!(matches!(talk.news().await, News::Sent { .. }));
        let part =
            |text: &str| json!({ "serverContent": { "inputTranscription": { "text": text } } });
        let (last, earlier) = parts.split_last().unwrap();
        for text in earlier {
            caller.tell(part(text)).await;
            talk.is_quiet().await;
        }
        talk.end(1);
        assert!(caller.read().await["realtime_input"]["activityEnd"].is_object());
        caller.tell(part(last)).await;
        let News::Closed { outcome, .. } = talk.news().await else {
            panic!("the command did not end");
        };
        match outcome {
            Outcome::Final(text) => assert_eq!([&*text.text], parts),
            outcome => assert!(!earlier.is_empty(), "{outcome:?}"),
        }
    }
}

#[tokio::test]
async fn a_dead_line_is_noticed_as_in_python() {
    let trouble = Trouble {
        provider: "gemini_transcribe",
        operation: "readiness",
        cause: "provider_not_ready",
    };
    let line = live::line(&HttpClients::new(), &Secret::new(KEY), trouble).unwrap();
    let noticed = notices_silence(&line).await.unwrap();
    assert_eq!(noticed.as_secs(), 40);
}

#[tokio::test]
async fn a_session_that_must_go_still_brings_its_last_words() {
    let server = StandIn::new().await;
    let (mut talk, mut caller) = talking(&server).await;
    caller
        .tell(json!({ "goAway": { "timeLeft": "20s" } }))
        .await;
    assert_eq!(talk.news().await, News::Retiring);
    talk.order(Order::Finish);
    assert_eq!(
        caller.read().await["realtime_input"]["audioStreamEnd"],
        true
    );
    let last = json!({ "serverContent": { "inputTranscription": { "text": "late" } } });
    caller.tell(last).await;
    assert!(matches!(
        talk.news().await,
        News::Closed { outcome: Outcome::Final(text), .. } if &*text.text == "late"
    ));
    caller.is_left().await;
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_session_that_drops_in_a_sentence_is_lost_and_worth_another_try() {
    let server = StandIn::new().await;
    let (mut talk, caller) = talking(&server).await;
    caller.cut();
    let News::Lost(refusal) = talk.news().await else {
        panic!("the loss was not told");
    };
    assert!(refusal.again);
    assert_eq!(refusal.failure.category, FailureCategory::Connectivity);
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_refused_key_is_told_at_once_and_not_tried_again() {
    let server = StandIn::new().await;
    let mut talk = crate::stand_in::Talk::open(&service(&server), Channel::Own);
    let body = r#"{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}"#;
    server.reply("400 Bad Request", body).await;
    let News::Lost(refusal) = talk.news().await else {
        panic!("the refusal was not told");
    };
    assert!(!refusal.again);
    assert_eq!(refusal.failure.category, FailureCategory::Authentication);
    assert_eq!(refusal.failure.status, Some(400));
    assert!(!format!("{:?}", refusal.failure).contains("valid"));
    assert_eq!(talk.news().await, News::Released);
}

fn finish(talk: &mut Talk) {
    talk.event(Event::Order(Order::Finish));
}

#[test]
fn a_stop_without_open_words_is_immediate() {
    let mut talk = Talk::new(Channel::Own);
    for _ in 0..20 {
        talk.speak(0.0);
    }
    finish(&mut talk);
    assert!(talk.hung_up);

    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    talk.pause(Boundary::Silence, 500);
    talk.last("one");
    for _ in 0..20 {
        talk.speak(0.0);
    }
    finish(&mut talk);
    assert!(talk.hung_up);

    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    talk.wait(10_000);
    finish(&mut talk);
    assert!(
        talk.hung_up,
        "a noise without words delays the stop for ever"
    );
}

#[test]
fn a_stop_waits_for_every_sentence_without_a_final() {
    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    talk.pause(Boundary::Silence, 500);
    talk.speak(0.5);
    talk.last("one");
    finish(&mut talk);
    assert_eq!((talk.ends(), talk.hung_up), (2, false));
    talk.last("two");
    assert!(talk.hung_up);

    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    talk.last("the start of a");
    finish(&mut talk);
    talk.wait(1_999);
    assert!(!talk.hung_up);
    talk.wait(1);
    assert!(talk.hung_up);

    let mut talk = Talk::new(Channel::Own);
    talk.speak(0.5);
    for _ in 0..13 {
        talk.speak(0.0);
    }
    talk.speak(0.5);
    talk.last("one");
    finish(&mut talk);
    assert!(
        !talk.hung_up,
        "the second sentence of one stream was forgotten"
    );
}

#[test]
fn a_preview_without_its_final_delays_the_stop() {
    let mut talk = Talk::new(Channel::Peer);
    talk.speak(0.5);
    talk.guess("one");
    talk.wait(10_000);
    finish(&mut talk);
    assert!(!talk.hung_up);
    talk.last("One.");
    assert!(talk.hung_up);
}

#[test]
fn every_refusal_of_the_key_is_a_key_problem() {
    let trouble = Trouble {
        provider: "gemini_transcribe",
        operation: "readiness",
        cause: "provider_not_ready",
    };
    let closed = |code: u16, reason: &str| {
        let closed = Closed {
            code: Some(code),
            reason: reason.to_owned(),
        };
        SocketError::Closed(closed)
    };
    let refused = |status: u16, message: &str| {
        let error = json!({ "code": status, "message": message, "status": "INVALID_ARGUMENT" });
        SocketError::Refused {
            status,
            body: json!({ "error": error }).to_string(),
        }
    };
    let (key, project) = (
        FailureCategory::Authentication,
        FailureCategory::Authorization,
    );
    let expired = "API key expired. Please renew the API key.";
    let refusals = [
        (
            closed(1007, "API key not valid. Please pass a valid API key."),
            key,
        ),
        (closed(1007, expired), key),
        (closed(1008, expired), key),
        (
            closed(
                1008,
                "Your API key was reported as leaked. Please use another API key.",
            ),
            key,
        ),
        (
            closed(1008, "API Key not found. Please pass a valid API key."),
            key,
        ),
        (
            closed(
                1008,
                "Method doesn't allow unregistered callers (callers without established",
            ),
            project,
        ),
        (
            closed(
                1008,
                "Requests to this API generativelanguage.googleapis.com are blocked.",
            ),
            project,
        ),
        (
            closed(1008, "Your project has been denied access."),
            project,
        ),
        (refused(400, expired), key),
        (refused(401, ""), key),
        (
            refused(403, "Your project has been denied access."),
            project,
        ),
    ];
    for (error, category) in refusals {
        assert_eq!(trouble.socket(&error).category, category, "{error:?}");
        let mut talk = Talk::new(Channel::Own);
        talk.wire(WireEvent::Lost {
            writing: false,
            error: error.clone(),
        });
        assert!(
            matches!(&talk.take_news()[..], [News::Lost(refusal)] if !refusal.again),
            "{error:?} is tried again"
        );
    }
    let others = [
        closed(1008, "Session closed due to client inactivity."),
        closed(1008, "models/x is not found for API version v1beta"),
        closed(1007, "Request contains an invalid argument."),
        closed(1011, "Internal error encountered."),
        refused(400, "User location is not supported for the API use."),
    ];
    for error in others {
        let category = trouble.socket(&error).category;
        assert!(category != key && category != project, "{error:?}");
    }
}
