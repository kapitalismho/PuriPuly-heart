use puripuly_base::speech::{Block, Boundary, Heard, Outcome, Position, Recognized, SpeakerRun};
use puripuly_base::{Channel, Time};
use puripuly_network::{Closed, SocketError, TransportError};
use puripuly_recognition::{News, Order, Recognition, Refusal, Speech};
use puripuly_settings::SttProvider;
use serde_json::{Value, json};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;

use super::machine::{MOST_SAMPLES, START_MS};
use super::*;
use crate::free_tier::{Builds, FreeTier};
use crate::samples::{self, begin, end, heard, segment, sound, told};
use crate::session::{Effect, Event, Machine as _};
use crate::stand_in::{Caller, StandIn, Talk, notices_silence};
use crate::wire::WireEvent;

fn opened(speakers: bool) -> Machine {
    let mut machine = Machine::new(speakers);
    machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
    let started = json!({"message_type": "session_started", "session_id": "native-session"});
    let effects = machine.on_event(Time::ZERO, heard(&started));
    assert!(matches!(effects[..], [Effect::News(News::Ready(_))]));
    machine
}

fn cause(refusal: &Refusal) -> &str {
    refusal.failure.fields["recognition_cause"]
        .as_str()
        .unwrap()
}

#[test]
fn the_address_is_that_of_python() {
    for case in samples::values("scribe/openings.json") {
        let service = Scribe::new(
            HttpClients::new(),
            Secret::new("synthetic-key"),
            samples::terms(&case),
            case["speakers"] == true,
        );
        let source = samples::spoken(&case);
        let channel = samples::channel(&case);
        let url = service.address(channel, &service.terms, &source).unwrap();
        let query: Value = url
            .query_pairs()
            .map(|(name, value)| json!([name, value]))
            .collect();
        assert_eq!(query, case["query"], "{case}");
        let mut bare = url;
        bare.set_query(None);
        assert_eq!(bare.as_str(), case["address"]);
        let headers = line(&service.http, &service.key).unwrap().headers;
        assert_eq!(
            headers["xi-api-key"],
            *case["headers"]["xi-api-key"].as_str().unwrap()
        );
    }
}

fn runs(text: &str, runs: &[SpeakerRun]) -> Value {
    let run = |run: &SpeakerRun| {
        let label = run.speaker.as_ref().map(|speaker| &*speaker.label);
        json!([&text[run.text.clone()], label])
    };
    runs.iter().map(run).collect()
}

#[test]
fn answers_become_the_texts_and_speakers_python_makes_of_them() {
    for (number, case) in samples::values("scribe/texts.json").iter().enumerate() {
        let speakers = case["speakers"] == true;
        let mut machine = opened(speakers);
        let mut texts = Vec::new();
        for (place, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let place = format!("case {number} step {place}: {step}");
            if let Some(turn) = step["begin"].as_u64() {
                machine.on_event(Time::ZERO, begin(turn));
                continue;
            }
            if let Some(turn) = step["end"].as_u64() {
                machine.on_event(Time::ZERO, end(turn, Boundary::Silence, 1));
                continue;
            }
            let mut found = Vec::new();
            let mut revised = Vec::new();
            for effect in machine.on_event(Time::ZERO, heard(&step["message"])) {
                let Effect::News(news) = effect else { continue };
                match news {
                    News::Guess {
                        speech: Speech::Segment(turn),
                        transcript,
                        ..
                    } => {
                        found.push(json!({"guess": *transcript.text, "turn": turn.number}));
                    }
                    News::Closed {
                        speech: Speech::Segment(turn),
                        outcome,
                        ..
                    } => {
                        let (outcome, transcript) = match outcome {
                            Outcome::Final(transcript) => ("final", transcript),
                            Outcome::Empty => ("empty", Default::default()),
                            other => panic!("{other:?}: {place}"),
                        };
                        found.push(json!({
                            "outcome": outcome,
                            "turn": turn.number,
                            "text": *transcript.text,
                            "speakers": runs(&transcript.text, &transcript.speakers),
                        }));
                        texts.push(transcript.text);
                    }
                    News::SpeakersRevised { segment, speakers } => {
                        let text = &texts[segment.number as usize];
                        revised.push(json!({
                            "turn": segment.number,
                            "speakers": runs(text, &speakers),
                        }));
                    }
                    News::SpeakersMerged { from, into } => {
                        let revised = std::mem::take(&mut revised);
                        let merged = json!([*from.label, *into.label]);
                        found.push(json!({"revised": revised, "merged": merged}));
                    }
                    News::Lost(refusal) => {
                        found.push(json!({"ended": cause(&refusal), "again": refusal.again}));
                    }
                    other => panic!("{other:?}: {place}"),
                }
            }
            if !revised.is_empty() {
                found.push(json!({"revised": revised, "merged": null}));
            }
            let mut expected = step["heard"].clone();
            let expected = expected.as_array_mut().unwrap();
            expected.retain(|told| told["outcome"] != "failed");
            if !speakers {
                for told in &mut *expected {
                    if told.get("speakers").is_some() {
                        told["speakers"] = json!([]);
                    }
                }
            }
            assert_eq!(found, *expected, "{place}");
        }
    }
}

#[test]
fn failures_are_judged_as_python_judges_them() {
    let values = samples::value("scribe/failures.json");
    let category = |refusal: &Refusal| {
        serde_json::to_value(crate::failure::category_text(refusal.failure.category)).unwrap()
    };
    for case in values["errors"].as_array().unwrap() {
        let mut machine = opened(false);
        machine.on_event(Time::ZERO, begin(1));
        let error = json!({"message_type": case["error"], "error": "private"});
        let refusal = told(machine.on_event(Time::ZERO, heard(&error)))
            .lost
            .unwrap();
        assert_eq!(refusal.again, case["again"], "{case}");
        assert_eq!(category(&refusal), case["category"], "{case}");
        assert!(!format!("{refusal:?}").contains("private"));
    }
    for case in values["opening"].as_array().unwrap() {
        let mut machine = Machine::new(false);
        let error = if let Some(status) = case["status"].as_u64() {
            SocketError::Refused {
                status: status as u16,
                body: String::new(),
            }
        } else if case["transport"] == "timeout" {
            SocketError::Transport(TransportError::Timeout)
        } else if case["transport"] == "network" {
            SocketError::Transport(TransportError::Network)
        } else {
            let code = case["close"].as_u64().map(|code| code as u16);
            SocketError::Closed(Closed {
                code,
                reason: String::new(),
            })
        };
        let refused = Event::Wire(WireEvent::Refused(error));
        let refusal = told(machine.on_event(Time::ZERO, refused)).lost.unwrap();
        assert_eq!(refusal.again, case["again"], "{case}");
        assert_eq!(category(&refusal), case["category"], "{case}");
    }
    for case in values["vocabularies"].as_array().unwrap() {
        let terms: Vec<String> = serde_json::from_value(case["terms"].clone()).unwrap();
        assert_eq!(json!(shortened(&terms)), case["kept"]);
    }
}

#[test]
fn an_outage_behind_a_proxy_is_passing() {
    let error = SocketError::Transport(TransportError::Proxy);
    let refused = Event::Wire(WireEvent::Refused(error));
    let told = told(Machine::new(false).on_event(Time::ZERO, refused));
    assert!(told.lost.unwrap().again);
}

#[test]
fn at_most_thirty_seconds_of_sound_wait_for_one_commit() {
    let mut machine = opened(false);
    let committed = |index: u64| {
        heard(&json!({"message_type": "committed_transcript", "text": "", "segment_index": index}))
    };
    let half = vec![0.0; MOST_SAMPLES / 2];
    for number in [1, 2] {
        machine.on_event(Time::ZERO, begin(number));
        for _ in 0..2 {
            let told = told(machine.on_event(Time::ZERO, sound(number, 0, &half)));
            assert!(told.lost.is_none());
        }
        if number == 1 {
            let end = end(1, Boundary::Deadline, 1);
            machine.on_event(Time::ZERO, end);
            machine.on_event(Time::ZERO, committed(0));
        }
    }
    let refusal = told(machine.on_event(Time::ZERO, sound(2, 0, &[0.0])))
        .lost
        .unwrap();
    assert_eq!(cause(&refusal), "scribe_manual_commit_audio_limit");
    assert!(refusal.again);
}

#[test]
fn a_silent_session_sends_a_sign_of_life() {
    let mut machine = opened(false);
    machine.on_event(Time(4_000), begin(1));
    machine.on_event(Time(4_000), sound(1, 0, &[0.0; 512]));
    assert_eq!(machine.wake(), Some(Time(14_000)));
    let effects = machine.on_event(Time(14_000), Event::Tick);
    let [Effect::Say(puripuly_network::Frame::Text(text))] = &effects[..] else {
        panic!("{effects:?}");
    };
    let chunk: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        chunk,
        json!({
            "message_type": "input_audio_chunk",
            "audio_base_64": "",
            "sample_rate": 16_000,
            "commit": false,
        })
    );
    assert_eq!(machine.wake(), Some(Time(24_000)));
}

#[test]
fn a_session_that_never_starts_is_lost_in_time() {
    let mut machine = Machine::new(false);
    machine.on_event(Time(1), Event::Wire(WireEvent::Opened));
    assert_eq!(machine.wake(), Some(Time(1 + START_MS)));
    let refusal = told(machine.on_event(Time(1 + START_MS), Event::Tick))
        .lost
        .unwrap();
    assert!(refusal.again);
}

async fn greeted(server: &StandIn) -> (Talk, Caller) {
    let address = format!("ws://127.0.0.1:{}/realtime", server.port);
    let key = Secret::new("key");
    let service = Scribe::at(HttpClients::new(), address, key, Vec::new(), false);
    let talk = Talk::open(&service, Channel::Own);
    let mut caller = server.answer().await;
    assert_eq!(caller.asked.headers()["xi-api-key"], "key");
    let started = json!({"message_type": "session_started", "session_id": "one"});
    caller.tell(started).await;
    (talk, caller)
}

#[tokio::test]
async fn a_session_commits_waits_for_the_text_and_leaves() {
    let server = StandIn::new().await;
    let (mut talk, mut caller) = greeted(&server).await;
    talk.is_ready().await;
    for number in [1, 2] {
        talk.begin(number);
        talk.sound(number);
        assert_eq!(caller.read().await["commit"], false);
        assert!(matches!(talk.news().await, News::Sent { .. }));
        talk.end(number);
        if number == 2 {
            talk.order(Order::Finish);
        }
        assert_eq!(caller.read().await["commit"], true);
        talk.is_quiet().await;
        let text = json!({"message_type": "committed_transcript", "text": " said "});
        caller.tell(text).await;
        let News::Closed {
            speech,
            outcome: Outcome::Final(transcript),
            ..
        } = talk.news().await
        else {
            panic!("the segment was not closed with its text");
        };
        assert_eq!(speech, Speech::Segment(segment(number)));
        assert_eq!(&*transcript.text, "said");
    }
    caller.is_left().await;
    assert_eq!(talk.news().await, News::Released);
}

#[tokio::test]
async fn a_lost_session_says_why() {
    let error = json!({"message_type": "auth_error", "error": "private"});
    for (lose, expected, again) in [
        ("cut", "scribe_connection_ended", true),
        ("leave", "scribe_connection_closed", true),
        ("policy", "scribe_connection_ended", true),
        ("refuse", "scribe_auth_error", false),
    ] {
        let server = StandIn::new().await;
        let (mut talk, mut caller) = greeted(&server).await;
        talk.is_ready().await;
        talk.begin(1);
        talk.sound(1);
        caller.read().await;
        assert!(matches!(talk.news().await, News::Sent { .. }));
        let kept = match lose {
            "cut" => {
                caller.cut();
                None
            }
            "leave" => {
                caller.hang_up(1000).await;
                Some(caller)
            }
            "policy" => {
                caller.hang_up(1008).await;
                Some(caller)
            }
            _ => {
                caller.tell(error.clone()).await;
                caller.is_left().await;
                Some(caller)
            }
        };
        let News::Lost(refusal) = talk.news().await else {
            panic!("the loss was not told");
        };
        assert_eq!(
            (cause(&refusal), refusal.again),
            (expected, again),
            "{lose}"
        );
        drop(kept);
        assert_eq!(talk.news().await, News::Released);
    }
}

#[tokio::test]
async fn a_dead_line_is_noticed_as_in_python() {
    let line = line(&HttpClients::new(), &Secret::new("key")).unwrap();
    let noticed = notices_silence(&line).await.unwrap();
    assert_eq!(noticed.as_secs(), 40);
}

struct Ear {
    recognition: Recognition,
    clock: Clock,
    position: u64,
}

impl Ear {
    fn speak(&mut self, number: u64, blocks: usize) {
        let segment = segment(number);
        self.recognition.heard(Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 700,
            from: Position(self.position),
            lead: Vec::new(),
        });
        for _ in 0..blocks {
            let block = Block {
                at: Position(self.position),
                heard: self.clock.now(),
                samples: [0.25; 512].into(),
                likeness: 1.0,
                voiced: true,
            };
            self.position += 512;
            self.recognition.heard(Heard::Sound {
                segment: Some(segment),
                block,
            });
        }
        self.recognition.heard(Heard::Ended {
            segment,
            boundary: Boundary::Silence,
            silence_ms: 700,
            unfinished: false,
            at: self.clock.now(),
        });
    }
}

async fn answers_commits(server: &StandIn) {
    loop {
        let mut caller = server.answer().await;
        let started = json!({"message_type": "session_started", "session_id": "one"});
        caller.tell(started).await;
        while let Message::Text(text) = caller.heard().await {
            if text.contains(r#""commit":true"#) {
                let said = json!({"message_type": "committed_transcript", "text": "said"});
                caller.tell(said).await;
            } else if text.starts_with("gone") {
                break;
            }
        }
    }
}

async fn too_long_a_segment_fails_alone(server: &StandIn, service: Arc<dyn Service>) {
    let clock = Clock::default();
    let (recognition, mut recognized) = puripuly_recognition::start(Channel::Own, clock);
    let recognizer = Recognizer {
        provider: service.provider().into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    };
    recognition.choose(Arc::new(recognizer), service);
    recognition.start();
    let mut ear = Ear {
        recognition,
        clock,
        position: 0,
    };
    let listening = async {
        for (number, blocks, whole) in [(1, 20, true), (2, 970, false), (3, 20, true)] {
            ear.speak(number, blocks);
            let outcome = loop {
                let news = timeout(Duration::from_secs(10), recognized.recv()).await;
                if let Recognized::Closed { outcome, .. } = news.unwrap().unwrap() {
                    break outcome;
                }
            };
            match outcome {
                Outcome::Final(_) => assert!(whole, "{number}"),
                Outcome::Failed(failure) => {
                    assert!(!whole, "{number}: {failure}");
                    let why = "scribe_manual_commit_audio_limit";
                    assert_eq!(failure.fields["recognition_cause"], why);
                }
                other => panic!("{other:?}"),
            }
        }
    };
    tokio::select! {
        () = listening => {}
        () = answers_commits(server) => {}
    }
}

#[tokio::test]
async fn talk_goes_on_after_a_segment_that_was_too_long() {
    let server = StandIn::new().await;
    let address = format!("ws://127.0.0.1:{}/realtime", server.port);
    let scribe = move |key| {
        let http = HttpClients::new();
        Arc::new(Scribe::at(http, address.clone(), key, Vec::new(), false)) as Arc<dyn Service>
    };
    too_long_a_segment_fails_alone(&server, scribe(Secret::new("key"))).await;
    let tier = FreeTier::new(
        &[SttProvider::ElevenlabsScribe],
        Builds {
            scribe: Box::new(scribe),
            gemini: Box::new(|_| unreachable!("not chosen")),
            deepgram: Box::new(|_| unreachable!("not chosen")),
        },
    );
    tier.set_key(&SttProvider::ElevenlabsScribe, Some(Secret::new("key")));
    too_long_a_segment_fails_alone(&server, Arc::new(tier)).await;
}
