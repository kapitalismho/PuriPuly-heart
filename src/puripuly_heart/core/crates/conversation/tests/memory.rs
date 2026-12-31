use std::sync::Arc;

use puripuly_base::speech::{
    LanguageRun, Outcome, Recognized, Recognizer, SegmentId, SourceLanguage, Speaker, SpeakerRun,
    SpeechId, Transcript,
};
use puripuly_base::{
    Channel, Failure, FailureCategory, Origin, Target, TargetState, Text, Time, Turn, TurnId,
    TurnPhase, Voice,
};
use puripuly_conversation::{
    Conversation, Effect, Event, History, Languages, Limits, Request, Service, Settings, TypedLine,
};

fn settings(source: &str, translating: bool) -> Arc<Settings> {
    let languages = |source: &str, target: &str| Languages {
        source: source.into(),
        detected: false,
        targets: vec![target.into()],
    };
    Arc::new(Settings {
        own: languages(source, "en"),
        peer: languages("en", "ko"),
        peer_speakers: true,
        translating,
        concurrency: 10,
        prompt: None,
        captions: true,
        caption_scale_percent: 100,
    })
}

struct Talk {
    conversation: Conversation,
}

impl Talk {
    fn new() -> Self {
        let mut conversation = Conversation::new(settings("ko", true), Limits::default());
        let service = Service {
            insists: false,
            slots: None,
        };
        conversation.on_event(Time::ZERO, Event::ServiceReplaced(Some(service)));
        Self { conversation }
    }

    fn ask(&mut self, at: u64, text: &str) -> Request {
        let line = TypedLine::new(text).expect("text");
        let effects = self.conversation.on_event(Time(at), Event::Typed(line));
        let request = effects.into_iter().find_map(|effect| match effect {
            Effect::Translate(request) => Some(request),
            _ => None,
        });
        request.expect("a request")
    }

    fn say(&mut self, at: u64, text: &str) -> Request {
        let request = self.ask(at, text);
        let result = Ok(format!("<{text}>").into());
        self.conversation.on_event(
            Time(at),
            Event::Answered {
                ticket: request.ticket,
                result,
            },
        );
        request
    }
}

#[test]
fn a_copied_line_is_typed_and_keeps_its_origin() {
    let mut conversation = Conversation::new(settings("ko", false), Limits::default());
    let line = TypedLine::copied("안녕").expect("text");
    let effects = conversation.on_event(Time::ZERO, Event::Typed(line));
    let turn = effects.into_iter().find_map(|effect| match effect {
        Effect::Turn(turn) => Some(turn),
        _ => None,
    });
    let turn = turn.expect("a turn");
    assert_eq!((turn.origin, turn.typed()), (Origin::Copied, true));
}

fn sources(request: &Request) -> Vec<&str> {
    request
        .context
        .iter()
        .map(|entry| &*entry.source.text)
        .collect()
}

fn context(request: &Request) -> Vec<(&str, Vec<&str>)> {
    request
        .context
        .iter()
        .map(|entry| {
            (
                &*entry.source.text,
                entry.translations.iter().map(|text| &*text.text).collect(),
            )
        })
        .collect()
}

#[test]
fn context_holds_the_last_four_lines_of_one_minute_in_the_same_language() {
    let mut talk = Talk::new();
    assert_eq!(context(&talk.say(0, "one")), []);
    talk.say(1_000, "x");
    talk.say(2_000, "two");
    let failed = talk.ask(3_000, "three");
    let failure = Failure::new(
        "translation",
        "translate",
        "provider_error",
        FailureCategory::Provider,
    );
    talk.conversation.on_event(
        Time(3_000),
        Event::Answered {
            ticket: failed.ticket,
            result: Err(failure),
        },
    );
    let request = talk.say(59_999, "four");
    assert_eq!(
        context(&request),
        [
            ("one", vec!["<one>"]),
            ("two", vec!["<two>"]),
            ("three", vec![])
        ]
    );
    let entry = &request.context[0];
    assert_eq!(
        (
            &*entry.origin,
            entry.channel,
            &*entry.translations[0].language
        ),
        ("manual", Channel::Own, "en")
    );
    let request = talk.say(60_000, "five");
    assert_eq!(sources(&request), ["two", "three", "four"]);
    let request = talk.say(60_001, "six");
    assert_eq!(sources(&request), ["two", "three", "four", "five"]);
    talk.conversation
        .on_event(Time(60_002), Event::Configured(settings("ja", true)));
    assert_eq!(context(&talk.say(60_002, "seven")), []);
    talk.conversation
        .on_event(Time(60_003), Event::Configured(settings("ko", true)));
    assert_eq!(sources(&talk.say(60_003, "eight")), ["four", "five", "six"]);
    for translating in [false, true] {
        talk.conversation
            .on_event(Time(60_004), Event::Configured(settings("ko", translating)));
    }
    assert_eq!(context(&talk.say(60_004, "nine")), []);
}

#[test]
fn a_speaker_keeps_the_color_when_listening_starts_again() {
    let mut talk = Talk::new();
    let recognizer = Arc::new(Recognizer {
        provider: "elevenlabs_scribe".into(),
        revision: 0,
        source: SourceLanguage::Fixed("en".into()),
    });
    let mut speaks = |number: u64, label: &str| {
        let segment = SegmentId {
            channel: Channel::Peer,
            number,
        };
        let at = Time(number * 10_000);
        let speaker = Speaker {
            service: "elevenlabs_scribe".into(),
            scope: "session".into(),
            label: label.into(),
        };
        let run = SpeakerRun {
            text: 0..5,
            speaker: Some(speaker),
            spoken_ms: None,
            overlaps: false,
        };
        let mut conversation = |heard| conversation_of(&mut talk, at, Event::Recognized(heard));
        conversation(Recognized::Began {
            segment,
            onset: true,
            heard_from: at,
            at,
            recognizer: recognizer.clone(),
        });
        let effects = conversation(Recognized::Closed {
            speech: SpeechId::Segment(segment),
            recognizer: recognizer.clone(),
            outcome: Outcome::Final(Transcript {
                text: "Hello".into(),
                speakers: [run].into(),
                ..Transcript::default()
            }),
            joined: Vec::new(),
            voiced_to: None,
            at,
        });
        let ticket = effects.iter().find_map(|effect| match effect {
            Effect::Translate(request) => Some(request.ticket),
            _ => None,
        });
        let answered = Event::Answered {
            ticket: ticket.expect("a request"),
            result: Ok("hi".into()),
        };
        let effects = conversation_of(&mut talk, at, answered);
        let voice = effects.into_iter().find_map(|effect| match effect {
            Effect::Piece(piece) => match piece.voice {
                Voice::Known { color, .. } => color,
                _ => None,
            },
            _ => None,
        });
        conversation_of(&mut talk, at, Event::Stopped(Channel::Peer));
        voice.expect("a color")
    };
    let (first, second) = (speaks(1, "a"), speaks(2, "b"));
    assert_ne!(first, second);
    assert_eq!(speaks(3, "b"), second);
    assert_eq!(speaks(4, "a"), first);
}

#[test]
fn the_history_drops_the_outer_spaces_a_caption_keeps() {
    let mut talk = Talk::new();
    let run = |text, language: &str| LanguageRun {
        text,
        language: language.into(),
    };
    let heard = Recognized::Closed {
        speech: SpeechId::Unit {
            channel: Channel::Peer,
            stream: 1,
            number: 1,
        },
        recognizer: Arc::new(Recognizer {
            provider: "gemini_transcribe".into(),
            revision: 0,
            source: SourceLanguage::Detected {
                expected: Arc::default(),
            },
        }),
        outcome: Outcome::Final(Transcript {
            text: "  Hello ".into(),
            languages: [run(0..8, "en")].into(),
            ..Transcript::default()
        }),
        joined: Vec::new(),
        voiced_to: None,
        at: Time::ZERO,
    };
    conversation_of(
        &mut talk,
        Time::ZERO,
        Event::Configured(settings("ko", false)),
    );
    let effects = conversation_of(&mut talk, Time::ZERO, Event::Recognized(heard));
    let piece = effects.iter().find_map(|effect| match effect {
        Effect::Piece(piece) => Some((&*piece.source.text, &*piece.heard)),
        _ => None,
    });
    let runs = [run(0..8, "en")];
    assert_eq!(piece, Some(("  Hello ", &runs[..])));
    let mut turns = effects.iter().filter_map(|effect| match effect {
        Effect::Turn(turn) => Some((&*turn.source.text, &*turn.heard)),
        _ => None,
    });
    let runs = [run(0..5, "en")];
    assert_eq!(turns.next_back(), Some(("Hello", &runs[..])));
}

#[test]
fn a_caption_joined_from_two_languages_is_translated_from_neither() {
    let recognizer = Arc::new(Recognizer {
        provider: "qwen_audio".into(),
        revision: 0,
        source: SourceLanguage::Detected {
            expected: Arc::default(),
        },
    });
    let said = |text: &str, language: &str| Transcript {
        text: text.into(),
        languages: [LanguageRun {
            text: 0..text.len(),
            language: language.into(),
        }]
        .into(),
        ..Transcript::default()
    };
    for (second, language, expected) in [
        ("tomorrow is fine.", "en", "en"),
        ("明日行きます。", "ja", "auto"),
    ] {
        let mut talk = Talk::new();
        let mut detecting = Arc::unwrap_or_clone(settings("ko", true));
        detecting.peer.detected = true;
        conversation_of(&mut talk, Time::ZERO, Event::Configured(detecting.into()));
        let mut hears = |number: u64, at: u64, text: &str, language: &str| {
            let speech = SpeechId::Segment(SegmentId {
                channel: Channel::Peer,
                number,
            });
            let guess = Recognized::Guess {
                speech,
                recognizer: recognizer.clone(),
                transcript: Transcript {
                    text: text.into(),
                    ..Transcript::default()
                },
                settled: 0,
                early: false,
                at: Time(at),
            };
            let closed = Recognized::Closed {
                speech,
                recognizer: recognizer.clone(),
                outcome: Outcome::Final(said(text, language)),
                joined: Vec::new(),
                voiced_to: None,
                at: Time(at + 300),
            };
            conversation_of(&mut talk, Time(at), Event::Recognized(guess));
            let effects = conversation_of(&mut talk, Time(at + 300), Event::Recognized(closed));
            let request = effects.into_iter().find_map(|effect| match effect {
                Effect::Translate(request) => Some(request),
                _ => None,
            });
            request.expect("a request").source
        };
        assert_eq!(&*hears(1, 0, "Well,", "en").language, "en");
        let source = hears(2, 1_000, second, language);
        assert!(source.text.starts_with("Well,"), "{source:?}");
        assert!(source.text.ends_with(second), "{source:?}");
        assert_eq!(&*source.language, expected);
    }
}

fn conversation_of(talk: &mut Talk, at: Time, event: Event) -> Vec<Effect> {
    talk.conversation.on_event(at, event)
}

fn turn(id: u64, typed: bool, phase: TurnPhase, states: &[TargetState]) -> Turn {
    let languages: [Arc<str>; 2] = ["en".into(), "ja".into()];
    Turn {
        id: TurnId(id),
        place: TurnId(id),
        after: None,
        channel: Channel::Own,
        origin: if typed { Origin::Typed } else { Origin::Spoken },
        heard: Arc::default(),
        source: Text {
            text: "line".into(),
            language: "ko".into(),
        },
        targets: states
            .iter()
            .zip(languages)
            .map(|(state, language)| Target {
                language,
                state: state.clone(),
            })
            .collect(),
        phase,
        started: Time::ZERO,
    }
}

#[test]
fn a_typed_line_enters_the_history_with_its_first_result() {
    let mut history = History::default();
    let ready = TargetState::Ready("answer".into());
    let pending = TargetState::Pending;
    assert!(!history.apply(
        &turn(
            1,
            true,
            TurnPhase::Closed,
            &[pending.clone(), pending.clone()]
        ),
        || "1".to_owned(),
    ));
    assert!(!history.apply(&turn(9, true, TurnPhase::Complete, &[]), || "1".to_owned()));
    assert!(history.apply(
        &turn(
            1,
            true,
            TurnPhase::Closed,
            &[pending.clone(), ready.clone()]
        ),
        || "2".to_owned(),
    ));
    assert!(!history.apply(
        &turn(
            1,
            true,
            TurnPhase::Failed,
            &[TargetState::Failed, ready.clone()]
        ),
        || "3".to_owned(),
    ));
    let entry = &history.entries()[0];
    assert_eq!(
        (
            &*entry.time,
            entry.active,
            entry.failed,
            entry.translations.len()
        ),
        ("2", false, false, 1)
    );
    assert!(history.apply(
        &turn(2, true, TurnPhase::Failed, &[TargetState::Failed]),
        || "4".to_owned(),
    ));
    assert!(history.apply(
        &turn(3, true, TurnPhase::Expired, &[TargetState::SourceOnly]),
        || "5".to_owned(),
    ));
    assert!(history.apply(
        &turn(4, true, TurnPhase::Cancelled, &[TargetState::Cancelled]),
        || "6".to_owned(),
    ));
    let shown: Vec<_> = history
        .entries()
        .iter()
        .map(|entry| (entry.id.0, entry.failed, entry.readable))
        .collect();
    assert_eq!(
        shown,
        [
            (1, false, true),
            (2, true, true),
            (3, false, false),
            (4, false, false)
        ]
    );
}

#[test]
fn a_spoken_line_is_in_the_history_while_it_is_open() {
    let mut history = History::default();
    assert!(history.apply(
        &turn(1, false, TurnPhase::Open, &[TargetState::Pending]),
        || "1".to_owned(),
    ));
    assert!(history.entries()[0].active);
    assert_eq!(history.withdraw(TurnId(1)), Some(Channel::Own));
    assert!(history.entries().is_empty());
}

#[test]
fn the_history_drops_five_hundred_entries_above_fifteen_hundred() {
    let mut history = History::default();
    for id in 1..=1_500 {
        history.apply(
            &turn(id, true, TurnPhase::Complete, &[TargetState::SourceOnly]),
            String::new,
        );
    }
    assert_eq!(history.entries().len(), 1_500);
    history.apply(
        &turn(1_501, true, TurnPhase::Complete, &[TargetState::SourceOnly]),
        String::new,
    );
    assert_eq!(
        (history.entries().len(), history.entries()[0].id),
        (1_001, TurnId(501))
    );
}
