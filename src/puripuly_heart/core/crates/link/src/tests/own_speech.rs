use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, Outcome, Recognized, Recognizer, SegmentId, ServedStream, Server, SourceLanguage,
    SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};

use crate::session::ScopeNumber;
use crate::speech::Speaking;
use crate::wire::{Sealed, Unit};

#[derive(Clone)]
struct Speaker {
    speaking: Speaking,
    now: Time,
}

fn segment(number: u64) -> SegmentId {
    SegmentId {
        channel: Channel::Own,
        number,
    }
}

fn recognizer(provider: &str) -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: provider.into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    })
}

fn finished(text: &str) -> Outcome {
    Outcome::Final(Transcript {
        text: text.into(),
        ..Transcript::default()
    })
}

impl Speaker {
    fn using(provider: &str) -> Self {
        let mut speaking = Speaking::default();
        speaking.set_talk(Time(1_000), Some(provider.into()));
        speaking.set_scope(Time(1_000), Some(ScopeNumber(1)));
        Self {
            speaking,
            now: Time(1_000),
        }
    }

    fn tell(&mut self, recognized: Recognized) -> Option<Unit> {
        self.speaking.recognized(self.now, &recognized)
    }

    fn begins(&mut self, number: u64, at: u64) {
        self.now = Time(at);
        self.tell(Recognized::Began {
            segment: segment(number),
            heard_from: Time(at),
            at: Time(at),
            onset: true,
            recognizer: recognizer("local_cohere_nano"),
        });
    }

    fn ends(&mut self, number: u64, at: u64, boundary: Boundary, silence_ms: u64) {
        self.now = Time(at);
        self.tell(Recognized::Ended {
            segment: segment(number),
            at: Time(at),
            boundary,
            silence_ms,
            unfinished: false,
            length_ms: 100,
        });
    }

    fn closes(&mut self, number: u64, at: u64, outcome: Outcome) -> Option<Unit> {
        self.closes_with(number, at, outcome, &[])
    }

    fn joins(&mut self, number: u64, earlier: &[u64], text: &str) -> Option<String> {
        let at = self.now.0;
        self.begins(number, at + 100);
        self.ends(number, at + 200, Boundary::Silence, 0);
        let unit = self.closes_with(number, at + 300, finished(text), earlier);
        unit.map(|unit| unit.text.to_string())
    }

    fn closes_with(
        &mut self,
        number: u64,
        at: u64,
        outcome: Outcome,
        earlier: &[u64],
    ) -> Option<Unit> {
        self.now = Time(at);
        self.tell(Recognized::Closed {
            speech: SpeechId::Segment(segment(number)),
            recognizer: recognizer("local_cohere_nano"),
            outcome,
            joined: earlier.iter().copied().map(segment).collect(),
            voiced_to: None,
            at: Time(at),
        })
    }

    fn unit(&mut self, stream: u64, number: u64, at: u64, voiced_to: u64) -> Option<Unit> {
        self.now = Time(at);
        self.tell(Recognized::Closed {
            speech: SpeechId::Unit {
                channel: Channel::Own,
                stream,
                number,
            },
            recognizer: recognizer("gemini_transcribe"),
            outcome: finished("whole"),
            joined: Vec::new(),
            voiced_to: Some(Time(voiced_to)),
            at: Time(at),
        })
    }

    fn mutes(&mut self) {
        self.tell(Recognized::Interrupted {
            channel: Channel::Own,
            at: self.now,
        });
    }

    fn served(&mut self, service: &str, stream: Option<ServedStream>) {
        self.tell(Recognized::Serving {
            channel: Channel::Own,
            server: Some(Server {
                service: service.into(),
                stream,
            }),
        });
    }
}

fn sealed(unit: Option<Unit>) -> (u64, Option<Sealed>) {
    let unit = unit.expect("the sentence is shared");
    (unit.delay_ms, unit.sealed)
}

#[test]
fn times_are_those_of_the_voice() {
    let mut speaker = Speaker::using("local_cohere_nano");
    speaker.begins(1, 1_000);
    speaker.ends(1, 1_510, Boundary::Silence, 500);
    let first = speaker.closes(1, 1_800, finished("same"));
    speaker.begins(2, 3_000);
    speaker.ends(2, 3_510, Boundary::Pause, 500);
    let second = speaker.closes(2, 4_000, finished("same"));
    let of = |gap_ms, at_pause| Some(Sealed { gap_ms, at_pause });
    assert_eq!(sealed(first), (790, of(None, false)));
    assert_eq!(sealed(second), (990, of(Some(1_990), true)));
}

#[test]
fn muting_drops_open_speech_and_keeps_what_was_finished() {
    let mut speaker = Speaker::using("local_cohere_nano");
    speaker.begins(1, 1_100);
    speaker.ends(1, 1_200, Boundary::Pause, 0);
    speaker.mutes();
    let before = speaker.closes(1, 1_300, finished("before"));
    assert!(sealed(before).1.is_some_and(|sealed| sealed.at_pause));
    speaker.begins(2, 1_400);
    speaker.ends(2, 1_500, Boundary::Silence, 0);
    let after = speaker.closes(2, 1_600, finished("after"));
    assert_eq!(sealed(after).1.and_then(|sealed| sealed.gap_ms), None);
    speaker.begins(3, 1_700);
    speaker.mutes();
    speaker.ends(3, 1_800, Boundary::Silence, 0);
    assert!(speaker.closes(3, 1_900, finished("across")).is_none());
}

#[test]
fn nothing_crosses_into_another_room() {
    let mut speaker = Speaker::using("local_cohere_nano");
    speaker.begins(1, 1_100);
    speaker.ends(1, 1_200, Boundary::Silence, 0);
    speaker.begins(2, 1_250);
    speaker
        .speaking
        .set_scope(Time(1_300), Some(ScopeNumber(2)));
    assert!(speaker.closes(1, 1_400, finished("old")).is_none());
    speaker.ends(2, 1_450, Boundary::Silence, 0);
    assert!(speaker.closes(2, 1_500, finished("open")).is_none());
    speaker.begins(3, 1_600);
    speaker.ends(3, 1_700, Boundary::Silence, 0);
    let fresh = speaker.closes(3, 1_800, finished("fresh"));
    assert_eq!(sealed(fresh).1.and_then(|sealed| sealed.gap_ms), None);
}

#[test]
fn joined_sentences_are_not_shared_twice() {
    for (first, joined, rest) in [
        ("Good morning.", "Good morning, my friends.", "my friends."),
        ("I want to", "I wanted to go home.", "go home."),
        ("Going too", "Going to the shop", "the shop"),
        ("오늘은", "오늘은 날씨가 좋네요", "날씨가 좋네요"),
        ("今日は。", "今日は天気がいいですね。", "天気がいいですね。"),
        ("Hello", "Hello \"you there\"", "\"you there\""),
        ("What?", "Watch out for the car!", "Watch out for the car!"),
    ] {
        let mut speaker = Speaker::using("local_cohere_nano");
        assert_eq!(speaker.joins(1, &[], first).as_deref(), Some(first));
        assert_eq!(speaker.joins(2, &[1], joined).as_deref(), Some(rest));
    }
    let mut speaker = Speaker::using("local_cohere_nano");
    speaker.joins(1, &[], "One.");
    assert_eq!(speaker.joins(2, &[1], "One, two.").as_deref(), Some("two."));
    let third = speaker.joins(3, &[1, 2], "One, two, three.");
    assert_eq!(third.as_deref(), Some("three."));
    assert_eq!(speaker.joins(4, &[1, 2, 3], "One, two, three."), None);
}

#[test]
fn a_joined_sentence_brings_nothing_from_another_room() {
    let mut speaker = Speaker::using("local_cohere_nano");
    speaker.joins(1, &[], "Our secret is out.");
    let scope = Some(ScopeNumber(2));
    speaker.speaking.set_scope(speaker.now, scope);
    let unlike = speaker.clone().joins(2, &[1], "Hour secret is out, hello.");
    assert_eq!(unlike, None);
    let alike = speaker.joins(2, &[1], "Our secret is out, hello.");
    assert_eq!(alike.as_deref(), Some("hello."));
    let unknown = speaker.joins(3, &[0, 1, 2], "Before, our secret is out, hello.");
    assert_eq!(unknown, None);
}

#[test]
fn speech_that_was_cut_is_not_shared() {
    for boundary in [Boundary::Deadline, Boundary::Interrupted] {
        let mut speaker = Speaker::using("local_cohere_nano");
        speaker.begins(1, 1_100);
        speaker.ends(1, 1_200, boundary, 0);
        assert!(speaker.closes(1, 1_300, finished("cut")).is_none());
    }
}

#[test]
fn nobody_relies_on_a_recognizer_that_fails() {
    let mut speaker = Speaker::using("local_cohere_nano");
    assert!(speaker.speaking.ready());
    speaker.begins(1, 1_100);
    speaker.ends(1, 1_200, Boundary::Silence, 0);
    let category = FailureCategory::Unavailable;
    let failed = Outcome::Failed(Failure::new("stt", "recognize", "failed", category));
    assert!(speaker.closes(1, 1_300, failed).is_none());
    assert!(!speaker.speaking.ready());
    speaker.begins(2, 1_400);
    speaker.ends(2, 1_500, Boundary::Silence, 0);
    assert!(speaker.closes(2, 1_600, finished("again")).is_some());
    assert!(speaker.speaking.ready());
}

#[test]
fn a_stream_that_heard_the_room_before_is_not_shared() {
    let mut speaker = Speaker::using("gemini_transcribe");
    assert!(!speaker.speaking.ready());
    let stream = |from_number, heard_from| {
        Some(ServedStream {
            from_number,
            heard_from,
        })
    };
    speaker.served("gemini_transcribe", stream(4, Some(Time(900))));
    assert!(!speaker.speaking.ready());
    assert!(speaker.unit(4, 1, 1_200, 1_100).is_none());
    speaker.served("gemini_transcribe", stream(5, Some(Time(1_300))));
    assert!(speaker.speaking.ready());
    assert!(speaker.unit(4, 2, 1_400, 1_350).is_none());
    let shared = speaker.unit(5, 1, 1_500, 1_420);
    assert_eq!(sealed(shared), (80, None));
    speaker.served("rolling_free", None);
    assert!(!speaker.speaking.ready());
}
