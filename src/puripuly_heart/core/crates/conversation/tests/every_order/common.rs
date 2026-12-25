use std::ops::Range;
use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, Outcome, Recognized, Recognizer, SegmentId, SourceLanguage, Speaker, SpeakerRun,
    SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_conversation::{Conversation, Event, Languages, Limits, Service, Settings};

pub const SERVICE: Service = Service {
    insists: false,
    slots: None,
};

pub fn languages(source: &str, targets: &[&str]) -> Languages {
    Languages {
        source: source.into(),
        detected: false,
        targets: targets.iter().map(|target| (*target).into()).collect(),
    }
}

pub fn settings(targets: &[&str]) -> Settings {
    Settings {
        own: languages("ko", targets),
        peer: languages("en", &["ko"]),
        peer_speakers: true,
        translating: true,
        concurrency: 10,
        prompt: None,
        captions: true,
        caption_scale_percent: 100,
    }
}

pub fn conversation(settings: &Settings, limits: Limits) -> Conversation {
    let mut conversation = Conversation::new(Arc::new(settings.clone()), limits);
    conversation.on_event(Time::ZERO, Event::ServiceReplaced(Some(SERVICE)));
    conversation
}

pub fn failure() -> Failure {
    Failure::new(
        "translation",
        "translate",
        "provider_error",
        FailureCategory::Provider,
    )
}

pub fn recognizer(provider: &str, source: &str) -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: provider.into(),
        revision: 0,
        source: SourceLanguage::Fixed(source.into()),
    })
}

pub fn segment(channel: Channel, number: u64) -> SegmentId {
    SegmentId { channel, number }
}

pub fn began(segment: SegmentId, recognizer: &Arc<Recognizer>, now: Time) -> Event {
    Event::Recognized(Recognized::Began {
        segment,
        onset: true,
        heard_from: now,
        at: now,
        recognizer: recognizer.clone(),
    })
}

pub fn ended(segment: SegmentId, now: Time) -> Event {
    Event::Recognized(Recognized::Ended {
        segment,
        boundary: Boundary::Silence,
        silence_ms: 300,
        unfinished: false,
        length_ms: 1_000,
        at: now.after(1_000),
    })
}

pub fn said(text: &str) -> Transcript {
    Transcript {
        text: text.into(),
        ..Transcript::default()
    }
}

pub fn runs(text: &str, labels: &[Option<&str>]) -> Arc<[SpeakerRun]> {
    let mut start = 0;
    let run = |(word, label): (&str, &Option<&str>)| {
        let text: Range<usize> = start..start + word.len();
        start = text.end;
        SpeakerRun {
            text,
            speaker: label.map(|label| Speaker {
                service: "elevenlabs_scribe".into(),
                scope: "session".into(),
                label: label.into(),
            }),
            spoken_ms: None,
            overlaps: false,
        }
    };
    text.split_inclusive(' ').zip(labels).map(run).collect()
}

pub fn guess(
    segment: SegmentId,
    recognizer: &Arc<Recognizer>,
    text: &str,
    settled: usize,
    early: bool,
    now: Time,
) -> Event {
    Event::Recognized(Recognized::Guess {
        speech: SpeechId::Segment(segment),
        recognizer: recognizer.clone(),
        transcript: said(text),
        settled,
        early,
        at: now,
    })
}

pub fn closed(
    segment: SegmentId,
    recognizer: &Arc<Recognizer>,
    outcome: Outcome,
    now: Time,
) -> Event {
    Event::Recognized(Recognized::Closed {
        speech: SpeechId::Segment(segment),
        recognizer: recognizer.clone(),
        outcome,
        joined: Vec::new(),
        voiced_to: None,
        at: now,
    })
}
