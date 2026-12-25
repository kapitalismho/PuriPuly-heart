use std::sync::Arc;

use puripuly_base::speech::{
    Original, Outcome, PEER_SHARING, Recognized, Recognizer, SegmentId, SourceLanguage, SpeechId,
    Transcript,
};
use puripuly_base::{Channel, Piece, Time, Voice};
use puripuly_conversation::{
    Conversation, Effect, Event, Languages, Limits, Originals, Request, Service, Settings,
};

struct Listener {
    now: Time,
    conversation: Conversation,
    originals: u64,
    requests: Vec<Request>,
    pieces: Vec<Arc<Piece>>,
    translated: Vec<(Vec<u64>, Arc<str>)>,
    load: Originals,
}

impl Listener {
    fn new() -> Self {
        let languages = |source: &str, target: &str| Languages {
            source: source.into(),
            detected: false,
            targets: vec![target.into()],
        };
        let settings = Settings {
            own: languages("ko", "en"),
            peer: languages("en", "ko"),
            peer_speakers: false,
            translating: true,
            concurrency: 10,
            prompt: None,
            captions: true,
            caption_scale_percent: 100,
        };
        let mut listener = Self {
            now: Time(1_000),
            conversation: Conversation::new(Arc::new(settings), Limits::default()),
            originals: 0,
            requests: Vec::new(),
            pieces: Vec::new(),
            translated: Vec::new(),
            load: Originals::default(),
        };
        listener.happens(Event::ServiceReplaced(Some(Service {
            insists: false,
            slots: None,
        })));
        listener.happens(Event::Direct(true));
        listener
    }

    fn happens(&mut self, event: Event) {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => self.requests.push(request),
                Effect::Piece(piece) => self.pieces.push(piece),
                Effect::OriginalsTranslated(originals, text) => {
                    self.translated.push((originals, text));
                }
                Effect::Originals(load) => self.load = load,
                _ => {}
            }
        }
    }

    fn receives(&mut self, speaker: u32, run: &str, text: &str, gap_ms: Option<u64>, seal: Seal) {
        self.originals += 1;
        self.happens(Event::Original(Arc::new(Original {
            id: self.originals,
            speaker,
            color: Some(speaker as u8 - 1),
            run: run.into(),
            text: text.into(),
            spoken_to: self.now,
            gap_ms,
            at_pause: seal == Seal::Pause,
            estimated: seal == Seal::Estimated,
        })));
    }

    fn answers(&mut self) {
        let waiting: Vec<Request> = std::mem::take(&mut self.requests);
        for request in waiting {
            self.happens(Event::Answered {
                ticket: request.ticket,
                result: Ok(format!("<{}>", request.source.text).into()),
            });
        }
    }

    fn begins(&mut self, number: u64) {
        self.happens(Event::Recognized(Recognized::Began {
            segment: segment(number),
            heard_from: self.now,
            at: self.now,
            onset: true,
            recognizer: recognizer(),
        }));
    }

    fn hears(&mut self, number: u64, text: &str) {
        self.happens(Event::Recognized(Recognized::Closed {
            speech: SpeechId::Segment(segment(number)),
            recognizer: recognizer(),
            outcome: Outcome::Final(Transcript {
                text: text.into(),
                ..Transcript::default()
            }),
            joined: Vec::new(),
            voiced_to: Some(self.now),
            at: self.now,
        }));
    }
}

fn segment(number: u64) -> SegmentId {
    SegmentId {
        channel: Channel::Peer,
        number,
    }
}

fn recognizer() -> Arc<Recognizer> {
    Arc::new(Recognizer {
        provider: "deepgram".into(),
        revision: 1,
        source: SourceLanguage::Fixed("en".into()),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seal {
    Silence,
    Pause,
    Estimated,
}

#[test]
fn only_neighbours_of_one_speaker_and_run_are_joined() {
    let mut listener = Listener::new();
    let mut asked = Vec::new();
    for (speaker, run, text, gap_ms, seal) in [
        (1, "a.1", "Finished.", None, Seal::Pause),
        (2, "b.1", "Another", None, Seal::Silence),
        (1, "a.1", "Next.", Some(200), Seal::Silence),
        (2, "b.1", "piece", Some(800), Seal::Silence),
        (2, "b.1", "more", Some(800), Seal::Silence),
        (1, "a.1", "Ended.", None, Seal::Pause),
        (1, "a.1", "Next.", Some(200), Seal::Pause),
        (1, "new.1", "Fresh.", Some(200), Seal::Silence),
        (2, "b.1", "fragment", None, Seal::Estimated),
        (2, "b.1", "fragment", None, Seal::Estimated),
    ] {
        listener.receives(speaker, run, text, gap_ms, seal);
        let request = listener.requests.last().expect("a request");
        asked.push((request.source.text.to_string(), request.turn));
        listener.answers();
    }
    let texts: Vec<&str> = asked.iter().map(|(text, _)| &**text).collect();
    let expected = [
        "Finished.",
        "Another",
        "Next.",
        "piece",
        "piece more",
        "Ended.",
        "Ended. Next.",
        "Fresh.",
        "fragment",
        "fragment",
    ];
    assert_eq!(texts, expected);
    let same = |a: usize, b: usize| asked[a].1 == asked[b].1;
    assert!(same(3, 4) && same(5, 6));
    assert!(!same(0, 2) && !same(1, 3) && !same(6, 7) && !same(8, 9));
}

#[test]
fn an_original_is_shown_and_translated_as_that_speaker() {
    let mut listener = Listener::new();
    listener.receives(2, "b.1", "Good morning.", None, Seal::Silence);
    assert_eq!(listener.requests.len(), 1);
    assert_eq!(listener.requests[0].speaker.as_deref(), Some("peer 2"));
    assert!(listener.load.busy);
    listener.answers();
    assert!(!listener.load.busy);
    let piece = listener.pieces.last().expect("a caption");
    assert_eq!(piece.translation.as_deref(), Some("<Good morning.>"));
    let Voice::Known { speaker, color } = &piece.voice else {
        panic!("{:?} has no speaker", piece.voice);
    };
    assert_eq!((&*speaker.service, *color), (PEER_SHARING, Some(1)));
    let translated = [(vec![1], Arc::from("<Good morning.>"))];
    assert_eq!(listener.translated, translated);

    listener.receives(1, "a.1", "Hello.", None, Seal::Silence);
    let request = &listener.requests[0];
    assert_eq!(request.speaker.as_deref(), Some("peer 1"));
    assert_eq!(&*request.context[0].origin, "peer 2");
}

#[test]
fn joined_originals_are_answered_together() {
    let mut listener = Listener::new();
    listener.receives(1, "a.1", "I was", None, Seal::Silence);
    listener.answers();
    listener.receives(1, "a.1", "at home.", Some(300), Seal::Silence);
    listener.answers();
    let (originals, text) = listener.translated.last().expect("a translation");
    assert_eq!((&**originals, &**text), (&[1, 2][..], "<I was at home.>"));
}

#[test]
fn what_waits_is_forgotten_when_the_room_is_left() {
    let mut listener = Listener::new();
    listener.receives(1, "a.1", "The first.", None, Seal::Silence);
    listener.receives(2, "b.1", "The second.", None, Seal::Silence);
    listener.receives(1, "a.1", "The third.", None, Seal::Silence);
    let asked = listener.requests.len();
    assert!(listener.load.busy);
    listener.happens(Event::RoomLeft);
    assert!(!listener.load.busy);
    listener.answers();
    assert!(listener.requests.is_empty(), "{asked} were asked before");
    assert!(listener.translated.is_empty());
    let shown = |piece: &&Arc<Piece>| piece.translation.is_some();
    assert_eq!(listener.pieces.iter().filter(shown).count(), 0);

    listener.now = listener.now.after(10);
    listener.receives(1, "a.2", "The next room.", None, Seal::Silence);
    assert_eq!(listener.requests.len(), 1);
    assert!(listener.requests[0].context.is_empty());
}

#[test]
fn too_many_originals_are_told_until_none_waits() {
    let mut listener = Listener::new();
    let mut sent = 0;
    while !listener.load.full {
        sent += 1;
        assert!(sent <= 64, "nobody ever says that it is too much");
        listener.receives(1, "a.1", &format!("Sentence {sent}."), None, Seal::Silence);
    }
    assert_eq!(sent, 32 + listener.requests.len() as u64);
    let mut answered = listener.requests.len();
    while listener.load.busy {
        assert!(!listener.requests.is_empty(), "{answered} were answered");
        let waits = sent as usize > answered;
        assert_eq!(listener.load.full, waits, "{answered} of {sent}");
        listener.answers();
        answered += listener.requests.len();
    }
    assert_eq!(answered as u64, sent);
    assert_eq!(listener.translated.len() as u64, sent);
}

#[test]
fn game_audio_from_the_room_before_is_not_used() {
    let mut listener = Listener::new();
    listener.happens(Event::Direct(false));
    listener.begins(1);
    listener.happens(Event::RoomLeft);
    listener.now = listener.now.after(10);
    listener.hears(1, "Said in the room before.");
    assert!(listener.requests.is_empty());
    listener.begins(2);
    listener.hears(2, "Said in this room.");
    assert_eq!(listener.requests.len(), 1);
    assert_eq!(listener.requests[0].speaker, None);
}
