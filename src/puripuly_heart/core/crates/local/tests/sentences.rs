use std::time::Duration;

use puripuly_base::speech::{Block, Boundary, Position, SegmentId, SourceLanguage};
use puripuly_base::{Channel, Time};
use puripuly_local::Model;
use puripuly_local::desk::{Answer, Heard, JobId, Trouble};
use puripuly_local::seat::{Effect, End, Event, Seat, Task};
use puripuly_recognition::Order;

const LOUD: f32 = 0.1;
const QUIET: f32 = 0.001;

struct Talk {
    seat: Seat,
    channel: Channel,
    now: Time,
    at: u64,
    segment: u64,
}

#[derive(Clone, Copy)]
struct Kind {
    level: f32,
    likeness: f32,
    voiced: bool,
}

const SPEECH: Kind = Kind {
    level: LOUD,
    likeness: 0.9,
    voiced: true,
};
const SILENCE: Kind = Kind {
    level: QUIET,
    likeness: 0.01,
    voiced: false,
};

impl Talk {
    fn new(model: Model, channel: Channel, language: &str) -> Self {
        Self::of(model, channel, &SourceLanguage::Fixed(language.into()))
    }

    fn of(model: Model, channel: Channel, source: &SourceLanguage) -> Self {
        let mut talk = Self {
            seat: Seat::new(1, Task::new(model, channel, source)),
            channel,
            now: Time(1_000),
            at: 0,
            segment: 0,
        };
        talk.order(Order::Wanted { early: true });
        talk
    }

    fn order(&mut self, order: Order) -> Vec<Effect> {
        self.seat.on_event(self.now, Event::Order(order))
    }

    fn id(&self, number: u64) -> SegmentId {
        SegmentId {
            channel: self.channel,
            number,
        }
    }

    fn begin(&mut self) {
        self.segment += 1;
        let begin = Order::Begin {
            segment: self.id(self.segment),
            from: Position(self.at),
            ends_after_ms: 400,
        };
        assert_eq!(self.order(begin), []);
    }

    fn hear(&mut self, blocks: usize, kind: Kind) -> Vec<Effect> {
        (0..blocks)
            .flat_map(|_| {
                self.now = self.now.after(32);
                let sound = Order::Sound {
                    segment: Some(self.id(self.segment)),
                    block: Block {
                        at: Position(self.at),
                        heard: self.now,
                        samples: [kind.level; 512].into(),
                        likeness: kind.likeness,
                        voiced: kind.voiced,
                    },
                };
                self.at += 512;
                self.order(sound)
            })
            .collect()
    }

    fn end(&mut self, boundary: Boundary) -> Vec<Effect> {
        let end = Order::End {
            segment: self.id(self.segment),
            boundary,
            silence_ms: 416,
            length_ms: 0,
            expires: self.now.after(12_000),
        };
        self.order(end)
    }

    fn text(&mut self, job: JobId, text: &str, decode_ms: u64) -> Vec<Effect> {
        let heard = Heard {
            text: text.into(),
            language: None,
            took: Duration::ZERO,
        };
        let answer = Answer::Heard {
            heard,
            decode_ms,
            queue_ms: 0,
        };
        self.seat.on_event(self.now, Event::Answer(job, answer))
    }

    fn sentence(&mut self, text: &str) -> Vec<Effect> {
        self.begin();
        self.hear(20, SPEECH);
        let (job, _) = submitted(&self.hear(6, SILENCE), true).unwrap();
        self.text(job, text, 50);
        self.hear(7, SILENCE);
        self.end(Boundary::Silence)
    }
}

fn submitted(effects: &[Effect], early: bool) -> Option<(JobId, usize)> {
    let mut found = effects.iter().filter_map(|effect| match effect {
        Effect::Submit {
            job,
            sound,
            preview,
            ..
        } if *preview == early => Some((*job, sound.len())),
        _ => None,
    });
    let first = found.next();
    assert_eq!(found.next(), None);
    first
}

fn finals(effects: &[Effect]) -> Vec<(u64, String, Vec<u64>)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Closed {
                segment,
                end,
                joined,
            } => Some((
                segment.number,
                match end {
                    End::Final(transcript) => transcript.text.to_string(),
                    other => format!("{other:?}"),
                },
                joined.iter().map(|segment| segment.number).collect(),
            )),
            _ => None,
        })
        .collect()
}

fn guesses(effects: &[Effect]) -> Vec<(String, bool)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Guess {
                transcript, early, ..
            } => Some((transcript.text.to_string(), *early)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_sentence_followed_only_by_silence_is_recognized_once() {
    for model in [Model::CohereNano, Model::Kanaria, Model::CohereGpu] {
        let mut talk = Talk::new(model, Channel::Own, "ja");
        talk.begin();
        talk.hear(20, SPEECH);
        let (job, sound) = submitted(&talk.hear(6, SILENCE), true).unwrap();
        assert_eq!(sound, 26 * 512);
        let guess = talk.text(job, " はい、どうぞ。 ", 50);
        assert_eq!(guesses(&guess), [("はい、どうぞ。".to_owned(), true)]);
        assert!(talk.hear(7, SILENCE).is_empty());
        let end = talk.end(Boundary::Silence);
        assert_eq!(submitted(&end, false), None);
        assert_eq!(finals(&end), [(1, "はい、どうぞ。".to_owned(), vec![])]);
    }
}

#[test]
fn a_doubtful_early_text_is_never_final() {
    type Doubt = fn(&mut Talk) -> Vec<Effect>;
    let after = |talk: &mut Talk, speech: Kind, silence: [Kind; 2], text: &str| {
        talk.begin();
        talk.hear(20, speech);
        let (job, _) = submitted(&talk.hear(6, silence[0]), true).unwrap();
        talk.text(job, text, 50);
        talk.hear(3, silence[0]);
        talk.hear(1, silence[1]);
        talk.hear(3, silence[0]);
    };
    let doubts: [(&str, Doubt); 7] = [
        ("a hint of speech", |talk| {
            let hint = Kind {
                likeness: 0.07,
                ..SILENCE
            };
            talk.begin();
            talk.hear(20, SPEECH);
            let (job, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
            talk.text(job, "text", 50);
            talk.hear(6, SILENCE);
            talk.hear(1, hint);
            talk.end(Boundary::Silence)
        }),
        ("hardly any speech", |talk| {
            talk.begin();
            talk.hear(3, SPEECH);
            let unclear = Kind {
                likeness: 0.49,
                ..SPEECH
            };
            talk.hear(17, unclear);
            let (job, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
            talk.text(job, "text", 50);
            talk.hear(7, SILENCE);
            talk.end(Boundary::Silence)
        }),
        ("noise", |talk| {
            let noise = Kind {
                level: LOUD * 0.18,
                ..SILENCE
            };
            talk.begin();
            talk.hear(20, SPEECH);
            let (job, _) = submitted(&talk.hear(6, noise), true).unwrap();
            talk.text(job, "text", 50);
            talk.hear(7, noise);
            talk.end(Boundary::Silence)
        }),
        ("another end", |talk| {
            talk.begin();
            talk.hear(20, SPEECH);
            let (job, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
            talk.text(job, "text", 50);
            talk.end(Boundary::Pause)
        }),
        ("no words", |talk| talk.sentence("…。")),
        ("no text", |talk| talk.sentence("")),
        ("not ready", |talk| {
            talk.begin();
            talk.hear(20, SPEECH);
            talk.hear(13, SILENCE);
            talk.end(Boundary::Silence)
        }),
    ];
    for (name, doubt) in doubts {
        let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
        let end = doubt(&mut talk);
        assert_eq!(finals(&end), [], "{name}");
        assert!(submitted(&end, false).is_some(), "{name}");
        let withdrawn = end
            .iter()
            .any(|effect| matches!(effect, Effect::Withdraw(_)));
        assert_eq!(withdrawn, name == "not ready", "{name}");
    }
    let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
    after(&mut talk, SPEECH, [SILENCE, SILENCE], "text");
    assert_eq!(finals(&talk.end(Boundary::Silence)).len(), 1);
}

#[test]
fn an_early_text_is_taken_back_when_the_speaker_goes_on() {
    let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
    talk.begin();
    talk.hear(20, SPEECH);
    let (first, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
    talk.text(first, "I like pizza.", 50);
    let on = talk.hear(15, SPEECH);
    assert_eq!(guesses(&on), [(String::new(), true)]);
    assert_eq!(submitted(&talk.hear(6, SILENCE), true), None);
    talk.hear(1, SPEECH);
    assert!(submitted(&talk.hear(6, SILENCE), true).is_some());
    talk.hear(20, SPEECH);
    assert_eq!(submitted(&talk.hear(6, SILENCE), true), None);

    let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
    talk.begin();
    talk.hear(20, SPEECH);
    let (first, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
    let on = talk.hear(16, SPEECH);
    assert_eq!(on, [Effect::Withdraw(first)]);
    let (second, sound) = submitted(&talk.hear(6, SILENCE), true).unwrap();
    assert_eq!(sound, 48 * 512);
    talk.text(second, "I like pizza, but not today.", 50);
    talk.hear(7, SILENCE);
    let end = talk.end(Boundary::Silence);
    assert_eq!(
        finals(&end),
        [(1, "I like pizza, but not today.".to_owned(), vec![])]
    );
}

#[test]
fn the_sound_of_an_early_text_is_joined_with_the_next_sentence() {
    let mut talk = Talk::new(Model::Kanaria, Channel::Own, "ja");
    assert_eq!(finals(&talk.sentence("今日は")).len(), 1);
    talk.order(Order::Wanted { early: false });
    talk.begin();
    talk.hear(30, SPEECH);
    let (first, second) = (talk.id(1), talk.id(2));
    talk.order(Order::Join {
        segment: second,
        earlier: vec![first],
    });
    let (job, sound) = submitted(&talk.end(Boundary::Silence), false).unwrap();
    assert_eq!(sound, (33 + 30) * 512);
    let closed = talk.text(job, "今日はいい天気。", 50);
    assert_eq!(
        finals(&closed),
        [(2, "今日はいい天気。".to_owned(), vec![1])]
    );
}

#[test]
fn sound_is_said_to_be_sent_once_when_the_worker_has_it() {
    let sent = |effects: &[Effect]| {
        let sent = effects.iter().filter_map(|effect| match effect {
            Effect::Sent { segment, up_to } => Some((segment.number, up_to.0)),
            _ => None,
        });
        sent.collect::<Vec<_>>()
    };
    let mut talk = Talk::new(Model::Kanaria, Channel::Own, "ja");
    assert_eq!(sent(&talk.sentence("今日は")), [(1, 33 * 512)]);
    talk.order(Order::Wanted { early: false });
    talk.begin();
    talk.hear(30, SPEECH);
    let (first, second) = (talk.id(1), talk.id(2));
    talk.order(Order::Join {
        segment: second,
        earlier: vec![first],
    });
    let end = talk.end(Boundary::Silence);
    assert_eq!(sent(&end), []);
    let (job, _) = submitted(&end, false).unwrap();
    let started = talk.seat.on_event(talk.now, Event::Started(job));
    assert_eq!(sent(&started), [(2, 63 * 512)]);
    let (alone, _) = submitted(&talk.text(job, "。", 50), false).unwrap();
    let again = talk.seat.on_event(talk.now, Event::Started(alone));
    assert_eq!(sent(&again), []);
}

#[test]
fn a_joined_text_without_words_or_without_its_turn_is_recognized_alone() {
    for withdrawn in [false, true] {
        let mut talk = Talk::new(Model::Kanaria, Channel::Own, "ja");
        talk.sentence("今日は");
        talk.order(Order::Wanted { early: false });
        talk.begin();
        talk.hear(30, SPEECH);
        let (first, second) = (talk.id(1), talk.id(2));
        let join = |earlier| Order::Join {
            segment: second,
            earlier,
        };
        talk.order(join(vec![first]));
        let (job, _) = submitted(&talk.end(Boundary::Silence), false).unwrap();
        talk.begin();
        talk.hear(20, SPEECH);
        let (third, _) = submitted(&talk.end(Boundary::Silence), false).unwrap();
        let alone = if withdrawn {
            let effects = talk.order(join(vec![]));
            assert_eq!(effects[0], Effect::Withdraw(job));
            effects
        } else {
            talk.text(job, "。", 50)
        };
        let (own, sound) = submitted(&alone, false).unwrap();
        assert_eq!(sound, 30 * 512);
        assert_eq!(finals(&talk.text(third, "三", 50)), []);
        assert_eq!(
            finals(&talk.text(own, "二", 50)),
            [(2, "二".to_owned(), vec![]), (3, "三".to_owned(), vec![])]
        );
    }
}

#[test]
fn a_slow_processor_skips_early_recognition_until_it_is_fast_again() {
    let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
    let final_only = |talk: &mut Talk, decode_ms: u64| {
        talk.begin();
        talk.hear(20, SPEECH);
        let early = submitted(&talk.hear(6, SILENCE), true);
        talk.hear(7, SILENCE);
        let (job, _) = submitted(&talk.end(Boundary::Silence), false).unwrap();
        talk.text(job, "text", decode_ms);
        early.is_some()
    };
    assert!(final_only(&mut talk, 1_000));
    assert!(!final_only(&mut talk, 1_000));
    assert!(!final_only(&mut talk, 100));
    assert!(!final_only(&mut talk, 100));
    assert!(!final_only(&mut talk, 100));
    assert!(final_only(&mut talk, 100));

    let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
    talk.begin();
    talk.hear(20, SPEECH);
    let (job, _) = submitted(&talk.hear(6, SILENCE), true).unwrap();
    talk.text(job, "text", 900);
    talk.hear(7, SILENCE);
    talk.end(Boundary::Silence);
    talk.begin();
    talk.hear(20, SPEECH);
    assert_eq!(submitted(&talk.hear(6, SILENCE), true), None);
}

#[test]
fn the_other_voice_is_shown_at_five_seconds_but_never_becomes_final() {
    let mut talk = Talk::new(Model::CohereNano, Channel::Peer, "en");
    talk.begin();
    assert!(talk.hear(156, SPEECH).is_empty());
    let (job, sound) = submitted(&talk.hear(1, SPEECH), true).unwrap();
    assert_eq!(sound, 157 * 512);
    assert_eq!(
        guesses(&talk.text(job, "so far", 50)),
        [("so far".to_owned(), false)]
    );
    assert!(talk.hear(5, SPEECH).is_empty());
    talk.hear(4, SILENCE);
    let end = talk.end(Boundary::Silence);
    assert_eq!(finals(&end), []);
    assert!(submitted(&end, false).is_some());
}

#[test]
fn a_stop_by_hand_says_nothing_and_a_soft_stop_finishes_what_is_ended() {
    let start = || {
        let mut talk = Talk::new(Model::CohereNano, Channel::Own, "en");
        talk.begin();
        talk.hear(20, SPEECH);
        let (job, _) = submitted(&talk.end(Boundary::Silence), false).unwrap();
        talk.begin();
        talk.hear(20, SPEECH);
        (talk, job)
    };
    let (mut talk, job) = start();
    assert_eq!(talk.order(Order::Close), [Effect::Leave]);
    assert_eq!(talk.text(job, "late", 50), []);

    let (mut talk, job) = start();
    assert_eq!(talk.order(Order::Finish), []);
    let done = talk.text(job, "done", 50);
    assert_eq!(finals(&done), [(1, "done".to_owned(), vec![])]);
    assert_eq!(done.last(), Some(&Effect::Leave));

    let (mut talk, _) = start();
    let lost = Event::Evicted(Trouble::new("decode_failure"));
    let closed = finals(&talk.seat.on_event(talk.now, lost));
    assert_eq!(
        closed
            .iter()
            .map(|(number, ..)| *number)
            .collect::<Vec<_>>(),
        [1, 2]
    );
}

#[test]
fn a_language_is_detected_only_when_it_is_not_the_one_that_was_given() {
    let japanese = SourceLanguage::Fixed("ja".into());
    let unknown = SourceLanguage::Detected {
        expected: ["ja".into(), "en".into()].into(),
    };
    let text = "こんにちは。";
    for (channel, source, said, detected, runs) in [
        (Channel::Own, &japanese, None, None, None),
        (Channel::Own, &japanese, Some(" "), None, None),
        (Channel::Own, &japanese, Some("ja"), None, None),
        (Channel::Own, &japanese, Some("zh"), Some("zh"), None),
        (Channel::Peer, &japanese, Some("ja"), None, None),
        (Channel::Peer, &japanese, Some("zh"), Some("zh"), None),
        (Channel::Peer, &unknown, Some("ja"), Some("ja"), Some("ja")),
        (Channel::Peer, &unknown, None, None, None),
    ] {
        let mut talk = Talk::of(Model::QwenGpu, channel, source);
        talk.begin();
        talk.hear(20, SPEECH);
        let (job, _) = submitted(&talk.end(Boundary::Silence), false).unwrap();
        let heard = Heard {
            text: text.into(),
            language: said.map(Into::into),
            took: Duration::ZERO,
        };
        let answer = Answer::Heard {
            heard,
            decode_ms: 50,
            queue_ms: 0,
        };
        let effects = talk.seat.on_event(talk.now, Event::Answer(job, answer));
        let ended = effects.iter().find_map(|effect| match effect {
            Effect::Closed {
                end: End::Final(transcript),
                ..
            } => Some(transcript),
            _ => None,
        });
        let transcript = ended.unwrap();
        assert_eq!(
            transcript.detected.as_deref(),
            detected,
            "{channel:?} {said:?}"
        );
        let found = transcript.languages.iter();
        let found: Vec<_> = found
            .map(|run| (run.text.clone(), &*run.language))
            .collect();
        let expected = runs.map(|language| (0..text.len(), language));
        assert_eq!(found, Vec::from_iter(expected), "{channel:?} {said:?}");
    }
}
