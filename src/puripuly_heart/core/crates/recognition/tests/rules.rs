use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Heard, Interruption, LanguageRun, Outcome, Position, Recognized, Recognizer,
    SegmentId, SourceLanguage, SpeakerRun, SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_recognition::machine::{Choice, Effect, Event, Machine, SessionId, Stop};
use puripuly_recognition::{Manners, News, Order, Phase, Refusal, Speech, Terms};

const BLOCK: u64 = 512;

struct Desk {
    now: Time,
    machine: Machine,
    channel: Channel,
    position: u64,
    segments: u64,
    opened: Vec<(u64, u64)>,
    orders: Vec<(u64, Order)>,
    said: Vec<Recognized>,
    left: Vec<(u64, bool)>,
}

fn choice(number: u64, terms: Terms) -> Event {
    Event::Choose(Arc::new(Choice {
        number,
        recognizer: Arc::new(Recognizer {
            provider: format!("service-{number}").into(),
            revision: number,
            source: SourceLanguage::Fixed("ko".into()),
        }),
        terms,
    }))
}

fn overlapping() -> Terms {
    Terms {
        overlapping: true,
        ..Terms::default()
    }
}

fn continuous() -> Manners {
    Manners {
        continuous: true,
        ..Manners::default()
    }
}

fn words(text: &str) -> Transcript {
    Transcript {
        text: text.into(),
        ..Transcript::default()
    }
}

fn refusal(again: bool, rest: Option<Duration>) -> News {
    News::Lost(Refusal {
        failure: Failure::new("test", "receive", "stt.gone", FailureCategory::Connectivity),
        again,
        rest,
    })
}

fn code(outcome: &Outcome) -> &str {
    match outcome {
        Outcome::Final(transcript) => &transcript.text,
        Outcome::Partial(_, failure) | Outcome::Failed(failure) => &failure.code,
        Outcome::Empty => "empty",
        Outcome::Suppressed => "suppressed",
        Outcome::Expired => "expired",
        Outcome::Cancelled => "cancelled",
        Outcome::Streamed => "streamed",
    }
}

impl Desk {
    fn new(channel: Channel, terms: Terms) -> Self {
        let mut desk = Self {
            now: Time(1_000),
            machine: Machine::new(channel),
            channel,
            position: 0,
            segments: 0,
            opened: Vec::new(),
            orders: Vec::new(),
            said: Vec::new(),
            left: Vec::new(),
        };
        desk.send(choice(1, terms));
        desk.send(Event::Start);
        desk
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Open(session, choice) => self.opened.push((session.0, choice.number)),
                Effect::Order(session, order) => self.orders.push((session.0, order)),
                Effect::Say(recognized) => self.said.push(recognized),
                Effect::Left { choice, returning } => self.left.push((choice.number, returning)),
                Effect::Note(_) => {}
            }
        }
    }

    fn news(&mut self, session: u64, news: News) {
        self.send(Event::News(SessionId(session), Box::new(news)));
    }

    fn kept(&self) -> &str {
        match self.said.last() {
            Some(Recognized::Closed {
                outcome: Outcome::Partial(transcript, _),
                ..
            }) => &transcript.text,
            said => panic!("the words were not kept: {said:?}"),
        }
    }

    fn wait(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.machine.next_wake().filter(|wake| *wake <= until) {
            assert!(wake > self.now, "a wake-up that never ends");
            self.now = wake;
            self.send(Event::Tick);
        }
        self.now = until;
    }

    fn block(&mut self, voiced: bool) -> Block {
        let at = Position(self.position);
        self.position += BLOCK;
        Block {
            at,
            heard: self.now,
            samples: vec![0.0; BLOCK as usize].into(),
            likeness: 1.0,
            voiced,
        }
    }

    fn quiet(&mut self) -> Block {
        let block = self.block(false);
        self.send(Event::Heard(Heard::Sound {
            segment: None,
            block: block.clone(),
        }));
        block
    }

    fn begin(&mut self) -> SegmentId {
        let lead = vec![self.quiet(), self.quiet()];
        self.segments += 1;
        let segment = SegmentId {
            channel: self.channel,
            number: self.segments,
        };
        self.send(Event::Heard(Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 700,
            from: lead[1].at,
            lead,
        }));
        segment
    }

    fn sound(&mut self, segment: SegmentId, blocks: usize) {
        for _ in 0..blocks {
            let block = self.block(true);
            self.send(Event::Heard(Heard::Sound {
                segment: Some(segment),
                block,
            }));
        }
    }

    fn end(&mut self, segment: SegmentId, boundary: Boundary) {
        self.send(Event::Heard(Heard::Ended {
            segment,
            boundary,
            silence_ms: 700,
            unfinished: false,
            at: self.now,
        }));
    }

    fn say(&mut self, blocks: usize) -> SegmentId {
        let segment = self.begin();
        self.sound(segment, blocks);
        self.end(segment, Boundary::Silence);
        segment
    }

    fn answer(&mut self, session: u64, segment: SegmentId, outcome: Outcome) {
        self.news(
            session,
            News::Closed {
                speech: Speech::Segment(segment),
                outcome,
                joined: Vec::new(),
            },
        );
    }

    fn sent(&mut self, session: u64, segment: Option<SegmentId>) {
        let up_to = Position(self.position);
        self.news(session, News::Sent { segment, up_to });
    }

    fn guess(&mut self, session: u64, speech: Speech, text: &str, settled: usize) {
        self.news(
            session,
            News::Guess {
                speech,
                transcript: words(text),
                settled,
                early: false,
            },
        );
    }

    fn closed(&self) -> Vec<(u64, String)> {
        self.said
            .iter()
            .filter_map(|said| match said {
                Recognized::Closed {
                    speech: SpeechId::Segment(segment),
                    outcome,
                    ..
                } => Some((segment.number, code(outcome).to_owned())),
                _ => None,
            })
            .collect()
    }

    fn positions(&self, session: u64) -> Vec<u64> {
        self.orders
            .iter()
            .filter_map(|(to, order)| match order {
                Order::Sound { block, .. } if *to == session => Some(block.at.0 / BLOCK),
                _ => None,
            })
            .collect()
    }

    fn count(&self, session: u64, wanted: &Order) -> usize {
        self.orders
            .iter()
            .filter(|(to, order)| *to == session && order == wanted)
            .count()
    }

    fn revision_and_phase(&self) -> (Option<u64>, Phase) {
        let status = self.machine.status();
        (
            status.recognizer.map(|recognizer| recognizer.revision),
            status.phase,
        )
    }

    fn phase(&self) -> Phase {
        self.machine.status().phase
    }
}

fn closed(entries: &[(u64, &str)]) -> Vec<(u64, String)> {
    entries
        .iter()
        .map(|(number, code)| (*number, (*code).to_owned()))
        .collect()
}

#[test]
fn an_outage_fails_what_waits_and_the_next_sentence_tries_again() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let exhausted = "stt.provider_recovery_exhausted";
    for series in 0..2 {
        let before = desk.opened.len();
        let segment = desk.begin();
        desk.wait(1_600);
        for (attempt, pause) in [(1, 800), (2, 1_600), (3, 1_600)] {
            let session = (before + attempt) as u64;
            assert_eq!(desk.opened.len(), before + attempt);
            desk.news(session, refusal(true, None));
            desk.news(session, News::Released);
            assert_eq!(&*desk.machine.status().failure.unwrap().code, "stt.gone");
            desk.wait(pause - 1);
            assert_eq!(desk.opened.len(), before + attempt);
            desk.wait(1);
        }
        assert_eq!(desk.phase(), Phase::Idle);
        desk.end(segment, Boundary::Silence);
        assert_eq!(desk.closed().len(), series + 1);
        assert_eq!(desk.closed()[series].1, exhausted);
        desk.wait(100_000);
        assert_eq!(desk.opened.len(), before + 3);
    }
    let segment = desk.say(3);
    assert_eq!(desk.phase(), Phase::Reconnecting);
    desk.news(7, News::Ready(Manners::default()));
    let status = desk.machine.status();
    assert_eq!((status.phase, status.failure), (Phase::Ready, None));
    desk.answer(7, segment, Outcome::Final(words("back")));
    assert_eq!(desk.closed()[2].1, "back");
}

#[test]
fn a_sentence_right_after_an_outage_waits_for_the_pause() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    desk.say(1);
    for session in 1..=3 {
        desk.wait(1_600);
        desk.news(session, refusal(true, None));
        desk.news(session, News::Released);
    }
    assert_eq!(desk.closed().len(), 1);
    desk.say(1);
    assert_eq!((desk.closed().len(), desk.opened.len()), (1, 3));
    desk.wait(1_600);
    assert_eq!((desk.closed().len(), desk.opened.len()), (1, 4));
}

#[test]
fn a_service_that_opens_at_the_start_ends_the_channel_only_if_it_never_was_ready() {
    let terms = Terms {
        opens_at_start: true,
        ..Terms::default()
    };
    for (was_ready, phase) in [(false, Phase::Failed), (true, Phase::Idle)] {
        let mut desk = Desk::new(Channel::Own, terms);
        if was_ready {
            desk.news(1, News::Ready(Manners::default()));
        }
        for session in 1..=3 {
            desk.wait(1_600);
            desk.news(session, refusal(true, None));
            desk.news(session, News::Released);
        }
        desk.wait(100_000);
        assert_eq!((desk.phase(), desk.opened.len()), (phase, 3));
        desk.say(1);
        assert_eq!(desk.opened.len(), if was_ready { 4 } else { 3 });
    }
}

#[test]
fn a_failure_that_cannot_pass_is_not_tried_again() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    desk.say(1);
    desk.news(1, refusal(false, None));
    assert_eq!(desk.phase(), Phase::Failed);
    desk.news(1, News::Released);
    desk.wait(100_000);
    assert_eq!(desk.opened.len(), 1);
}

#[test]
fn a_service_may_rest_before_the_next_round() {
    let mut desk = Desk::new(Channel::Peer, Terms::default());
    let segment = desk.begin();
    let rest = Some(Duration::from_secs(30));
    for session in 1..=3 {
        desk.news(session, refusal(true, rest));
        desk.news(session, News::Released);
        desk.wait(1_600);
    }
    assert!(matches!(desk.phase(), Phase::Resting { .. }));
    desk.end(segment, Boundary::Silence);
    desk.say(1);
    assert_eq!(desk.closed().len(), 2);
    desk.wait(30_000);
    desk.say(1);
    assert_eq!(desk.opened.len(), 4);
    assert_eq!(desk.machine.status().attempts, 0);
    desk.news(4, News::Ready(Manners::default()));
    assert_eq!(desk.machine.status().failure, None);
}

#[test]
fn nothing_rests_after_a_stop() {
    for stop in [Stop::Now, Stop::WhenFinished] {
        let mut desk = Desk::new(Channel::Peer, Terms::default());
        desk.say(1);
        for session in 1..=3 {
            desk.wait(1_600);
            desk.news(session, refusal(true, Some(Duration::from_secs(30))));
            desk.news(session, News::Released);
        }
        assert!(matches!(desk.phase(), Phase::Resting { .. }));
        desk.send(Event::Stop(stop));
        let status = desk.machine.status();
        assert_eq!((status.phase, status.failure), (Phase::Off, None));
        assert_eq!(desk.machine.next_wake(), None);
        desk.send(Event::Start);
        desk.say(1);
        assert_eq!(desk.opened.len(), 4);
    }
}

#[test]
fn the_unsent_sound_of_a_lost_session_goes_to_the_next_one() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let first = desk.say(3);
    let second = desk.say(3);
    desk.news(
        1,
        News::Ready(Manners {
            at_once: 2,
            ..Manners::default()
        }),
    );
    desk.guess(1, Speech::Segment(first), "settled open", 7);
    desk.sent(1, Some(first));
    desk.news(1, refusal(true, None));
    desk.news(1, News::Released);
    assert_eq!(desk.closed(), closed(&[(1, "stt.gone")]));
    assert_eq!(desk.kept(), "settled");
    desk.wait(800);
    desk.news(2, News::Ready(Manners::default()));
    assert_eq!(desk.positions(2), [5, 6, 7, 8, 9]);
    desk.answer(2, second, Outcome::Final(words("second")));
    assert_eq!(desk.closed()[1], (2, "second".to_owned()));
    assert_eq!(desk.machine.status().attempts, 0);
}

#[test]
fn a_late_result_fails_its_segment_and_not_the_channel() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let segment = desk.say(3);
    desk.news(1, News::Ready(Manners::default()));
    desk.sent(1, Some(segment));
    desk.guess(1, Speech::Segment(segment), " all of it ", 0);
    desk.wait(11_999);
    assert!(desk.closed().is_empty());
    desk.wait(1);
    assert_eq!(desk.closed(), closed(&[(1, "stt.provider_final_timeout")]));
    assert_eq!(desk.kept(), "all of it");
    assert_eq!(desk.count(1, &Order::Close), 1);
    assert_eq!(
        (desk.phase(), desk.machine.status().attempts),
        (Phase::Idle, 0)
    );
    desk.answer(1, segment, Outcome::Final(words("too late")));
    desk.say(3);
    assert_eq!(desk.opened.len(), 1);
    desk.news(1, News::Released);
    assert_eq!(desk.opened.len(), 2);
    assert_eq!(desk.closed().len(), 1);
}

#[test]
fn a_session_that_is_never_ready_counts_as_an_attempt() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    desk.begin();
    desk.wait(29_999);
    assert_eq!(desk.phase(), Phase::Connecting);
    desk.wait(1);
    assert_eq!(desk.count(1, &Order::Close), 1);
    assert_eq!(desk.phase(), Phase::Reconnecting);
    desk.wait(10_000);
    assert_eq!(desk.opened.len(), 1);
    desk.news(1, News::Released);
    assert_eq!(desk.opened.len(), 2);
}

#[test]
fn finished_segments_wait_for_twelve_seconds() {
    for (channel, outcome) in [(Channel::Own, "expired"), (Channel::Peer, "expired")] {
        let mut desk = Desk::new(channel, Terms::default());
        desk.say(3);
        desk.wait(11_999);
        assert!(desk.closed().is_empty());
        desk.wait(1);
        assert_eq!(desk.closed(), closed(&[(1, outcome)]));
        desk.news(1, News::Ready(Manners::default()));
        assert!(desk.positions(1).is_empty());
    }
}

#[test]
fn at_most_eight_finished_segments_wait() {
    let overload = "stt.recognition_admission_overload";
    for (channel, outcome) in [(Channel::Own, overload), (Channel::Peer, "expired")] {
        let mut desk = Desk::new(channel, Terms::default());
        for _ in 0..8 {
            desk.say(1);
        }
        assert!(desk.closed().is_empty());
        desk.say(1);
        assert_eq!(desk.closed(), closed(&[(1, outcome)]));
    }
}

#[test]
fn at_most_three_minutes_of_sound_are_held() {
    let mut desk = Desk::new(Channel::Peer, Terms::default());
    desk.say(100);
    let open = desk.begin();
    desk.sound(open, 5_625 - 2 - 102);
    assert!(desk.closed().is_empty());
    desk.sound(open, 1);
    assert_eq!(desk.closed(), closed(&[(1, "expired")]));
    desk.sound(open, 102);
    desk.end(open, Boundary::Silence);
    assert_eq!(desk.closed()[1], (2, "stt.buffer_exhausted".to_owned()));
}

#[test]
fn a_session_closes_after_a_minute_without_work_but_not_while_a_result_is_due() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let segment = desk.say(3);
    desk.news(
        1,
        News::Ready(Manners {
            final_within: Duration::from_secs(100),
            ..Manners::default()
        }),
    );
    desk.sent(1, Some(segment));
    desk.wait(90_000);
    assert_eq!(desk.count(1, &Order::Finish), 0);
    desk.answer(1, segment, Outcome::Empty);
    desk.wait(59_999);
    assert_eq!(desk.count(1, &Order::Finish), 0);
    desk.wait(1);
    assert_eq!(desk.count(1, &Order::Finish), 1);
    desk.news(1, News::Released);
    assert_eq!((desk.phase(), desk.opened.len()), (Phase::Idle, 1));
    desk.begin();
    assert_eq!(desk.opened.len(), 2);
}

#[test]
fn a_continuous_service_keeps_hearing_while_it_is_replaced() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.sound(first, 2);
    desk.sent(1, None);
    desk.news(1, News::Retiring);
    desk.sound(first, 2);
    assert_eq!(desk.opened.len(), 1);
    desk.end(first, Boundary::Silence);
    assert_eq!(desk.count(1, &Order::Finish), 1);
    desk.quiet();
    assert_eq!(desk.opened.len(), 2);
    desk.news(2, News::Ready(continuous()));
    assert!(desk.positions(2).is_empty());
    assert_eq!(desk.positions(1), [0, 1, 2, 3, 4, 5]);
    desk.news(
        1,
        News::Sent {
            segment: None,
            up_to: Position(5 * BLOCK),
        },
    );
    desk.news(1, News::Released);
    assert_eq!(desk.positions(2), [5, 6]);
    assert!(desk.closed().is_empty());
    desk.sent(2, None);
    assert_eq!(desk.closed(), closed(&[(1, "streamed")]));
}

#[test]
fn an_hour_long_session_is_replaced_in_a_pause() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    let last_quiet_minutes = 59 * 60_000 - 19_000;
    for _ in 0..last_quiet_minutes / 50_000 {
        desk.wait(50_000);
        desk.sound(first, 1);
        desk.sent(1, None);
    }
    desk.wait(last_quiet_minutes % 50_000);
    desk.sound(first, 1);
    assert_eq!(desk.count(1, &Order::Finish), 0);
    desk.end(first, Boundary::Silence);
    assert_eq!(desk.count(1, &Order::Finish), 1);
}

#[test]
fn units_arrive_while_their_segment_is_open() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.sound(first, 2);
    desk.guess(1, Speech::Unit(1), "one", 0);
    desk.guess(1, Speech::Unit(2), "two", 0);
    let guesses = |desk: &Desk| {
        desk.said
            .iter()
            .filter_map(|said| match said {
                Recognized::Guess { transcript, .. } => Some(transcript.text.to_string()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(guesses(&desk), ["one"]);
    desk.news(
        1,
        News::Closed {
            speech: Speech::Unit(1),
            outcome: Outcome::Final(words("one")),
            joined: Vec::new(),
        },
    );
    assert_eq!(guesses(&desk), ["one", "two"]);
}

#[test]
fn a_segment_loses_its_outer_space_and_a_unit_keeps_it() {
    let language = |text, language: &str| LanguageRun {
        text,
        language: language.into(),
    };
    let speaker = |text, overlaps| SpeakerRun {
        text,
        speaker: None,
        spoken_ms: None,
        overlaps,
    };
    let heard = Transcript {
        text: "  Hello, \u{b2c8}\u{b2e4}. ".into(),
        languages: [language(0..9, "en"), language(9..17, "ko")].into(),
        speakers: [
            speaker(0..1, true),
            speaker(1..9, false),
            speaker(9..17, true),
        ]
        .into(),
        detected: Some("en".into()),
    };
    let trimmed = Transcript {
        text: "Hello, \u{b2c8}\u{b2e4}.".into(),
        languages: [language(0..7, "en"), language(7..14, "ko")].into(),
        speakers: [speaker(0..7, false), speaker(7..14, true)].into(),
        detected: Some("en".into()),
    };
    let failure = Failure::new("test", "seal", "stt.late", FailureCategory::Unknown);
    let told = |speech: fn(SegmentId) -> Speech, manners: Manners, outcome: Outcome| {
        let mut desk = Desk::new(Channel::Peer, Terms::default());
        let segment = desk.say(3);
        desk.news(1, News::Ready(manners));
        desk.sent(1, Some(segment));
        desk.news(
            1,
            News::Closed {
                speech: speech(segment),
                outcome,
                joined: Vec::new(),
            },
        );
        desk.news(
            1,
            News::Closed {
                speech: Speech::Segment(segment),
                outcome: Outcome::Streamed,
                joined: Vec::new(),
            },
        );
        desk.said
            .into_iter()
            .find_map(|said| match said {
                Recognized::Closed { outcome, .. } if outcome != Outcome::Streamed => Some(outcome),
                _ => None,
            })
            .unwrap()
    };
    let segment = |outcome| told(Speech::Segment, Manners::default(), outcome);
    assert_eq!(
        segment(Outcome::Final(heard.clone())),
        Outcome::Final(trimmed.clone())
    );
    assert_eq!(
        segment(Outcome::Partial(heard, failure.clone())),
        Outcome::Partial(trimmed, failure.clone())
    );
    assert_eq!(
        segment(Outcome::Partial(words(" \n"), failure.clone())),
        Outcome::Failed(failure)
    );
    let unit = Outcome::Final(words(" and then we "));
    assert_eq!(told(|_| Speech::Unit(1), continuous(), unit.clone()), unit);
}

#[test]
fn another_member_does_not_hear_the_same_sound_again() {
    let member = |name: &str| Manners {
        member: Some(name.into()),
        ..Manners::default()
    };
    for (next, expected) in [("b", vec![5]), ("a", vec![3, 4, 5])] {
        let mut desk = Desk::new(Channel::Own, Terms::default());
        let first = desk.begin();
        desk.news(1, News::Ready(member("a")));
        desk.sound(first, 3);
        desk.sent(1, Some(first));
        desk.end(first, Boundary::Deadline);
        desk.news(1, refusal(true, None));
        desk.news(1, News::Released);
        let overlap = [3, 4].map(|at| Block {
            at: Position(at * BLOCK),
            heard: desk.now,
            samples: vec![0.0; BLOCK as usize].into(),
            likeness: 1.0,
            voiced: true,
        });
        let second = SegmentId { number: 2, ..first };
        desk.send(Event::Heard(Heard::Began {
            segment: second,
            onset: false,
            ends_after_ms: 700,
            from: Position(5 * BLOCK),
            lead: overlap.into(),
        }));
        desk.sound(second, 1);
        desk.wait(800);
        desk.news(2, News::Ready(member(next)));
        assert_eq!(desk.positions(2), expected);
    }
}

#[test]
fn a_segment_is_joined_while_its_turn_is_held() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let first = desk.say(3);
    desk.news(1, News::Ready(Manners::default()));
    desk.answer(1, first, Outcome::Final(words("one")));
    desk.send(Event::Holding(vec![first]));
    let second = desk.say(3);
    let join = |earlier| Order::Join {
        segment: second,
        earlier,
    };
    let at = desk.orders.len() - 2;
    assert_eq!(desk.orders[at], (1, join(vec![first])));
    assert!(matches!(desk.orders[at + 1].1, Order::End { .. }));
    desk.send(Event::Holding(vec![first, second]));
    assert_eq!(desk.count(1, &join(vec![])), 0);
    desk.send(Event::Holding(vec![]));
    assert_eq!(desk.count(1, &join(vec![])), 1);
}

#[test]
fn a_segment_in_which_the_sound_broke_off_is_cancelled_alone() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let first = desk.say(3);
    desk.news(
        1,
        News::Ready(Manners {
            at_once: 2,
            ..Manners::default()
        }),
    );
    let second = desk.begin();
    desk.sound(second, 3);
    desk.end(second, Boundary::Interrupted);
    desk.send(Event::Heard(Heard::Interrupted(Interruption::Lost {
        samples: None,
    })));
    assert!(desk.closed().is_empty());
    let third = desk.say(3);
    desk.answer(1, first, Outcome::Final(words("one")));
    assert_eq!(desk.closed(), closed(&[(1, "one"), (2, "cancelled")]));
    assert_eq!(desk.count(1, &Order::Close), 1);
    desk.news(1, News::Released);
    desk.news(2, News::Ready(Manners::default()));
    desk.answer(2, third, Outcome::Final(words("three")));
    assert_eq!(desk.closed()[2], (3, "three".to_owned()));
}

#[test]
fn a_continuous_service_starts_anew_when_the_sound_breaks_off_in_a_segment() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.sound(first, 2);
    desk.sent(1, None);
    desk.guess(1, Speech::Unit(1), "half a", 0);
    desk.end(first, Boundary::Interrupted);
    assert_eq!(desk.count(1, &Order::Close), 1);
    assert_eq!(desk.closed(), closed(&[(1, "cancelled")]));
    assert!(desk.said.iter().any(|said| matches!(
        said,
        Recognized::Closed {
            speech: SpeechId::Unit { .. },
            outcome: Outcome::Cancelled,
            ..
        }
    )));
}

#[test]
fn a_changed_service_takes_the_next_segment() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let first = desk.begin();
    desk.news(1, News::Ready(Manners::default()));
    desk.send(choice(2, Terms::default()));
    desk.sound(first, 3);
    desk.end(first, Boundary::Silence);
    let second = desk.say(3);
    assert_eq!(desk.positions(1), [0, 1, 2, 3, 4]);
    assert_eq!(desk.opened, [(1, 1)]);
    desk.answer(1, first, Outcome::Final(words("one")));
    assert_eq!(desk.count(1, &Order::Finish), 1);
    assert_eq!((desk.opened.len(), desk.left.len()), (1, 0));
    desk.news(1, News::Released);
    assert_eq!(desk.opened, [(1, 1), (2, 2)]);
    assert_eq!(desk.left, [(1, false)]);
    let providers: Vec<_> = desk
        .said
        .iter()
        .filter_map(|said| match said {
            Recognized::Began { recognizer, .. } => Some(recognizer.revision),
            _ => None,
        })
        .collect();
    assert_eq!(providers, [1, 2]);
    desk.news(2, News::Ready(Manners::default()));
    desk.answer(2, second, Outcome::Final(words("two")));
    assert_eq!(desk.closed(), closed(&[(1, "one"), (2, "two")]));
}

#[test]
fn a_continuous_service_hears_an_open_segment_to_its_end_before_it_is_changed() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.send(choice(2, overlapping()));
    desk.sound(first, 2);
    desk.sent(1, None);
    desk.sound(first, 1);
    desk.end(first, Boundary::Silence);
    assert_eq!(desk.positions(1), [0, 1, 2, 3, 4]);
    assert_eq!(desk.count(1, &Order::Finish), 1);
    desk.quiet();
    assert_eq!(desk.opened, [(1, 1)]);
    desk.begin();
    assert_eq!(desk.opened, [(1, 1), (2, 2)]);
}

#[test]
fn a_continuous_service_does_not_hear_the_zeros_of_a_mute() {
    let mut desk = Desk::new(Channel::Own, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.send(Event::Heard(Heard::Interrupted(Interruption::Muted)));
    desk.sound(first, 2);
    desk.sent(1, None);
    assert_eq!(desk.positions(1), [0, 1]);
    desk.end(first, Boundary::Silence);
    assert_eq!(desk.closed(), closed(&[(1, "streamed")]));
    assert_eq!(desk.count(1, &Order::Interrupted(Interruption::Muted)), 1);
    let mut heard = desk.block(true);
    heard.samples = vec![0.1; BLOCK as usize].into();
    desk.send(Event::Heard(Heard::Sound {
        segment: None,
        block: heard,
    }));
    desk.quiet();
    assert_eq!(desk.positions(1), [0, 1, 4, 5]);
}

#[test]
fn the_old_service_is_never_reported_as_the_new_one_being_ready() {
    assert_eq!(Machine::new(Channel::Own).status().recognizer, None);
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let first = desk.begin();
    desk.news(1, News::Ready(Manners::default()));
    desk.send(choice(2, Terms::default()));
    assert_eq!(desk.revision_and_phase(), (Some(1), Phase::Ready));
    desk.end(first, Boundary::Silence);
    assert_eq!(desk.revision_and_phase(), (Some(2), Phase::Idle));
    desk.say(1);
    assert_eq!(desk.revision_and_phase(), (Some(2), Phase::Connecting));
    desk.answer(1, first, Outcome::Final(words("one")));
    desk.news(1, News::Released);
    assert_eq!(desk.revision_and_phase(), (Some(2), Phase::Connecting));
    desk.news(2, News::Ready(Manners::default()));
    assert_eq!(desk.revision_and_phase(), (Some(2), Phase::Ready));
}

#[test]
fn a_second_run_is_heard_from_its_first_block() {
    let member = |name: &str| Manners {
        member: Some(name.into()),
        ..Manners::default()
    };
    for (first, next, changes) in [
        (continuous(), continuous(), false),
        (continuous(), continuous(), true),
        (continuous(), Manners::default(), true),
        (member("a"), member("a"), false),
        (member("a"), member("b"), false),
        (member("a"), Manners::default(), true),
    ] {
        let mut desk = Desk::new(Channel::Own, Terms::default());
        let segment = desk.begin();
        desk.news(1, News::Ready(first.clone()));
        desk.sound(segment, 3);
        desk.end(segment, Boundary::Silence);
        desk.sent(1, (!first.continuous).then_some(segment));
        desk.send(Event::Stop(Stop::Now));
        desk.news(1, News::Released);
        if changes {
            desk.send(choice(2, Terms::default()));
        }
        desk.send(Event::Start);
        let from = desk.position / BLOCK;
        let segment = desk.begin();
        desk.news(2, News::Ready(next));
        desk.sound(segment, 1);
        assert_eq!(desk.positions(2), [from, from + 1, from + 2]);
    }
}

#[test]
#[should_panic(expected = "positions only rise")]
fn positions_that_start_again_are_a_mistake_of_the_caller() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    desk.say(1);
    desk.send(Event::Stop(Stop::Now));
    desk.send(Event::Start);
    desk.position = 0;
    desk.say(1);
}

#[test]
fn an_expired_segment_is_not_heard_by_the_next_session() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.sent(1, None);
    desk.news(1, refusal(true, None));
    desk.news(1, News::Released);
    desk.sound(first, 2);
    desk.end(first, Boundary::Silence);
    desk.wait(8_000);
    desk.say(1);
    desk.wait(4_000);
    assert_eq!(desk.closed(), closed(&[(1, "expired")]));
    desk.news(2, News::Ready(continuous()));
    assert_eq!(desk.positions(2), [4, 5, 6]);
    desk.sent(2, None);
    assert_eq!(desk.closed(), closed(&[(1, "expired"), (2, "streamed")]));
}

#[test]
fn units_of_two_sessions_have_different_names() {
    let mut desk = Desk::new(Channel::Peer, overlapping());
    for session in 1..=2 {
        desk.begin();
        desk.news(session, News::Ready(continuous()));
        desk.news(
            session,
            News::Closed {
                speech: Speech::Unit(1),
                outcome: Outcome::Final(words("one")),
                joined: Vec::new(),
            },
        );
        desk.news(session, refusal(true, None));
        desk.news(session, News::Released);
        desk.wait(1_600);
    }
    let units: Vec<_> = desk
        .said
        .iter()
        .filter_map(|said| match said {
            Recognized::Closed {
                speech: unit @ SpeechId::Unit { .. },
                ..
            } => Some(*unit),
            _ => None,
        })
        .collect();
    assert_eq!(units.len(), 2);
    assert_ne!(units[0], units[1]);
}

#[test]
fn a_session_that_is_never_released_is_reported_and_holds_nothing_up() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    let segment = desk.say(1);
    desk.news(1, News::Ready(Manners::default()));
    desk.answer(1, segment, Outcome::Final(words("one")));
    desk.send(choice(2, Terms::default()));
    assert_eq!(desk.count(1, &Order::Finish), 1);
    desk.wait(41_999);
    assert_eq!(desk.count(1, &Order::Close), 0);
    desk.wait(1);
    assert_eq!(desk.count(1, &Order::Close), 1);
    desk.wait(20_000);
    desk.say(1);
    assert_eq!(desk.phase(), Phase::Connecting);
    desk.wait(9_999);
    assert_eq!(desk.closed().len(), 1);
    desk.wait(1);
    let status = desk.machine.status();
    assert_eq!(
        &*status.failure.unwrap().code,
        "stt.provider_resource_quarantined"
    );
    let failed = "stt.provider_recovery_exhausted";
    assert_eq!(desk.closed()[1], (2, failed.to_owned()));
    desk.say(1);
    assert_eq!(desk.closed()[2], (3, failed.to_owned()));
    assert_eq!(desk.opened, [(1, 1)]);

    desk.send(Event::Stop(Stop::Now));
    assert_eq!((desk.phase(), desk.machine.next_wake()), (Phase::Off, None));
    desk.send(Event::Start);
    desk.news(1, News::Released);
    desk.say(1);
    desk.news(2, News::Ready(Manners::default()));
    let status = desk.machine.status();
    assert_eq!((status.phase, status.failure), (Phase::Ready, None));
}

#[test]
fn an_unreleased_session_shows_before_anyone_speaks_if_the_next_opens_at_the_start() {
    let terms = Terms {
        opens_at_start: true,
        ..Terms::default()
    };
    let mut desk = Desk::new(Channel::Own, terms);
    desk.news(1, refusal(true, None));
    assert_eq!(desk.machine.status().attempts, 1);
    desk.send(choice(2, terms));
    desk.wait(29_999);
    assert_eq!(desk.machine.status().failure, None);
    desk.wait(1);
    let status = desk.machine.status();
    assert_eq!(status.phase, Phase::Reconnecting);
    assert_eq!(
        &*status.failure.unwrap().code,
        "stt.provider_resource_quarantined"
    );
    desk.news(1, News::Released);
    assert_eq!(desk.opened, [(1, 1), (2, 2)]);
}

#[test]
fn a_stop_by_hand_ends_work_and_other_stops_let_it_through() {
    for (stop, results, returning) in [
        (Stop::Now, [(1, "cancelled"), (2, "cancelled")], false),
        (Stop::WhenFinished, [(1, "one"), (2, "two")], true),
    ] {
        let mut desk = Desk::new(Channel::Own, Terms::default());
        let first = desk.say(3);
        let second = desk.say(3);
        desk.news(1, News::Ready(Manners::default()));
        desk.send(Event::Stop(stop));
        assert_eq!(desk.phase(), Phase::Stopping);
        desk.answer(1, first, Outcome::Final(words("one")));
        desk.answer(1, second, Outcome::Final(words("two")));
        assert_eq!(desk.closed(), closed(&results));
        assert!(desk.left.is_empty());
        desk.news(1, News::Released);
        assert_eq!(desk.left, [(1, returning)]);
        assert_eq!((desk.phase(), desk.opened.len()), (Phase::Off, 1));
    }
}

#[test]
fn a_service_may_open_before_anyone_speaks() {
    let terms = Terms {
        opens_at_start: true,
        ready_within: None,
        ..Terms::default()
    };
    let mut desk = Desk::new(Channel::Own, terms);
    assert_eq!(desk.opened, [(1, 1)]);
    desk.wait(200_000);
    assert_eq!(desk.phase(), Phase::Connecting);
    desk.news(
        1,
        News::Ready(Manners {
            closes_when_idle: None,
            ..Manners::default()
        }),
    );
    desk.wait(200_000);
    assert_eq!((desk.phase(), desk.opened.len()), (Phase::Ready, 1));
}

#[test]
fn the_length_of_a_segment_counts_from_where_its_speech_began() {
    let mut desk = Desk::new(Channel::Own, Terms::default());
    desk.say(4);
    let length = desk.said.iter().find_map(|said| match said {
        Recognized::Ended { length_ms, .. } => Some(*length_ms),
        _ => None,
    });
    assert_eq!(length, Some(5 * 32));
}

fn serving(desk: &Desk) -> Option<(u64, Option<Time>)> {
    let told = desk.said.iter().rev().find_map(|said| match said {
        Recognized::Serving { server, .. } => Some(server.as_ref()),
        _ => None,
    });
    let stream = told??.stream?;
    Some((stream.from_number, stream.heard_from))
}

#[test]
fn a_continuous_service_starts_afresh_at_the_first_sentence_after_the_given_moment() {
    let mut desk = Desk::new(Channel::Own, overlapping());
    let first = desk.begin();
    desk.news(1, News::Ready(continuous()));
    desk.sound(first, 2);
    let (old, heard_from) = serving(&desk).unwrap();
    assert_eq!(heard_from, Some(Time(1_000 - 32)));
    desk.sent(1, None);
    desk.wait(1_000);
    let moment = desk.now;
    desk.send(Event::FreshSince(Some(moment)));
    desk.sound(first, 1);
    desk.end(first, Boundary::Silence);
    desk.sent(1, None);
    assert_eq!(desk.opened, [(1, 1)]);
    desk.wait(100);
    let second = desk.begin();
    desk.sound(second, 1);
    desk.sent(1, None);
    assert_eq!(desk.count(1, &Order::Finish), 1);
    assert_eq!(desk.opened, [(1, 1), (2, 1)]);
    assert_eq!(serving(&desk), None);
    desk.news(2, News::Ready(continuous()));
    let (new, heard_from) = serving(&desk).unwrap();
    assert!(new > old);
    assert_eq!(heard_from, Some(Time(desk.now.0 - 32)));
    assert_eq!(desk.positions(1), [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(desk.positions(2), [7]);
    desk.send(Event::Heard(Heard::Interrupted(Interruption::HandedOver)));
    assert_eq!(serving(&desk), Some((new, heard_from)));
    let lost = Interruption::Lost { samples: None };
    desk.send(Event::Heard(Heard::Interrupted(lost)));
    assert_eq!(serving(&desk).unwrap().1, None);
    desk.end(second, Boundary::Silence);
    desk.sent(2, None);
    desk.begin();
    assert_eq!(desk.count(2, &Order::Finish), 1);
}
