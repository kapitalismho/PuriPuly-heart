use puripuly_base::speech::{Block, Boundary, Outcome, Position};
use puripuly_base::{Channel, Time};
use puripuly_network::Frame;
use puripuly_recognition::{News, Order};
use serde_json::{Value, json};

use crate::deepgram::machine::Deepgram;
use crate::samples::{begin, end, heard, segment, told};
use crate::session::{Effect, Event, Machine};
use crate::wire::WireEvent;

const CHUNK: usize = 1_600;

fn opened(channel: Channel) -> Deepgram {
    let mut machine = Deepgram::new(channel, false);
    machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
    machine
}

fn sound(number: u64, samples: usize, voiced: bool) -> Event {
    Event::Order(Order::Sound {
        segment: Some(segment(number)),
        block: Block {
            at: Position(0),
            heard: Time::ZERO,
            samples: vec![0.0; samples].into(),
            likeness: 1.0,
            voiced,
        },
    })
}

fn say(machine: &mut Deepgram, number: u64, parts: [(f64, bool); 3]) {
    machine.on_event(Time(1_000), begin(number));
    for (seconds, voiced) in parts {
        let samples = (seconds * 16_000.0).round() as usize;
        machine.on_event(Time(1_000), sound(number, samples, voiced));
    }
    machine.on_event(Time(1_000), end(number, Boundary::Silence, 1_000));
}

fn result(text: &str, from: f64, to: f64, finished: bool) -> Event {
    heard(&json!({
        "type": "Results",
        "start": from,
        "duration": to - from,
        "channel": {"alternatives": [{"transcript": text}]},
        "is_final": true,
        "from_finalize": finished,
    }))
}

fn is_finalize(effect: &Effect) -> bool {
    matches!(effect, Effect::Say(Frame::Text(text)) if text.contains("Finalize"))
}

fn text(outcome: Option<Outcome>) -> String {
    match outcome {
        Some(Outcome::Final(transcript)) => transcript.text.to_string(),
        outcome => panic!("{outcome:?}"),
    }
}

const MEASURED: [(Channel, f64, f64, f64, &str, &str, &str); 4] = [
    (
        Channel::Peer,
        2.484,
        1.972,
        1.524,
        "Hello, it is nice to",
        "meet you.",
        "Hello, it is nice to meet you.",
    ),
    (
        Channel::Own,
        3.220,
        2.804,
        2.452,
        "안녕하세요 만나서",
        "반갑습니다.",
        "안녕하세요 만나서 반갑습니다.",
    ),
    (
        Channel::Peer,
        2.484,
        1.972,
        1.716,
        "Hello, it is nice to meet",
        "you.",
        "Hello, it is nice to meet you.",
    ),
    (
        Channel::Own,
        3.220,
        2.804,
        2.676,
        "만나서 반갑습니다.",
        "",
        "만나서 반갑습니다.",
    ),
];

#[test]
fn a_short_answer_is_followed_by_the_rest() {
    for (channel, sent, spoken, answered, first, rest, whole) in MEASURED {
        for asked_again in [true, false] {
            let mut machine = opened(channel);
            let parts = [(0.5, false), (spoken - 0.5, true), (sent - spoken, false)];
            say(&mut machine, 1, parts);
            let answer = machine.on_event(Time(1_200), result(first, 0.0, answered, true));
            let answer = told(answer);
            assert!(answer.closed.is_none() && answer.lost.is_none(), "{first}");
            assert_eq!(&*answer.guess.unwrap().0.text, first);
            assert_eq!(machine.wake(), Some(Time(1_500)));
            if asked_again {
                let again = machine.on_event(Time(1_500), Event::Tick);
                assert!(is_finalize(&again[0]) && again.len() == 1, "{again:?}");
            }
            let last =
                told(machine.on_event(Time(1_600), result(rest, answered, sent, asked_again)));
            assert!(!last.leaving);
            assert_eq!(text(last.closed), whole);

            let parts = [(0.5, false), (1.888, true), (0.512, false)];
            say(&mut machine, 2, parts);
            let ends = sent + 2.9 - 0.032;
            let second = machine.on_event(Time(1_200), result("Second.", sent, ends, true));
            assert_eq!(text(told(second).closed), "Second.");
        }
    }
}

#[test]
fn only_silence_left_is_not_waited_for() {
    let mut machine = opened(Channel::Own);
    say(&mut machine, 1, [(0.5, false), (1.5, true), (1.2, false)]);
    let answer = machine.on_event(Time(1_200), result("one", 0.0, 1.98, true));
    assert_eq!(text(told(answer).closed), "one");
}

#[test]
fn a_rest_that_never_comes_is_waited_for_as_long_as_before() {
    let mut machine = opened(Channel::Own);
    say(&mut machine, 1, [(0.5, false), (1.5, true), (0.5, false)]);
    machine.on_event(Time(1_200), result("one", 0.0, 1.0, true));
    let mut asked = Vec::new();
    let closed = loop {
        let now = machine.wake().unwrap();
        assert!(now <= Time(2_500), "still open at {now:?}");
        let effects = machine.on_event(now, Event::Tick);
        if effects.iter().any(is_finalize) {
            asked.push(now.0);
        }
        let told = told(effects);
        assert!(!told.leaving && told.lost.is_none());
        if told.closed.is_some() {
            break (now, text(told.closed));
        }
    };
    assert_eq!(asked, [1_500, 2_100]);
    assert_eq!(closed, (Time(2_500), "one".to_owned()));

    machine.on_event(Time(2_600), begin(2));
    machine.on_event(Time(2_600), sound(2, 16_000, true));
    let late = told(machine.on_event(Time(2_700), result("late", 1.0, 2.5, true)));
    assert!(late.guess.is_none() && late.closed.is_none() && late.lost.is_none());
    machine.on_event(Time(2_800), end(2, Boundary::Silence, 1_000));
    let last = told(machine.on_event(Time(2_900), result("two", 2.5, 3.5, true)));
    assert_eq!(text(last.closed), "two");
}

#[test]
fn each_answer_to_finalize_leaves_one_line_without_words() {
    let mut machine = opened(Channel::Peer);
    say(
        &mut machine,
        1,
        [(0.5, false), (1.472, true), (0.512, false)],
    );
    let ordinary = machine.on_event(Time(1_100), result("secret", 0.0, 1.0, false));
    let answer = machine.on_event(Time(1_200), result("secret", 1.0, 1.524, true));
    let notes = |effects: &[Effect]| -> Vec<String> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Note(line) => Some(line.clone()),
                _ => None,
            })
            .collect()
    };
    assert!(notes(&ordinary).is_empty());
    assert_eq!(
        notes(&answer),
        [
            "[Deepgram] finalize_answer channel=peer utterance_id=1 held_ms=0 finalize_requests=1 \
             since_end_ms=200 segment_start_s=0.000 speech_end_s=1.972 session_sound_s=2.484 \
             start=1.000 duration=0.524 is_final=true speech_final=false empty=false"
        ]
    );
}

fn finalizes(effects: &[Effect]) -> usize {
    effects.iter().filter(|effect| is_finalize(effect)).count()
}

struct Lagging {
    machine: Deepgram,
    now: Time,
    sent: usize,
    asked: Vec<Time>,
    answer: Option<Time>,
    told: usize,
}

impl Lagging {
    fn tell(&mut self, event: Event) -> Option<Outcome> {
        let effects = self.machine.on_event(self.now, event);
        if finalizes(&effects) > 0 {
            self.asked.push(self.now);
            self.answer = Some(self.now.after(200));
        }
        told(effects).closed
    }

    fn answered(&mut self, words: &[(&str, f64)]) -> Option<Outcome> {
        let worked = (self.now.0 as usize * 192 / 10).min(self.sent);
        let seconds = |samples: usize| samples as f64 / 16_000.0;
        let (from, to) = (seconds(self.told), seconds(worked));
        self.told = worked;
        let said: Vec<String> = words
            .iter()
            .filter(|(_, end)| *end > from && end - 0.3 < to)
            .map(|(word, end)| {
                let half = word.char_indices().nth(word.chars().count() / 2).unwrap().0;
                match (*end - 0.3 < from, *end > to) {
                    (true, _) => word[half..].to_owned(),
                    (_, true) => word[..half].to_owned(),
                    _ => (*word).to_owned(),
                }
            })
            .collect();
        self.tell(result(&said.join(" "), from, to, true))
    }
}

#[test]
fn a_segment_said_while_connecting_is_not_cut_inside_a_word() {
    let korean = [("안녕하세요", 1.3), ("만나서", 1.87), ("반갑습니다.", 2.78)];
    let english = [("Nice", 0.9), ("to", 1.4), ("meet", 1.66), ("you.", 1.95)];
    for (channel, ready_ms, spoken, sent, words) in [
        (Channel::Peer, 651, 1.972, 2.484, &english[..]),
        (Channel::Peer, 831, 1.972, 2.484, &english[..]),
        (Channel::Own, 709, 2.804, 3.220, &korean[..]),
        (Channel::Own, 898, 2.804, 3.220, &korean[..]),
        (Channel::Peer, 644, 7.956, 8.468, &[("long", 7.9)]),
        (Channel::Own, 898, 11.54, 11.956, &[("long", 11.5)]),
    ] {
        let mut world = Lagging {
            machine: opened(channel),
            now: Time::ZERO,
            sent: 0,
            asked: Vec::new(),
            answer: None,
            told: 0,
        };
        let samples = |seconds: f64| (seconds * 16_000.0).round() as usize;
        let head = samples(0.6) + ready_ms * 16;
        world.tell(begin(1));
        while world.sent < samples(sent) {
            world.now = Time((world.sent.saturating_sub(head) / 16) as u64);
            let size = (samples(sent) - world.sent).min(512);
            world.sent += size;
            world.tell(sound(1, size, world.sent <= samples(spoken)));
        }
        let ended = world.now;
        world.tell(end(1, Boundary::Silence, 1_000));
        let closed = loop {
            let wake = world.machine.wake().unwrap();
            let closed = if let Some(answer) = world.answer.take_if(|answer| *answer <= wake) {
                world.now = answer;
                world.answered(words)
            } else {
                world.now = wake;
                world.tell(Event::Tick)
            };
            if closed.is_some() {
                break closed;
            }
        };
        let whole: Vec<&str> = words.iter().map(|(word, _)| *word).collect();
        assert_eq!(text(closed), whole.join(" "), "{ready_ms} {sent}");
        assert_eq!(world.asked.len(), 1, "{ready_ms} {sent}");
        let held = world.asked[0].since(ended);
        assert_eq!(held > 0, sent < 5.0, "{ready_ms} {sent}: {held}");
        assert!(world.now.since(ended) < 1_100, "{ready_ms} {sent}: {held}");
    }
}

#[test]
fn a_long_lag_leaves_room_for_the_answer() {
    let mut machine = opened(Channel::Own);
    machine.on_event(Time::ZERO, begin(1));
    machine.on_event(Time::ZERO, sound(1, 80_000, true));
    let end = machine.on_event(Time::ZERO, end(1, Boundary::Silence, 1_000));
    assert_eq!(finalizes(&end), 0);
    assert_eq!(machine.wake(), Some(Time(1_000)));
    assert_eq!(finalizes(&machine.on_event(Time(1_000), Event::Tick)), 1);
    assert_eq!(machine.wake(), Some(Time(1_500)));
}

#[test]
fn a_result_that_covers_the_speech_ends_the_hold() {
    let mut machine = opened(Channel::Own);
    machine.on_event(Time::ZERO, begin(1));
    machine.on_event(Time::ZERO, sound(1, 16_000, true));
    machine.on_event(Time::ZERO, end(1, Boundary::Silence, 1_000));
    let closed = told(machine.on_event(Time(500), result("one", 0.0, 1.0, false))).closed;
    assert_eq!(text(closed), "one");
}

#[test]
fn settled_results_are_joined_as_their_language_writes() {
    for (first, second, whole) in [
        ("the middle of the", "square.", "the middle of the square."),
        (
            "친구들이랑 바다에 갔는데",
            "바람이",
            "친구들이랑 바다에 갔는데 바람이",
        ),
        ("海に行ったら", "風が強くて", "海に行ったら風が強くて"),
        ("我们去了", "VRChat", "我们去了VRChat"),
        ("ฉันไป", "ทะเล", "ฉันไปทะเล"),
        ("Yes.", "오늘", "Yes. 오늘"),
        ("wait", "...", "wait..."),
    ] {
        let mut machine = opened(Channel::Peer);
        machine.on_event(Time::ZERO, begin(1));
        machine.on_event(Time::ZERO, result(first, 0.0, 1.0, false));
        let guess = told(machine.on_event(Time::ZERO, result(second, 1.0, 2.0, false))).guess;
        let (transcript, settled) = guess.unwrap();
        assert_eq!(&*transcript.text, whole);
        assert_eq!(settled, whole.len());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Works,
    Answers,
    Settles,
    Speaks,
    Waits,
}

const ACTS: [Act; 5] = [
    Act::Works,
    Act::Answers,
    Act::Speaks,
    Act::Waits,
    Act::Settles,
];
const WORDS: [(char, usize); 4] = [('a', 1), ('b', 2), ('c', 4), ('d', 5)];

#[derive(Clone)]
struct World {
    now: Time,
    machine: Deepgram,
    sent: usize,
    worked: usize,
    told: usize,
    unanswered: usize,
    asked: usize,
    spoken: usize,
    ended: Time,
    closed: Vec<String>,
    over: bool,
    path: Vec<Act>,
}

impl World {
    fn new() -> Self {
        Self {
            now: Time::ZERO,
            machine: opened(Channel::Own),
            sent: 0,
            worked: 0,
            told: 0,
            unanswered: 0,
            asked: 0,
            spoken: 0,
            ended: Time::ZERO,
            closed: Vec::new(),
            over: false,
            path: Vec::new(),
        }
    }

    fn can(&self, act: Act) -> bool {
        !self.over
            && match act {
                Act::Works => self.worked < self.sent,
                Act::Answers => self.unanswered > 0,
                Act::Settles => self.told < self.worked,
                Act::Speaks => match self.spoken {
                    0 | 1 | 3 => true,
                    2 => self.closed.len() == 1,
                    _ => false,
                },
                Act::Waits => {
                    self.closed.len() < 2 && self.spoken.is_multiple_of(2) && self.spoken > 0
                }
            }
    }

    fn act(&mut self, act: Act) {
        self.path.push(act);
        match act {
            Act::Works => self.worked += 1,
            Act::Answers => {
                self.unanswered -= 1;
                self.tells(true);
            }
            Act::Settles => self.tells(false),
            Act::Speaks => {
                let number = self.spoken as u64 / 2 + 1;
                self.spoken += 1;
                if self.spoken % 2 == 1 {
                    self.tell(begin(number));
                    for voiced in [true, true, false] {
                        self.sent += 1;
                        self.tell(sound(number, CHUNK, voiced));
                    }
                } else {
                    self.ended = self.now;
                    self.asked = 0;
                    self.tell(end(number, Boundary::Silence, 1_000));
                }
            }
            Act::Waits => {
                self.now = self.now.max(self.machine.wake().unwrap());
                self.tell(Event::Tick);
            }
        }
    }

    fn tells(&mut self, finished: bool) {
        let seconds = |chunks: usize| (chunks * CHUNK) as f64 / 16_000.0;
        let words: Vec<Value> = WORDS
            .into_iter()
            .filter(|(_, at)| (self.told + 1..=self.worked).contains(at))
            .map(|(word, at)| {
                json!({"punctuated_word": word.to_string(), "start": seconds(at - 1), "end": seconds(at)})
            })
            .collect();
        let said: Vec<&str> = words
            .iter()
            .map(|word| word["punctuated_word"].as_str().unwrap())
            .collect();
        let message = json!({
            "type": "Results",
            "start": seconds(self.told),
            "duration": seconds(self.worked) - seconds(self.told),
            "channel": {"alternatives": [{"transcript": said.join(" "), "words": words}]},
            "is_final": true,
            "from_finalize": finished,
        });
        self.told = self.worked;
        self.tell(heard(&message));
    }

    fn tell(&mut self, event: Event) {
        let path = &self.path;
        for effect in self.machine.on_event(self.now, event) {
            if is_finalize(&effect) {
                self.unanswered += 1;
                self.asked += 1;
                assert!(self.asked <= 3, "{path:?}");
            }
            match effect {
                Effect::News(News::Closed { outcome, .. }) => {
                    let whole = ["ab", "cd"][self.closed.len()];
                    let text = match outcome {
                        Outcome::Final(text) | Outcome::Partial(text, _) => text.text.to_string(),
                        _ => String::new(),
                    };
                    let text = text.replace(' ', "");
                    let waited = self.now.since(self.ended);
                    assert!(
                        text.chars().all(|word| whole.contains(word)),
                        "{path:?} {text}"
                    );
                    assert!(text == whole || waited >= 1_500, "{path:?} {text}");
                    assert!(text == whole || text.len() < 2, "{path:?} {text}");
                    assert!(waited <= 3_000, "{path:?}");
                    self.closed.push(text);
                }
                Effect::News(News::Lost(refusal)) => panic!("{path:?} {refusal:?}"),
                Effect::Hang(_) => self.over = true,
                _ => {}
            }
        }
    }

    fn settle(mut self) -> Vec<String> {
        while !self.over && self.closed.len() < 2 {
            assert!(self.path.len() < 100, "never over after {:?}", self.path);
            let act = ACTS.into_iter().find(|act| self.can(*act)).unwrap();
            self.act(act);
        }
        self.closed
    }
}

fn walk(world: &World, deep: usize, seen: &mut [usize; 3]) {
    if deep == 0 || world.over {
        let closed = world.clone().settle();
        let whole = closed == ["ab", "cd"];
        seen[0] += 1;
        seen[1] += usize::from(whole);
        seen[2] += usize::from(whole && world.path.contains(&Act::Waits));
        return;
    }
    for act in ACTS {
        if world.can(act) {
            let mut next = world.clone();
            next.act(act);
            walk(&next, deep - 1, seen);
        }
    }
}

#[test]
fn every_order_keeps_each_word_with_its_segment() {
    let mut seen = [0; 3];
    walk(&World::new(), 10, &mut seen);
    println!("{seen:?}");
    assert!(seen[0] > seen[1] && seen[2] > 0, "{seen:?}");
}
