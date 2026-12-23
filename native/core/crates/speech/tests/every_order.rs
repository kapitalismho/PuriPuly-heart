use std::collections::{BTreeMap, HashSet, VecDeque};

use puripuly_base::Time;
use puripuly_base::speech::{BLOCK, BLOCK_MS, Boundary};
use puripuly_speech::cut::{Cut, PauseId, Rule, Step};

const OPENED: Time = Time(10_000);
const PAUSES: u64 = 3;
const LIMIT: usize = 3_000_000;

#[derive(Clone, Copy, Debug)]
enum Act {
    Speak(u64),
    Hush(u64),
    NoSound(u64),
    Answer { newest: bool, complete: bool },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Silence {
    began: Time,
    blocks: u64,
    asked: bool,
    judged: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct World {
    cut: Cut,
    now: Time,
    silence: Option<Silence>,
    pauses: u64,
    questions: BTreeMap<PauseId, Time>,
    ended: Option<(Boundary, bool)>,
}

impl World {
    fn new(rule: Rule) -> Self {
        let mut cut = Cut::default();
        let mut questions = BTreeMap::new();
        cut.begin(rule, Time::ZERO);
        for block in 1..=7 {
            let now = Time(block * BLOCK_MS);
            for step in cut.on_block(now, now, BLOCK, false) {
                if let Step::Ask(pause) = step {
                    questions.insert(pause, Time::ZERO);
                }
            }
        }
        cut.end();
        cut.begin(rule, OPENED);
        Self {
            cut,
            now: OPENED,
            silence: None,
            pauses: 1,
            questions,
            ended: None,
        }
    }

    fn end(&mut self, boundary: Boundary) {
        self.ended = Some((boundary, self.cut.end()));
    }

    fn pass(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        while self.ended.is_none()
            && let Some(wake) = self.cut.next_wake()
            && wake <= until
        {
            self.now = wake;
            if let Some(boundary) = self.cut.on_time(wake) {
                self.end(boundary);
            }
        }
        if self.ended.is_none() {
            self.now = until;
        }
    }

    fn block(&mut self, voiced: bool) -> Result<(), &'static str> {
        let began = self.now;
        self.pass(BLOCK_MS);
        if self.ended.is_some() {
            return Ok(());
        }
        if voiced {
            self.silence = None;
        } else {
            let silence = self.silence.get_or_insert_with(|| {
                self.pauses += 1;
                Silence {
                    began,
                    blocks: 0,
                    asked: false,
                    judged: None,
                }
            });
            silence.blocks += 1;
        }
        for step in self.cut.on_block(self.now, self.now, BLOCK, voiced) {
            match step {
                Step::Ask(pause) => {
                    let Some(silence) = &mut self.silence else {
                        return Err("asked while someone speaks");
                    };
                    if silence.asked || silence.blocks != 7 {
                        return Err("asked twice or at the wrong moment");
                    }
                    silence.asked = true;
                    if self.questions.insert(pause, silence.began).is_some() {
                        return Err("two pauses have one name");
                    }
                }
                Step::Decided(_) => {}
                Step::Cut(boundary) => self.end(boundary),
            }
        }
        Ok(())
    }

    fn next(&self, act: Act) -> Option<Result<Self, &'static str>> {
        let mut world = self.clone();
        match act {
            Act::Speak(blocks) | Act::Hush(blocks) => {
                let voiced = matches!(act, Act::Speak(_));
                if !voiced && self.silence.is_none() && self.pauses >= PAUSES {
                    return None;
                }
                for _ in 0..blocks {
                    if world.ended.is_none()
                        && let Err(rule) = world.block(voiced)
                    {
                        return Some(Err(rule));
                    }
                }
            }
            Act::NoSound(milliseconds) => world.pass(milliseconds),
            Act::Answer { newest, complete } => {
                let (pause, began) = if newest {
                    world.questions.pop_last()?
                } else {
                    world.questions.pop_first()?
                };
                if let Some(silence) = &mut world.silence
                    && silence.asked
                    && silence.began == began
                    && world.now < began.after(512)
                {
                    silence.judged = Some(complete);
                }
                let score = if complete { 0.75 } else { 0.7499 };
                world.cut.on_answer(pause, world.now, Ok(score));
            }
        }
        Some(Ok(world))
    }

    fn check(&self, rule: Rule) -> Result<(), &'static str> {
        let age = self.now.since(OPENED);
        let (limit, short) = if rule.cloud {
            (10_000, 192)
        } else {
            (6_000, 128)
        };
        let silent = self
            .silence
            .as_ref()
            .map_or(0, |silence| silence.blocks * BLOCK_MS);
        let judged = self.silence.as_ref().and_then(|silence| silence.judged);
        let patience = match (rule.smart_turn, judged) {
            (false, _) => rule.hangover_ms,
            (true, Some(false)) => 800,
            (true, _) => 512,
        };
        let Some((boundary, unfinished)) = self.ended else {
            return if age >= limit {
                Err("open longer than its limit")
            } else if silent >= patience {
                Err("open after a long enough silence")
            } else {
                Ok(())
            };
        };
        let enough = match age {
            0..4_000 => patience,
            4_000..5_000 => 192.min(patience),
            _ => short.min(patience),
        };
        match boundary {
            Boundary::Deadline if age < limit => Err("cut before its limit"),
            Boundary::Pause if age >= limit => Err("a pause at the limit"),
            Boundary::Pause if silent < enough => Err("cut after too short a silence"),
            _ if unfinished != (judged == Some(false)) => Err("wrong word about the ending"),
            _ => Ok(()),
        }
    }
}

fn every_order(rule: Rule) -> usize {
    let acts = [
        Act::Speak(30),
        Act::Hush(1),
        Act::NoSound(1_900),
        Act::Answer {
            newest: true,
            complete: true,
        },
        Act::Answer {
            newest: true,
            complete: false,
        },
        Act::Answer {
            newest: false,
            complete: false,
        },
    ];
    let start = World::new(rule);
    let mut seen = HashSet::from([start.clone()]);
    let mut queue = VecDeque::from([(start, Vec::new())]);
    let mut ends = HashSet::new();
    while let Some((world, path)) = queue.pop_front() {
        if let Err(broken) = world.check(rule) {
            panic!("{broken}: {path:?} -> {world:?}");
        }
        if let Some(end) = world.ended {
            ends.insert(end);
            continue;
        }
        for act in acts {
            let next = match world.next(act) {
                Some(Ok(next)) => next,
                Some(Err(broken)) => panic!("{broken}: {path:?} then {act:?}"),
                None => continue,
            };
            if seen.insert(next.clone()) {
                assert!(seen.len() < LIMIT, "no longer finite");
                let mut path = path.clone();
                path.push(act);
                queue.push_back((next, path));
            }
        }
    }
    assert!(ends.contains(&(Boundary::Pause, false)));
    assert!(ends.contains(&(Boundary::Deadline, false)));
    assert_eq!(ends.contains(&(Boundary::Pause, true)), rule.smart_turn);
    seen.len()
}

#[test]
fn every_order_of_sound_silence_and_answers() {
    for (cloud, smart_turn) in [(false, true), (true, true), (false, false), (true, false)] {
        let states = every_order(Rule {
            cloud,
            smart_turn,
            hangover_ms: 500,
        });
        println!("cloud={cloud} smart_turn={smart_turn}: {states} states");
    }
}
