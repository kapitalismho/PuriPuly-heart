use std::collections::{HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;

use puripuly_base::{Channel, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_vrchat::machine::{Chatbox, Effect, Event, PAGE_INTERVAL_MS};
use puripuly_vrchat::{ChatboxSettings, OwnTurn, TypingReason};

const TURNS: [&[&str]; 3] = [
    &["1a11", "1b11 1c11"],
    &["2a22 2b22 2c22"],
    &["3a33", "3b33"],
];
const NOTICE: &str = "nnnn mmmm";
const EVENTS: usize = 6;
const NEVER_REVISED: [usize; 2] = [0, 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Action {
    Answer { turn: usize, target: usize },
    Withdraw(usize),
    Notice,
    Submitted(bool),
    Wait,
    Late,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct World {
    chatbox: Chatbox,
    now: Time,
    answered: [Vec<bool>; 3],
    withdrawn: Option<usize>,
    notice: bool,
    submitted: Option<bool>,
    waits: usize,
    late: bool,
    failures: usize,
    newest: usize,
    newest_asked: usize,
    last_page: Option<(Time, usize)>,
    in_box: Option<Arc<str>>,
    typing: bool,
    reported: Vec<usize>,
}

fn owner(page: &str) -> usize {
    page.trim()
        .chars()
        .find_map(|character| character.to_digit(10))
        .unwrap_or(0) as usize
}

impl World {
    fn new() -> Self {
        let settings = ChatboxSettings {
            max_chars: NonZeroUsize::new(4).unwrap(),
            ..ChatboxSettings::default()
        };
        Self {
            chatbox: Chatbox::new(Arc::new(settings)),
            now: Time::ZERO,
            answered: TURNS.map(|targets| vec![false; targets.len()]),
            withdrawn: None,
            notice: false,
            submitted: None,
            waits: 0,
            late: false,
            failures: 0,
            newest: 0,
            newest_asked: 0,
            last_page: None,
            in_box: None,
            typing: false,
            reported: Vec::new(),
        }
    }

    fn text(&self, turn: usize) -> String {
        let answered = TURNS[turn - 1].iter().zip(&self.answered[turn - 1]);
        answered
            .filter(|(_, answered)| **answered)
            .map(|(text, _)| *text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn turn(&self, turn: usize) -> Event {
        let states = TURNS[turn - 1].iter().zip(&self.answered[turn - 1]);
        let targets: Vec<Target> = states
            .map(|(text, answered)| Target {
                language: "en".into(),
                state: if *answered {
                    TargetState::Ready((*text).into())
                } else {
                    TargetState::Pending
                },
            })
            .collect();
        let done = self.answered[turn - 1].iter().all(|answered| *answered);
        let turn = Turn {
            id: TurnId(turn as u64),
            channel: Channel::Own,
            typed: true,
            source: Text {
                text: "source".into(),
                language: "ko".into(),
            },
            targets,
            phase: if done {
                TurnPhase::Complete
            } else {
                TurnPhase::Closed
            },
            started: Time::ZERO,
        };
        Event::Turn(OwnTurn::new(Arc::new(turn)).unwrap())
    }

    fn actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        for turn in 1..=TURNS.len() {
            if self.withdrawn != Some(turn) {
                actions.extend(
                    (0..TURNS[turn - 1].len())
                        .filter(|target| !self.answered[turn - 1][*target])
                        .map(|target| Action::Answer { turn, target }),
                );
            }
        }
        if self.withdrawn.is_none() {
            actions.extend((1..=TURNS.len()).map(Action::Withdraw));
        }
        if !self.notice {
            actions.push(Action::Notice);
        }
        match self.submitted {
            None => actions.push(Action::Submitted(true)),
            Some(true) => actions.push(Action::Submitted(false)),
            Some(false) => {}
        }
        if self.waits < 2 {
            actions.push(Action::Wait);
        }
        if !self.late {
            actions.push(Action::Late);
        }
        actions
    }

    fn act(&mut self, action: Action, fails: bool) {
        self.failures += usize::from(fails);
        let mut fails = fails;
        let event = match action {
            Action::Answer { turn, target } => {
                self.answered[turn - 1][target] = true;
                self.newest_asked = self.newest_asked.max(turn);
                self.turn(turn)
            }
            Action::Withdraw(turn) => {
                self.withdrawn = Some(turn);
                Event::Withdrawn(TurnId(turn as u64))
            }
            Action::Notice => {
                self.notice = true;
                Event::Disclosed(NOTICE.into())
            }
            Action::Submitted(on) => {
                self.submitted = Some(on);
                Event::Typing(TypingReason::Submitted(TurnId(1)), on)
            }
            Action::Wait => {
                self.waits += 1;
                self.pass(PAGE_INTERVAL_MS, &mut fails);
                return;
            }
            Action::Late => {
                self.late = true;
                self.now = self.now.after(PAGE_INTERVAL_MS);
                return;
            }
        };
        self.feed(self.now, event, &mut fails);
    }

    fn pass(&mut self, milliseconds: u64, fails: &mut bool) {
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.chatbox.next_wake().filter(|wake| *wake <= until) {
            self.now = self.now.max(wake);
            self.feed(self.now, Event::Tick, fails);
            assert!(
                self.chatbox.next_wake().is_none_or(|next| next > self.now),
                "{self:?}"
            );
        }
        self.now = until;
    }

    fn feed(&mut self, now: Time, event: Event, fails: &mut bool) {
        for effect in self.chatbox.on_event(now, event) {
            let outcome = match effect {
                Effect::Send(page) => {
                    let delivered = !std::mem::take(fails);
                    self.check(now, &page);
                    if delivered {
                        self.in_box = Some(page);
                    }
                    Event::Sent(delivered)
                }
                Effect::Typing(on) => {
                    let delivered = !std::mem::take(fails);
                    if delivered {
                        self.typing = on;
                    }
                    Event::TypingSent(delivered)
                }
                Effect::Shown(turn) => {
                    let turn = turn.0 as usize;
                    assert_eq!(self.in_box.as_deref().map(owner), Some(turn), "{self:?}");
                    self.reported.push(turn);
                    continue;
                }
            };
            self.feed(now, outcome, fails);
        }
    }

    fn check(&mut self, now: Time, page: &str) {
        let turn = owner(page);
        if let Some((sent, previous)) = self.last_page
            && previous == turn
            && NEVER_REVISED.contains(&turn)
        {
            assert!(
                now.since(sent) >= PAGE_INTERVAL_MS,
                "{page:?} too early: {self:?}"
            );
        }
        self.last_page = Some((now, turn));
        if turn == 0 {
            return;
        }
        assert_ne!(
            self.withdrawn,
            Some(turn),
            "{page:?} was withdrawn: {self:?}"
        );
        assert!(turn >= self.newest, "{page:?} after a newer line: {self:?}");
        assert!(
            self.text(turn).contains(page.trim()),
            "{page:?} is an old revision: {self:?}"
        );
        self.newest = turn;
    }

    fn finish(mut self) {
        self.pass(120_000, &mut false);
        assert_eq!(self.chatbox.next_wake(), None, "{self:?}");
        assert!(self.failures > 0 || !self.typing, "{self:?}");
        let newest = self.newest_asked;
        if newest > 0 && self.withdrawn != Some(newest) && self.failures == 0 {
            assert_eq!(self.newest, newest, "{self:?}");
            assert!(self.reported.contains(&newest), "{self:?}");
            if !self.notice {
                let text = self.text(newest);
                let shown = self.in_box.as_deref().unwrap().trim();
                assert!(text.ends_with(shown), "{shown:?} is not the end: {self:?}");
            }
        }
    }
}

#[test]
fn newest_line_wins_in_every_order_of_six_events() {
    let mut seen = HashSet::new();
    let mut open = VecDeque::from([(World::new(), 0)]);
    while let Some((world, depth)) = open.pop_front() {
        if !seen.insert(world.clone()) {
            continue;
        }
        world.clone().finish();
        if depth == EVENTS {
            continue;
        }
        for action in world.actions() {
            for fails in [false, true] {
                if fails && world.failures > 0 {
                    continue;
                }
                let mut next = world.clone();
                next.act(action, fails);
                open.push_back((next, depth + 1));
            }
        }
    }
}
