use std::collections::{HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;

use puripuly_base::{Channel, Origin, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase};
use puripuly_vrchat::machine::{Chatbox, Effect, Event, PAGE_INTERVAL_MS};
use puripuly_vrchat::{ChatboxSettings, OwnTurn, TypingReason};

const TURNS: [(Origin, &[&str]); 3] = [
    (Origin::Spoken, &["1a11", "1b11 1c11"]),
    (Origin::Spoken, &["2a22 2b22"]),
    (Origin::Typed, &["3a33 3b33"]),
];
const NOTICE: &str = "nnnn mmmm";
const EVENTS: usize = 6;
const NEVER_REVISED: [usize; 3] = [0, 2, 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Action {
    Close(usize),
    Cancel(usize),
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
    lines: [Line; 3],
    notice: bool,
    submitted: Option<bool>,
    waits: usize,
    late: bool,
    failures: usize,
    last_page: Option<(Time, usize)>,
    in_box: Option<Arc<str>>,
    typing: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Line {
    answered: Vec<bool>,
    closed: bool,
    gone: Option<Gone>,
    tried: bool,
    failed: bool,
    begun: bool,
    shown: bool,
    overtaken: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Gone {
    Withdrawn,
    Cancelled,
}

impl Line {
    fn complete(&self) -> bool {
        self.gone.is_none() && self.closed && self.answered.iter().all(|done| *done)
    }

    fn holds_back(&self) -> bool {
        self.gone.is_none() && self.closed && !(self.complete() && self.tried)
    }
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
            lines: TURNS.map(|(_, targets)| Line {
                answered: vec![false; targets.len()],
                closed: false,
                gone: None,
                tried: false,
                failed: false,
                begun: false,
                shown: false,
                overtaken: false,
            }),
            notice: false,
            submitted: None,
            waits: 0,
            late: false,
            failures: 0,
            last_page: None,
            in_box: None,
            typing: false,
        }
    }

    fn text(&self, turn: usize) -> String {
        let answered = TURNS[turn - 1].1.iter().zip(&self.lines[turn - 1].answered);
        answered
            .filter(|(_, answered)| **answered)
            .map(|(text, _)| *text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn turn(&self, turn: usize) -> Event {
        let states = TURNS[turn - 1].1.iter().zip(&self.lines[turn - 1].answered);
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
        let line = &self.lines[turn - 1];
        let phase = match line.gone {
            Some(_) => TurnPhase::Cancelled,
            None if line.complete() => TurnPhase::Complete,
            None if line.closed => TurnPhase::Closed,
            None => TurnPhase::Open,
        };
        let turn = Turn {
            id: TurnId(turn as u64),
            place: TurnId(turn as u64),
            after: None,
            channel: Channel::Own,
            origin: TURNS[turn - 1].0,
            heard: Arc::default(),
            source: Text {
                text: "source".into(),
                language: "ko".into(),
            },
            targets,
            phase,
            started: Time::ZERO,
        };
        Event::Turn(OwnTurn::new(Arc::new(turn)).unwrap())
    }

    fn actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        for (turn, line) in (1..).zip(&self.lines) {
            if line.gone.is_some() {
                continue;
            }
            if !line.closed {
                actions.push(Action::Close(turn));
            }
            if line.closed || TURNS[turn - 1].0 == Origin::Spoken {
                let missing = (0..line.answered.len()).filter(|target| !line.answered[*target]);
                actions.extend(missing.map(|target| Action::Answer { turn, target }));
            }
            if self.lines.iter().all(|line| line.gone.is_none()) {
                actions.push(Action::Withdraw(turn));
                if !line.complete() {
                    actions.push(Action::Cancel(turn));
                }
            }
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
            Action::Close(turn) => {
                let line = &mut self.lines[turn - 1];
                line.closed = true;
                line.tried &= !std::mem::take(&mut line.failed);
                self.turn(turn)
            }
            Action::Answer { turn, target } => {
                self.lines[turn - 1].answered[target] = true;
                self.lines[turn - 1].tried = false;
                self.lines[turn - 1].failed = false;
                self.turn(turn)
            }
            Action::Withdraw(turn) => {
                self.lines[turn - 1].gone = Some(Gone::Withdrawn);
                Event::Withdrawn(TurnId(turn as u64))
            }
            Action::Cancel(turn) => {
                self.lines[turn - 1].gone = Some(Gone::Cancelled);
                self.turn(turn)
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
                    } else if let Some(line) = owner(&page).checked_sub(1) {
                        self.lines[line].failed = !self.lines[line].closed;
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
                    self.lines[turn - 1].shown = true;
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
            && self.failures == 0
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
        let line = &self.lines[turn - 1];
        assert_ne!(
            line.gone,
            Some(Gone::Withdrawn),
            "{page:?} was withdrawn: {self:?}"
        );
        assert!(!line.overtaken, "{page:?} after a later line: {self:?}");
        for (other, before) in (1..).zip(&self.lines) {
            let earlier = other < turn && !self.notice;
            assert!(
                line.begun || !earlier || !before.holds_back(),
                "{page:?} before line {other}: {self:?}"
            );
        }
        assert!(
            self.text(turn).contains(page.trim()),
            "{page:?} is an old revision: {self:?}"
        );
        let begins = !line.tried && self.failures == 0;
        for (other, line) in (1..).zip(&mut self.lines) {
            line.overtaken |= begins && other != turn && line.tried && line.complete();
        }
        self.lines[turn - 1].tried = true;
        self.lines[turn - 1].begun = true;
    }

    fn finish(mut self) {
        for turn in 1..=TURNS.len() {
            let line = &mut self.lines[turn - 1];
            if line.gone.is_none() && !line.complete() {
                line.gone = Some(Gone::Cancelled);
                let event = self.turn(turn);
                self.feed(self.now, event, &mut false);
            }
        }
        self.pass(120_000, &mut false);
        assert_eq!(self.chatbox.next_wake(), None, "{self:?}");
        assert!(self.failures > 0 || !self.typing, "{self:?}");
        for line in &self.lines {
            assert!(!line.complete() || line.tried, "a line was lost: {self:?}");
            assert!(
                !line.complete() || line.shown || self.failures > 0,
                "a line was not shown: {self:?}"
            );
        }
    }
}

#[test]
fn every_line_is_shown_in_turn_in_every_order_of_six_events() {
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
