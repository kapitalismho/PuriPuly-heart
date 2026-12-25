use anyhow::{Context as _, anyhow};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

use super::orders::{End, Kind, Move, PLENTY, Room, Wish};
use super::{Act, Entry, EntryState, Machine, Purpose, Stage};

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct World {
    turn: String,
    by_notice: bool,
    sees: bool,
    decides: bool,
    card: bool,
    saving: usize,
    minded: usize,
    newest: bool,
    waiting: usize,
    saved: u8,
}

struct Chatting(Room);

fn newest(machine: &Machine, act: &Act) -> bool {
    matches!(&act.purpose, Purpose::Apply { card, proposal, .. }
        if *proposal == machine.proposal && machine.confirming.contains_key(&card.id))
}

impl State<Chatting> for World {
    fn from_driver(Chatting(room): &Chatting) -> Result<Self> {
        let machine = &room.machine;
        let turn = machine.turn.as_ref();
        let deciding = |turn: &super::Turn| matches!(turn.stage, Stage::Deciding { .. });
        let saving = room
            .jobs
            .iter()
            .filter(|(_, kind)| matches!(kind, Kind::Submit { .. }))
            .count();
        let by_notice = turn.is_some_and(|turn| matches!(turn.entry, Entry::Notice(..)));
        let owed = saving + usize::from(turn.is_some() && !by_notice);
        let answered = room.answered.len() as u64;
        anyhow::ensure!(
            room.replies == answered + owed as u64,
            "{owed} answers are owed, not {}",
            room.replies - answered
        );
        Ok(Self {
            turn: match turn.map(|turn| &turn.stage) {
                None => "none",
                Some(Stage::Preparing(_)) => "preparing",
                Some(Stage::Deciding { .. }) => "deciding",
                Some(Stage::Answering(_)) => "answering",
                Some(Stage::Working(_)) => "proposing",
            }
            .to_owned(),
            by_notice,
            sees: turn.is_some_and(|turn| deciding(turn) && turn.seen.is_some()),
            decides: turn.is_some_and(|turn| deciding(turn) && turn.decision.is_some()),
            card: machine.card.is_some(),
            saving,
            minded: machine.confirming.len(),
            newest: machine.acts.values().any(|act| newest(machine, act)),
            waiting: machine.notices.len(),
            saved: room.saved,
        })
    }
}

impl Chatting {
    fn go(&mut self, step: Move) -> Result {
        self.0.go(step).map_err(|problem| anyhow!(problem))
    }

    fn ends(&mut self, wanted: impl Fn(&Kind) -> bool, end: End) -> Result {
        let mut jobs = self.0.jobs.iter();
        let at = jobs.position(|(_, kind)| wanted(kind));
        self.go(Move::World(at.context("no such job runs")?, end))
    }

    fn shown(&self) -> Result<usize> {
        let Room { machine, shown, .. } = &self.0;
        let card = machine.card.as_ref().context("no card is shown")?;
        let at = shown.iter().position(|id| *id == card.id);
        at.context("the card was never shown")
    }

    fn save_ends(&mut self, whose: &str, works: bool) -> Result {
        let Room { machine, jobs, .. } = &self.0;
        let wanted = |job: &u64| {
            machine.acts.get(job).is_some_and(|act| {
                let minded = matches!(&act.purpose, Purpose::Apply { card, .. }
                    if machine.confirming.contains_key(&card.id));
                match whose {
                    "newest" => newest(machine, act),
                    "replaced" => minded && !newest(machine, act),
                    _ => !minded,
                }
            })
        };
        let at = jobs.iter().position(|(job, _)| wanted(job));
        let at = at.context("nothing like that is saved")?;
        if works {
            self.go(Move::World(at, End::Taken))?;
        }
        let end = if works { End::Works } else { End::Fails };
        self.go(Move::World(at, end))
    }
}

impl Driver for Chatting {
    type State = World;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        let preparing = |kind: &Kind| matches!(kind, Kind::Ready);
        let classifying = |kind: &Kind| matches!(kind, Kind::Classify);
        let answering = |kind: &Kind| matches!(kind, Kind::Respond { .. });
        switch!(step {
            init => self.0 = Room::new(Wish::Change, PLENTY),
            userSends => self.go(Move::Send)?,
            userCancels => self.go(Move::Cancel)?,
            userResets => self.go(Move::Reset)?,
            userConfirms => { let card = self.shown()?; self.go(Move::Confirm(card))?; },
            userPressesAnOldCard => {
                let card = self.shown().ok();
                let mut old = (0..self.0.shown.len()).filter(|at| Some(*at) != card);
                let old = old.next().context("no card is old")?;
                self.go(Move::Confirm(old))?;
            },
            userDismisses => { let card = self.shown()?; self.go(Move::Dismiss(card))?; },
            tokenIsThere => self.ends(preparing, End::Works)?,
            tokenIsRefused => self.ends(preparing, End::Fails)?,
            appIsSeen => self.ends(|kind| matches!(kind, Kind::Look), End::Works)?,
            questionIsClassified => self.ends(classifying, End::Works)?,
            fiveSecondsPass => self.go(Move::Tick)?,
            modelProposes => self.ends(answering, End::Calls)?,
            choicesCome => self.ends(|kind| matches!(kind, Kind::Choices), End::Works)?,
            modelAnswers => self.ends(answering, End::Speaks)?,
            modelFails => self.ends(answering, End::Fails)?,
            saveEnds(whose: String, works: bool) => self.save_ends(&whose, works)?,
        })
    }
}

#[quint_run(
    spec = "spec/changes.qnt",
    main = "changes",
    max_samples = 300,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn changes_follow_the_spec() -> impl Driver {
    Chatting(Room::new(Wish::Change, PLENTY))
}

#[quint_run(
    spec = "spec/changes.qnt",
    main = "changes",
    step = "changeStep",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn confirmed_changes_follow_the_spec() -> impl Driver {
    Chatting(Room::new(Wish::Change, PLENTY))
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Keys {
    answering: bool,
    key: String,
    late: usize,
    watched: bool,
    change: String,
    waiting: usize,
    verified: usize,
}

struct Keyed(Room);

impl State<Keyed> for Keys {
    fn from_driver(Keyed(room): &Keyed) -> Result<Self> {
        let machine = &room.machine;
        let checks = room.jobs.iter();
        let checks = checks.filter(|(_, kind)| matches!(kind, Kind::Key));
        let change = machine.acts.values().next().map(|act| match &act.purpose {
            Purpose::Apply { card, .. } => machine.confirming.contains_key(&card.id),
            _ => false,
        });
        let current = machine.entries.last().map(|entry| entry.state);
        Ok(Self {
            answering: machine.busy(),
            key: match current {
                None | Some(EntryState::Over) => "none",
                Some(EntryState::Pending) => "staged",
                Some(EntryState::Ready) => "ready",
                Some(EntryState::Verifying(_)) => "checking",
            }
            .to_owned(),
            late: checks.count() - usize::from(room.checking().is_some()),
            watched: machine.watched.is_some(),
            change: match change {
                Some(true) => "saving",
                Some(false) => "forgotten",
                None if machine.card.is_some() => "card",
                None => "none",
            }
            .to_owned(),
            waiting: machine.notices.len(),
            verified: room.verified,
        })
    }
}

impl Keyed {
    fn go(&mut self, step: Move) -> Result {
        self.0.go(step).map_err(|problem| anyhow!(problem))?;
        while let Some(at) = self.0.jobs.iter().position(|(_, kind)| {
            matches!(
                kind,
                Kind::Ready | Kind::Look | Kind::Classify | Kind::Choices
            )
        }) {
            let next = Move::World(at, End::Works);
            self.0.go(next).map_err(|problem| anyhow!(problem))?;
        }
        Ok(())
    }

    fn ends(&mut self, wanted: impl Fn(&(u64, Kind)) -> bool, end: End) -> Result {
        let at = self.0.jobs.iter().position(wanted);
        self.go(Move::World(at.context("no such job runs")?, end))
    }
}

impl Driver for Keyed {
    type State = Keys;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        let answering = |(_, kind): &(u64, Kind)| matches!(kind, Kind::Respond { .. });
        let saving = |(_, kind): &(u64, Kind)| matches!(kind, Kind::Submit { .. });
        let checking = self.0.checking();
        let end = |end: &str| match end {
            "right" => End::Works,
            "wrong" => End::Fails,
            _ => End::Overtaken,
        };
        switch!(step {
            init => self.0 = Room::new(Wish::KeyThenChange, PLENTY),
            userSends => self.go(Move::Send)?,
            userCancels => self.go(Move::Cancel)?,
            modelOffersBoth => {
                self.ends(answering, End::Calls)?;
                self.ends(answering, End::Calls)?;
            },
            modelAnswers => self.ends(answering, End::Speaks)?,
            modelFails => self.ends(answering, End::Fails)?,
            userEntersTheKey => self.go(Move::EnterKey)?,
            userDismissesTheKey => self.go(Move::DismissKey)?,
            checkEnds(how: String) => self.ends(|(job, _)| Some(*job) == checking, end(&how))?,
            lateCheckEnds(how: String) => {
                let late = |(job, kind): &(u64, Kind)| {
                    matches!(kind, Kind::Key) && Some(*job) != checking
                };
                self.ends(late, end(&how))?;
            },
            settingsKeyIsChecked(works: bool) => self.go(Move::KeyInSettings(works))?,
            userConfirms => self.go(Move::Confirm(self.0.shown.len() - 1))?,
            saveEnds => {
                self.ends(saving, End::Taken)?;
                self.ends(saving, End::Works)?;
            },
        })
    }
}

#[quint_run(
    spec = "spec/keys.qnt",
    main = "keys",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn keys_follow_the_spec() -> impl Driver {
    Keyed(Room::new(Wish::KeyThenChange, PLENTY))
}
