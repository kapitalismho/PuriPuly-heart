use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory, TargetState, Time, Turn, TurnId, TurnPhase};
use puripuly_conversation::{
    Conversation, Effect, Event, GiveUp, Languages, Limits, Ticket, TypedLine, TypingReason,
};

const MOST_STATES: usize = 200_000;
const WORDS: [&str; 3] = ["...", "one", "two"];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Job {
    turn: TurnId,
    answer: Arc<str>,
    until: Time,
    revoked: bool,
    stopped: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Budget {
    typed: u8,
    punctuation: u8,
    revised: u8,
    closed: u8,
    withdrawn: u8,
    languages: u8,
    service: u8,
    switched: u8,
    cleared: u8,
    composing: u8,
    failed: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct World {
    conversation: Conversation,
    now: Time,
    left: Budget,
    jobs: BTreeMap<Ticket, Job>,
    held: BTreeSet<Arc<str>>,
    banned: BTreeSet<Arc<str>>,
    screen: BTreeMap<TurnId, Arc<Turn>>,
    gone: BTreeSet<TurnId>,
    typing: BTreeSet<TypingReason>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Type(usize),
    Revise(usize),
    Withdraw,
    Close,
    Answer(usize),
    Fail(usize),
    ChangeLanguages,
    ReplaceService,
    LoseService,
    SwitchOff,
    SwitchOn,
    Clear,
    Compose(bool),
    Sleep,
    Tick,
}

fn languages(source: &str, targets: &[&str]) -> Languages {
    Languages {
        source: source.into(),
        targets: targets.iter().map(|target| (*target).into()).collect(),
    }
}

fn failure() -> Failure {
    Failure::new(
        "translation",
        "translate",
        "provider_error",
        FailureCategory::Provider,
    )
}

impl World {
    fn new(targets: &[&str], left: Budget) -> Self {
        let mut conversation = Conversation::new(
            languages("ko", targets),
            Limits {
                running: 2,
                waiting: 1,
            },
        );
        conversation.on_event(Time::ZERO, Event::ServiceReplaced { available: true });
        conversation.on_event(Time::ZERO, Event::TranslationSwitched(true));
        Self {
            conversation,
            now: Time::ZERO,
            left,
            jobs: BTreeMap::new(),
            held: BTreeSet::new(),
            banned: BTreeSet::new(),
            screen: BTreeMap::new(),
            gone: BTreeSet::new(),
            typing: BTreeSet::new(),
        }
    }

    fn draft(&self) -> Option<TurnId> {
        self.screen
            .values()
            .find(|turn| turn.phase == TurnPhase::Open)
            .map(|turn| turn.id)
    }

    fn revoke(&mut self, of: impl Fn(&Job) -> bool) {
        for job in self.jobs.values_mut().filter(|job| of(job)) {
            job.revoked = true;
        }
    }

    fn possible(&self, act: Act) -> bool {
        let left = &self.left;
        match act {
            Act::Type(0) => left.punctuation > 0,
            Act::Type(_) => left.typed > 0,
            Act::Revise(_) => left.revised > 0,
            Act::Withdraw => left.withdrawn > 0,
            Act::Close => left.closed > 0,
            Act::Answer(index) => index < self.jobs.len(),
            Act::Fail(index) => {
                left.failed > 0
                    && self
                        .jobs
                        .values()
                        .nth(index)
                        .is_some_and(|job| !job.revoked)
            }
            Act::ChangeLanguages => left.languages > 0,
            Act::ReplaceService | Act::LoseService => left.service > 0,
            Act::SwitchOff | Act::SwitchOn => left.switched > 0,
            Act::Clear => left.cleared > 0,
            Act::Compose(_) => left.composing > 0,
            Act::Sleep => self
                .conversation
                .next_wake()
                .is_some_and(|wake| wake > self.now),
            Act::Tick => true,
        }
    }

    fn act(&self, act: Act) -> Result<World, String> {
        let mut next = self.clone();
        let mut draft_must_go = None;
        let event = match act {
            Act::Type(word) => {
                if word == 0 {
                    next.left.punctuation -= 1
                } else {
                    next.left.typed -= 1
                }
                Event::Typed(TypedLine::new(WORDS[word]).expect("every word has characters"))
            }
            Act::Revise(word) => {
                next.left.revised -= 1;
                if let Some(draft) = self.draft()
                    && *self.screen[&draft].source.text != *WORDS[word]
                {
                    next.revoke(|job| job.turn == draft);
                }
                Event::DraftRevised(WORDS[word].to_owned())
            }
            Act::Withdraw => {
                next.left.withdrawn -= 1;
                draft_must_go = self.draft();
                if let Some(draft) = draft_must_go {
                    next.revoke(|job| job.turn == draft);
                }
                Event::DraftWithdrawn
            }
            Act::Close => {
                next.left.closed -= 1;
                Event::DraftClosed
            }
            Act::Answer(index) | Act::Fail(index) => {
                let (ticket, job) = self
                    .jobs
                    .iter()
                    .nth(index)
                    .expect("only possible acts are tried");
                next.jobs.remove(ticket);
                let result = if matches!(act, Act::Answer(_)) {
                    if job.revoked || job.until <= self.now {
                        next.banned.insert(job.answer.clone());
                    } else {
                        next.held.insert(job.answer.clone());
                    }
                    Ok(job.answer.clone())
                } else {
                    next.left.failed -= 1;
                    Err(failure())
                };
                Event::Answered {
                    ticket: *ticket,
                    result,
                }
            }
            Act::ChangeLanguages | Act::Clear => {
                next.revoke(|_| true);
                let held = std::mem::take(&mut next.held);
                next.banned.extend(held);
                if act == Act::Clear {
                    next.left.cleared -= 1;
                    Event::Cleared
                } else {
                    next.left.languages -= 1;
                    Event::LanguagesChanged(languages("ja", &["fr"]))
                }
            }
            Act::ReplaceService | Act::LoseService => {
                next.left.service -= 1;
                next.revoke(|_| true);
                Event::ServiceReplaced {
                    available: act == Act::ReplaceService,
                }
            }
            Act::SwitchOff | Act::SwitchOn => {
                next.left.switched -= 1;
                Event::TranslationSwitched(act == Act::SwitchOn)
            }
            Act::Compose(active) => {
                next.left.composing -= 1;
                Event::Composing(active)
            }
            Act::Sleep => {
                next.now = self.conversation.next_wake().unwrap_or(self.now);
                return Ok(next);
            }
            Act::Tick => Event::Tick,
        };
        next.send(event)?;
        if draft_must_go.is_some_and(|draft| next.screen.contains_key(&draft)) {
            return Err("a withdrawn draft stayed on screen".to_owned());
        }
        Ok(next)
    }

    fn send(&mut self, event: Event) -> Result<(), String> {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    let answer = format!(
                        "{}#{:?}@{}",
                        request.source.text, request.ticket, request.target
                    )
                    .into();
                    let until = self.now.after(60_000);
                    let job = Job {
                        turn: request.turn,
                        answer,
                        until,
                        revoked: false,
                        stopped: false,
                    };
                    self.jobs.insert(request.ticket, job);
                }
                Effect::StopTranslation(ticket) => {
                    if let Some(job) = self.jobs.get_mut(&ticket) {
                        job.stopped = true;
                    }
                }
                Effect::Turn(turn) => self.show(turn)?,
                Effect::Withdrawn(turn) => {
                    self.screen.remove(&turn);
                    self.gone.insert(turn);
                }
                Effect::Typing(reason, true) => {
                    self.typing.insert(reason);
                }
                Effect::Typing(reason, false) => {
                    self.typing.remove(&reason);
                }
                Effect::Admitted(_)
                | Effect::Refused(_)
                | Effect::Failed { .. }
                | Effect::GaveUp { .. } => {}
            }
        }
        if self.jobs.values().any(|job| job.revoked && !job.stopped) {
            return Err("a request that is no longer wanted was not stopped".to_owned());
        }
        let busy: BTreeSet<_> = self
            .jobs
            .values()
            .filter(|job| !job.stopped)
            .map(|job| job.turn)
            .collect();
        if self
            .conversation
            .next_wake()
            .is_some_and(|wake| wake <= self.now)
        {
            return Err("time stands still".to_owned());
        }
        if busy.len() > 3 {
            return Err("too many turns are translated at once".to_owned());
        }
        Ok(())
    }

    fn show(&mut self, turn: Arc<Turn>) -> Result<(), String> {
        let before = self.screen.get(&turn.id);
        if self.gone.contains(&turn.id) || before.is_some_and(|before| before.settled()) {
            return Err("a finished turn changed".to_owned());
        }
        let result = turn.settled()
            || turn
                .targets
                .iter()
                .any(|target| target.state != TargetState::Pending);
        if turn.typed
            && result
            && self
                .screen
                .values()
                .any(|other| other.typed && other.id < turn.id && !other.settled())
        {
            return Err("a later line overtook an earlier one".to_owned());
        }
        for target in &turn.targets {
            if let TargetState::Ready(text) = &target.state {
                if self.banned.contains(text) {
                    return Err("old text appeared".to_owned());
                }
                if !text.starts_with(&format!("{}#", turn.source.text))
                    || !text.ends_with(&*target.language)
                {
                    return Err("a translation belongs to other text".to_owned());
                }
                self.held.remove(text);
            }
        }
        self.screen.insert(turn.id, turn);
        Ok(())
    }

    fn at_rest(&self) -> Result<(), String> {
        if self.conversation.next_wake().is_some() {
            return Ok(());
        }
        if self
            .screen
            .values()
            .any(|turn| turn.phase == TurnPhase::Closed)
        {
            return Err("a turn never finished".to_owned());
        }
        if !self.typing.is_empty() {
            return Err("the typing sign stayed on".to_owned());
        }
        Ok(())
    }
}

fn explore(targets: &[&str], left: Budget) {
    let jobs = 5;
    let mut acts = vec![
        Act::Withdraw,
        Act::Close,
        Act::ChangeLanguages,
        Act::ReplaceService,
        Act::LoseService,
        Act::SwitchOff,
        Act::SwitchOn,
        Act::Clear,
        Act::Compose(true),
        Act::Compose(false),
        Act::Sleep,
        Act::Tick,
    ];
    acts.extend((0..2).map(Act::Type));
    acts.extend((0..WORDS.len()).map(Act::Revise));
    acts.extend((0..jobs).flat_map(|job| [Act::Answer(job), Act::Fail(job)]));
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    let start = World::new(targets, left);
    let mut seen = HashSet::from([hasher.hash_one(&start)]);
    let mut from: Vec<(usize, Option<Act>)> = vec![(0, None)];
    let mut queue = VecDeque::from([(0, start)]);
    let path = |from: &[(usize, Option<Act>)], mut at: usize| {
        let mut path = Vec::new();
        while let (before, Some(act)) = from[at] {
            path.push(act);
            at = before;
        }
        path.reverse();
        path
    };
    while let Some((at, world)) = queue.pop_front() {
        if let Err(rule) = world.at_rest() {
            panic!("{rule}: {:?} ({} states)", path(&from, at), from.len());
        }
        for &act in acts.iter().filter(|act| world.possible(**act)) {
            let next = world.act(act).unwrap_or_else(|rule| {
                panic!(
                    "{rule}: {:?}, {act:?} ({} states)",
                    path(&from, at),
                    from.len()
                )
            });
            if seen.insert(hasher.hash_one(&next)) {
                from.push((at, Some(act)));
                assert!(from.len() < MOST_STATES, "state space no longer finite");
                queue.push_back((from.len() - 1, next));
            }
        }
    }
    println!("{} states with {left:?}", from.len());
}

#[test]
fn typed_lines() {
    explore(
        &["en"],
        Budget {
            typed: 3,
            punctuation: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            typed: 2,
            languages: 1,
            composing: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            typed: 2,
            service: 1,
            cleared: 1,
            failed: 1,
            ..Budget::default()
        },
    );
}

#[test]
fn typed_lines_in_two_languages() {
    explore(
        &["en", "ja"],
        Budget {
            typed: 2,
            languages: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en", "ja"],
        Budget {
            typed: 1,
            service: 1,
            switched: 1,
            cleared: 1,
            failed: 2,
            ..Budget::default()
        },
    );
}

#[test]
fn drafts() {
    explore(
        &["en"],
        Budget {
            revised: 3,
            closed: 1,
            failed: 2,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            revised: 2,
            withdrawn: 1,
            closed: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            revised: 2,
            closed: 1,
            languages: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            revised: 1,
            closed: 1,
            service: 1,
            switched: 1,
            failed: 2,
            ..Budget::default()
        },
    );
    explore(
        &["en", "ja"],
        Budget {
            revised: 1,
            closed: 1,
            service: 1,
            cleared: 1,
            failed: 1,
            ..Budget::default()
        },
    );
}

#[test]
fn drafts_among_typed_lines() {
    explore(
        &["en"],
        Budget {
            typed: 2,
            revised: 1,
            closed: 1,
            failed: 1,
            ..Budget::default()
        },
    );
    explore(
        &["en"],
        Budget {
            typed: 1,
            revised: 1,
            closed: 1,
            cleared: 1,
            failed: 1,
            ..Budget::default()
        },
    );
}

fn full() -> Conversation {
    let mut conversation = Conversation::new(languages("ko", &["en"]), Limits::default());
    conversation.on_event(Time::ZERO, Event::ServiceReplaced { available: true });
    conversation.on_event(Time::ZERO, Event::TranslationSwitched(true));
    conversation
}

#[test]
fn oldest_waiting_speech_gives_way_and_a_new_typed_line_is_refused() {
    let mut conversation = full();
    let mut effects = Vec::new();
    for line in 0..11 {
        effects
            .extend(conversation.on_event(Time::ZERO, Event::DraftRevised(format!("line {line}"))));
        effects.extend(conversation.on_event(Time::ZERO, Event::DraftClosed));
    }
    assert_eq!(
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Translate(_)))
            .count(),
        3
    );
    assert!(
        !effects
            .iter()
            .any(|effect| matches!(effect, Effect::GaveUp { .. }))
    );
    let typed = TypedLine::new("typed").unwrap();
    let effects = conversation.on_event(Time::ZERO, Event::Typed(typed));
    assert!(
        matches!(effects[..], [Effect::Refused(refusal)] if refusal.code() == "translation_overload")
    );
    conversation.on_event(Time::ZERO, Event::DraftRevised("one more".into()));
    let effects = conversation.on_event(Time::ZERO, Event::DraftClosed);
    assert!(effects.contains(&Effect::GaveUp {
        turn: TurnId(4),
        reason: GiveUp::Overloaded
    }));
}
