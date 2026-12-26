use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::speech::{Outcome, Recognizer};
use puripuly_base::{Channel, TargetState, Time, Turn, TurnId, TurnPhase};
use puripuly_conversation::{
    Conversation, Effect, Event, GiveUp, Limits, Service, Settings, Ticket, TypedLine, TypingReason,
};

use crate::common::{
    SERVICE, began, closed, conversation, ended, failure, guess, languages, recognizer, said,
    segment, settings,
};
use crate::explore;

const INSISTING: Service = Service {
    insists: true,
    slots: None,
};
const LONGEST_WAIT_MS: u64 = 12_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Job {
    turn: TurnId,
    answer: Arc<str>,
    until: Time,
    revoked: bool,
    stopped: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Speech {
    number: u64,
    ended: bool,
    early: u8,
    text: String,
    dropped: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Budget {
    typed: u8,
    punctuation: u8,
    speeches: u8,
    early: u8,
    guesses: u8,
    empty: u8,
    languages: u8,
    service: u8,
    switched: u8,
    cleared: u8,
    stopped: u8,
    composing: u8,
    failed: u8,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct World {
    conversation: Conversation,
    settings: Settings,
    insists: bool,
    recognizer: Arc<Recognizer>,
    now: Time,
    left: Budget,
    jobs: BTreeMap<Ticket, Job>,
    held: BTreeSet<Arc<str>>,
    banned: BTreeSet<Arc<str>>,
    screen: BTreeMap<TurnId, Arc<Turn>>,
    closed_at: BTreeMap<TurnId, Time>,
    gone: BTreeSet<TurnId>,
    typing: BTreeSet<TypingReason>,
    speeches: Vec<Speech>,
    count: u64,
    spoken: BTreeSet<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Type(&'static str),
    Begin,
    End,
    Early,
    Guess,
    Finish,
    Punctuate,
    Empty,
    Answer(usize),
    Fail(usize),
    ChangeLanguages,
    ReplaceService(Option<Service>),
    Switch,
    Clear,
    Stop,
    Compose(bool),
    Sleep,
}

fn bare(text: &str) -> String {
    text.replace('.', "")
}

impl World {
    fn new(provider: &str, targets: &[&str], left: Budget) -> Self {
        let settings = settings(targets);
        let limits = Limits {
            running: 2,
            waiting: 1,
            pieces: 2,
        };
        Self {
            conversation: conversation(&settings, limits),
            settings,
            insists: false,
            recognizer: recognizer(provider, "ko"),
            now: Time::ZERO,
            left,
            jobs: BTreeMap::new(),
            held: BTreeSet::new(),
            banned: BTreeSet::new(),
            screen: BTreeMap::new(),
            closed_at: BTreeMap::new(),
            gone: BTreeSet::new(),
            typing: BTreeSet::new(),
            speeches: Vec::new(),
            count: 0,
            spoken: BTreeSet::new(),
        }
    }

    fn insisting(left: Budget) -> Self {
        let mut world = Self::new("local_cohere_nano", &["en"], left);
        let limits = Limits {
            running: 1,
            waiting: 1,
            pieces: 1,
        };
        world.conversation = conversation(&world.settings, limits);
        let service = Event::ServiceReplaced(Some(INSISTING));
        world.conversation.on_event(Time::ZERO, service);
        world.insists = true;
        world
    }

    fn revoke(&mut self, of: impl Fn(&Job) -> bool) {
        for job in self.jobs.values_mut().filter(|job| of(job)) {
            job.revoked = true;
        }
    }

    fn configure(&mut self) -> Event {
        Event::Configured(Arc::new(self.settings.clone()))
    }

    fn forget_all(&mut self) {
        self.revoke(|_| true);
        let held = std::mem::take(&mut self.held);
        self.banned.extend(held);
        self.spoken.clear();
        for speech in &mut self.speeches {
            speech.dropped = true;
        }
    }

    fn send(&mut self, event: Event) -> Result<(), String> {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    let answer: Arc<str> = format!(
                        "{}#{:?}@{}",
                        request.source.text, request.ticket, request.target
                    )
                    .into();
                    for entry in &*request.context {
                        for translation in &entry.translations {
                            let shown = self.screen.values().any(|turn| {
                                turn.targets.iter().any(|target| {
                                    target.state == TargetState::Ready(translation.text.clone())
                                })
                            });
                            if !shown && !self.held.contains(&translation.text) {
                                return Err("the context has text nobody saw".to_owned());
                            }
                        }
                    }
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
                | Effect::Holding(_)
                | Effect::EarlyUseful(..)
                | Effect::Originals(_)
                | Effect::OriginalsTranslated(..)
                | Effect::PiecesStopped
                | Effect::Failed { .. }
                | Effect::GaveUp { .. } => {}
                Effect::Piece(_) | Effect::PieceFrozen { .. } | Effect::PieceGone(_) => {
                    return Err("the user's words went to the other side".to_owned());
                }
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
        if busy.len() > 3 {
            return Err("too many turns are translated at once".to_owned());
        }
        if self
            .conversation
            .next_wake()
            .is_some_and(|wake| wake <= self.now)
        {
            return Err("time stands still".to_owned());
        }
        self.nothing_waits_for_good()?;
        self.in_order()
    }

    fn nothing_waits_for_good(&self) -> Result<(), String> {
        let wake = self.conversation.next_wake();
        let mut typed_before = false;
        for turn in self.screen.values().filter(|turn| !turn.settled()) {
            let held = turn.typed() && std::mem::replace(&mut typed_before, true);
            let Some(closed) = self.closed_at.get(&turn.id).filter(|_| !held) else {
                continue;
            };
            let asked = self
                .jobs
                .values()
                .any(|job| job.turn == turn.id && !job.stopped);
            if !asked && wake.is_none_or(|wake| wake > closed.after(LONGEST_WAIT_MS)) {
                return Err("a closed line waits for nothing".to_owned());
            }
        }
        Ok(())
    }

    fn show(&mut self, turn: Arc<Turn>) -> Result<(), String> {
        let before = self.screen.get(&turn.id);
        if self.gone.contains(&turn.id) || before.is_some_and(|before| before.settled()) {
            return Err("a finished turn changed".to_owned());
        }
        let pending = |target: &puripuly_base::Target| target.state == TargetState::Pending;
        let result = turn.settled() || !turn.targets.iter().all(pending);
        let mut others = self.screen.values();
        if turn.typed()
            && result
            && others.any(|other| other.typed() && other.id < turn.id && !other.settled())
        {
            return Err("a later line overtook an earlier one".to_owned());
        }
        if before.is_some_and(|before| bare(&before.source.text) != bare(&turn.source.text)) {
            self.revoke(|job| {
                job.turn == turn.id
                    && !bare(&job.answer).starts_with(&format!("{}#", bare(&turn.source.text)))
            });
        }
        for target in &turn.targets {
            if let TargetState::Ready(text) = &target.state {
                if self.banned.contains(text) {
                    return Err("old text appeared".to_owned());
                }
                if !bare(text).starts_with(&format!("{}#", bare(&turn.source.text)))
                    || !text.ends_with(&*target.language)
                {
                    return Err("a translation belongs to other text".to_owned());
                }
                self.held.remove(text);
            }
        }
        if turn.phase != TurnPhase::Open {
            self.closed_at.entry(turn.id).or_insert(self.now);
        }
        self.screen.insert(turn.id, turn);
        Ok(())
    }

    fn places(&self, speech: u64) -> Vec<TurnId> {
        let word = format!("w{speech}");
        self.screen
            .values()
            .filter(|turn| !turn.typed() && turn.source.text.contains(&word))
            .map(|turn| turn.id)
            .collect()
    }

    fn in_order(&self) -> Result<(), String> {
        let places: Vec<TurnId> = (1..=self.count)
            .flat_map(|speech| self.places(speech))
            .collect();
        if places.is_sorted() {
            Ok(())
        } else {
            Err("speech is not in the order it was spoken".to_owned())
        }
    }

    fn close(&mut self, outcome: Outcome) -> Event {
        let speech = self.speeches.remove(0);
        if matches!(outcome, Outcome::Final(_)) && !speech.dropped {
            self.spoken.insert(speech.number);
        }
        closed(
            segment(Channel::Own, speech.number),
            &self.recognizer,
            outcome,
            self.now,
        )
    }
}

impl crate::World for World {
    type Act = Act;

    fn acts(&self) -> Vec<Act> {
        let left = &self.left;
        let speaking = self.speeches.last().filter(|speech| !speech.ended);
        let ended = self.speeches.first().filter(|speech| speech.ended);
        let local = self.recognizer.provider.starts_with("local_");
        let mut acts = Vec::new();
        let mut allow = |allowed: bool, act: Act| {
            if allowed {
                acts.push(act);
            }
        };
        allow(left.punctuation > 0, Act::Type("..."));
        allow(left.typed > 0, Act::Type("typed"));
        allow(
            left.speeches > 0 && speaking.is_none() && self.speeches.len() < 2,
            Act::Begin,
        );
        allow(speaking.is_some(), Act::End);
        allow(
            left.early > 0 && speaking.is_some() && self.speeches.len() == 1,
            Act::Early,
        );
        allow(
            left.guesses > 0 && !local && !self.speeches.is_empty(),
            Act::Guess,
        );
        allow(ended.is_some(), Act::Finish);
        allow(ended.is_some_and(|speech| speech.early > 0), Act::Punctuate);
        allow(left.empty > 0 && ended.is_some(), Act::Empty);
        for (index, job) in self.jobs.values().enumerate() {
            allow(true, Act::Answer(index));
            allow(left.failed > 0 && !job.revoked, Act::Fail(index));
        }
        allow(left.languages > 0, Act::ChangeLanguages);
        for service in [Some(SERVICE), Some(INSISTING), None] {
            let known = self.insists || service != Some(INSISTING);
            allow(left.service > 0 && known, Act::ReplaceService(service));
        }
        allow(left.switched > 0, Act::Switch);
        allow(left.cleared > 0, Act::Clear);
        allow(left.stopped > 0, Act::Stop);
        allow(left.composing > 0, Act::Compose(true));
        allow(left.composing > 0, Act::Compose(false));
        allow(self.conversation.next_wake().is_some(), Act::Sleep);
        acts
    }

    fn act(&mut self, act: Act) -> Result<(), String> {
        let event = match act {
            Act::Type(text) => {
                if text == "..." {
                    self.left.punctuation -= 1;
                } else {
                    self.left.typed -= 1;
                }
                Event::Typed(TypedLine::new(text).expect("every line has characters"))
            }
            Act::Begin => {
                self.left.speeches -= 1;
                self.count += 1;
                self.speeches.push(Speech {
                    number: self.count,
                    ended: false,
                    early: 0,
                    text: String::new(),
                    dropped: false,
                });
                began(
                    segment(Channel::Own, self.count),
                    &self.recognizer,
                    self.now,
                )
            }
            Act::End => {
                let speech = self.speeches.last_mut().expect("someone speaks");
                speech.ended = true;
                ended(segment(Channel::Own, speech.number), self.now)
            }
            Act::Early => {
                self.left.early -= 1;
                let speech = self.speeches.last_mut().expect("someone speaks");
                speech.early += 1;
                let text = format!("w{} e{}", speech.number, speech.early);
                let id = segment(Channel::Own, speech.number);
                guess(id, &self.recognizer, &text, 0, true, self.now)
            }
            Act::Guess => {
                self.left.guesses -= 1;
                let speech = self.speeches.first_mut().expect("a speech is known");
                if speech.text.is_empty() {
                    speech.text = format!("w{}", speech.number);
                } else {
                    speech.text += " more";
                }
                let id = segment(Channel::Own, speech.number);
                let settled = speech.text.len();
                guess(id, &self.recognizer, &speech.text, settled, false, self.now)
            }
            Act::Finish => {
                let speech = &self.speeches[0];
                let text = if speech.text.is_empty() {
                    format!("w{}", speech.number)
                } else {
                    speech.text.clone()
                };
                self.close(Outcome::Final(said(&text)))
            }
            Act::Punctuate => {
                let speech = &self.speeches[0];
                let text = format!("w{} e{}.", speech.number, speech.early);
                self.close(Outcome::Final(said(&text)))
            }
            Act::Empty => {
                self.left.empty -= 1;
                self.close(Outcome::Empty)
            }
            Act::Answer(index) | Act::Fail(index) => {
                let ticket = *self.jobs.keys().nth(index).expect("the request is open");
                let job = self.jobs.remove(&ticket).expect("the request is open");
                let result = if matches!(act, Act::Fail(_)) {
                    self.left.failed -= 1;
                    Err(failure())
                } else {
                    if job.revoked || job.stopped || job.until <= self.now {
                        self.banned.insert(job.answer.clone());
                    } else {
                        self.held.insert(job.answer.clone());
                    }
                    Ok(job.answer)
                };
                Event::Answered { ticket, result }
            }
            Act::ChangeLanguages => {
                self.left.languages -= 1;
                self.revoke(|_| true);
                let held = std::mem::take(&mut self.held);
                self.banned.extend(held);
                self.settings.own = languages("ja", &["fr"]);
                self.configure()
            }
            Act::Clear => {
                self.left.cleared -= 1;
                self.forget_all();
                Event::Cleared
            }
            Act::Stop => {
                self.left.stopped -= 1;
                self.speeches.clear();
                self.spoken.clear();
                Event::Stopped(Channel::Own)
            }
            Act::ReplaceService(service) => {
                self.left.service -= 1;
                self.revoke(|_| true);
                Event::ServiceReplaced(service)
            }
            Act::Switch => {
                self.left.switched -= 1;
                self.settings.translating = !self.settings.translating;
                self.configure()
            }
            Act::Compose(active) => {
                self.left.composing -= 1;
                Event::Composing(active)
            }
            Act::Sleep => {
                self.now = self.conversation.next_wake().expect("something waits");
                Event::Tick
            }
        };
        self.send(event)
    }

    fn at_rest(&self) -> Result<(), String> {
        if self.conversation.next_wake().is_some() || !self.speeches.is_empty() {
            return Ok(());
        }
        if !self.screen.values().all(|turn| turn.settled()) {
            return Err("a turn never finished".to_owned());
        }
        if !self.typing.is_empty() {
            return Err("the typing sign stayed on".to_owned());
        }
        for speech in &self.spoken {
            if self.places(*speech).len() != 1 {
                return Err("words were lost or shown twice".to_owned());
            }
        }
        Ok(())
    }
}

fn typed(targets: &[&str], left: Budget) {
    explore(&format!("{left:?}"), World::new("soniox", targets, left));
}

fn spoken(provider: &str, targets: &[&str], left: Budget) {
    let name = format!("{provider} {targets:?} {left:?}");
    explore(&name, World::new(provider, targets, left));
}

#[test]
fn typed_lines() {
    let none = Budget::default();
    typed(
        &["en"],
        Budget {
            typed: 3,
            punctuation: 1,
            failed: 1,
            ..none
        },
    );
    typed(
        &["en"],
        Budget {
            typed: 2,
            languages: 1,
            composing: 1,
            failed: 1,
            ..none
        },
    );
    typed(
        &["en"],
        Budget {
            typed: 2,
            service: 1,
            cleared: 1,
            failed: 1,
            ..none
        },
    );
    typed(
        &["en", "ja"],
        Budget {
            typed: 2,
            languages: 1,
            failed: 1,
            ..none
        },
    );
    typed(
        &["en", "ja"],
        Budget {
            typed: 1,
            service: 1,
            switched: 2,
            cleared: 1,
            failed: 2,
            ..none
        },
    );
}

#[test]
fn speech_in_one_language() {
    let none = Budget::default();
    let speech = Budget {
        speeches: 3,
        guesses: 1,
        failed: 1,
        ..none
    };
    spoken("soniox", &["en"], speech);
    spoken(
        "soniox",
        &["en"],
        Budget {
            speeches: 1,
            guesses: 3,
            failed: 2,
            ..none
        },
    );
    for change in [
        Budget {
            languages: 1,
            ..none
        },
        Budget { service: 1, ..none },
        Budget {
            switched: 2,
            ..none
        },
        Budget { cleared: 1, ..none },
        Budget { stopped: 1, ..none },
        Budget { empty: 1, ..none },
        Budget { typed: 1, ..none },
    ] {
        spoken(
            "soniox",
            &["en"],
            Budget {
                speeches: 2,
                guesses: 1,
                failed: 1,
                ..change
            },
        );
    }
}

#[test]
fn speech_with_early_translation() {
    let none = Budget::default();
    for change in [
        Budget { empty: 1, ..none },
        Budget { service: 1, ..none },
        Budget {
            switched: 1,
            ..none
        },
        Budget {
            languages: 1,
            ..none
        },
        Budget { cleared: 1, ..none },
        Budget { stopped: 1, ..none },
        Budget { typed: 1, ..none },
    ] {
        spoken(
            "local_cohere_nano",
            &["en"],
            Budget {
                speeches: 2,
                early: 2,
                failed: 1,
                ..change
            },
        );
    }
}

#[test]
fn speech_with_a_service_that_insists_on_its_refusal() {
    let none = Budget::default();
    let speech = Budget {
        speeches: 2,
        early: 2,
        failed: 1,
        ..none
    };
    for left in [
        Budget {
            service: 1,
            ..speech
        },
        Budget {
            speeches: 1,
            early: 1,
            typed: 1,
            service: 1,
            ..speech
        },
        Budget {
            switched: 2,
            ..speech
        },
        Budget {
            languages: 1,
            ..speech
        },
        Budget {
            stopped: 1,
            ..speech
        },
    ] {
        explore(&format!("insisting {left:?}"), World::insisting(left));
    }
}

#[test]
fn speech_in_two_languages() {
    let none = Budget::default();
    spoken(
        "soniox",
        &["en", "ja"],
        Budget {
            speeches: 2,
            failed: 1,
            ..none
        },
    );
    spoken(
        "local_cohere_nano",
        &["en", "ja"],
        Budget {
            speeches: 1,
            early: 1,
            service: 1,
            failed: 1,
            ..none
        },
    );
    spoken(
        "local_cohere_nano",
        &["en", "ja"],
        Budget {
            speeches: 1,
            early: 1,
            switched: 2,
            ..none
        },
    );
}

#[test]
fn oldest_waiting_speech_gives_way_and_a_new_typed_line_is_refused() {
    let service = recognizer("local_cohere_nano", "ko");
    let mut conversation = conversation(&settings(&["en"]), Limits::default());
    let mut say = |number: u64| {
        let id = segment(Channel::Own, number);
        let (at, later) = (Time(number * 1_000), Time(number * 1_000 + 500));
        let words = Outcome::Final(said(&format!("line {number}")));
        conversation.on_event(at, began(id, &service, at));
        conversation.on_event(at, ended(id, at));
        conversation.on_event(later, closed(id, &service, words, later))
    };
    let effects: Vec<Effect> = (1..=11).flat_map(&mut say).collect();
    let asked = |effect: &&Effect| matches!(effect, Effect::Translate(_));
    assert_eq!(effects.iter().filter(asked).count(), 3);
    let gave_up = |effect: &Effect| matches!(effect, Effect::GaveUp { .. });
    assert!(!effects.iter().any(gave_up));
    let effects = say(12);
    assert!(effects.contains(&Effect::GaveUp {
        channel: Channel::Own,
        turn: TurnId(4),
        reason: GiveUp::Overloaded
    }));
    let typed = TypedLine::new("typed").expect("the line has characters");
    let effects = conversation.on_event(Time(12_500), Event::Typed(typed));
    assert!(
        matches!(effects[..], [Effect::Refused(refusal)] if refusal.code() == "translation_overload")
    );
}
