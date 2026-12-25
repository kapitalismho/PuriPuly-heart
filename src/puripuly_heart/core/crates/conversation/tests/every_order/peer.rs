use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use puripuly_base::speech::{Outcome, Recognized, Recognizer, SpeakerChange, SpeechId, Transcript};
use puripuly_base::{Channel, Piece, Seen, TargetState, Time, Turn, TurnId, Voice};
use puripuly_conversation::{Conversation, Effect, Event, GiveUp, Kind, Limits, Settings, Ticket};

use crate::common::{
    SERVICE, began, closed, conversation, ended, failure, guess, languages, recognizer, runs,
    segment, settings,
};
use crate::explore;

const LABELS: [[Option<&str>; 2]; 4] = [
    [Some("a"), Some("a")],
    [Some("a"), Some("b")],
    [Some("b"), Some("b")],
    [None, None],
];

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Job {
    turn: TurnId,
    preview: bool,
    repair: bool,
    source: Arc<str>,
    answer: Arc<str>,
    stopped: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Budget {
    speeches: u8,
    guesses: u8,
    revised: u8,
    over: u8,
    whole: u8,
    empty: u8,
    service: u8,
    switched: u8,
    languages: u8,
    cleared: u8,
    failed: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Speech {
    number: u64,
    ended: bool,
    guesses: u8,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct World {
    conversation: Conversation,
    settings: Settings,
    recognizer: Arc<Recognizer>,
    now: Time,
    left: Budget,
    jobs: BTreeMap<Ticket, Job>,
    speeches: Vec<Speech>,
    count: u64,
    closed: BTreeSet<u64>,
    history: Vec<Arc<Turn>>,
    pieces: BTreeMap<TurnId, Arc<Piece>>,
    over: BTreeSet<TurnId>,
    whole: BTreeSet<Arc<str>>,
    known: BTreeSet<Arc<str>>,
    banned: BTreeSet<Arc<str>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Begin,
    End,
    Guess(usize),
    Close(usize),
    Empty,
    Revise(u64, usize),
    Over(TurnId),
    Whole(TurnId),
    Answer(usize),
    Fail(usize),
    ReplaceService,
    LoseService,
    Switch,
    ChangeLanguages,
    Clear,
    Stop,
    Sleep,
}

impl World {
    fn new(provider: &str, left: Budget) -> Self {
        let settings = settings(&["en"]);
        let limits = Limits {
            running: 2,
            waiting: 1,
            pieces: 2,
        };
        Self {
            conversation: conversation(&settings, limits),
            settings,
            recognizer: recognizer(provider, "en"),
            now: Time::ZERO,
            left,
            jobs: BTreeMap::new(),
            speeches: Vec::new(),
            count: 0,
            closed: BTreeSet::new(),
            history: Vec::new(),
            pieces: BTreeMap::new(),
            over: BTreeSet::new(),
            whole: BTreeSet::new(),
            known: BTreeSet::new(),
            banned: BTreeSet::new(),
        }
    }

    fn corrects(&self) -> bool {
        &*self.recognizer.provider == "elevenlabs_scribe"
    }

    fn local(&self) -> bool {
        self.recognizer.provider.starts_with("local_")
    }

    fn send(&mut self, event: Event) -> Result<(), String> {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    for entry in &*request.context {
                        for translation in &entry.translations {
                            if !self.known.contains(&translation.text) {
                                return Err("the context has text nobody asked for".to_owned());
                            }
                            let before = self
                                .history
                                .iter()
                                .find(|turn| *turn.source.text == *entry.source.text.trim());
                            if request.kind == Kind::Continuation
                                && before.is_some_and(|turn| Some(turn) == self.history.last())
                                && !self.whole.contains(&translation.text)
                            {
                                return Err("a continuation has text nobody saw".to_owned());
                            }
                        }
                    }
                    let answer = format!("{}#{:?}", request.source.text, request.ticket).into();
                    let job = Job {
                        turn: request.turn,
                        preview: request.kind == Kind::Preview,
                        repair: request.kind == Kind::Repair,
                        source: request.source.text,
                        answer,
                        stopped: false,
                    };
                    self.jobs.insert(request.ticket, job);
                }
                Effect::StopTranslation(ticket) => {
                    if let Some(job) = self.jobs.get_mut(&ticket) {
                        job.stopped = true;
                    }
                }
                Effect::Turn(turn) => self.record(turn)?,
                Effect::Withdrawn(turn) => self.history.retain(|known| known.id != turn),
                Effect::Piece(piece) => self.show(piece)?,
                Effect::PieceGone(piece) => {
                    if self.pieces.remove(&piece).is_none() {
                        return Err("a piece left before it was shown".to_owned());
                    }
                }
                Effect::PieceFrozen { .. }
                | Effect::PiecesStopped
                | Effect::EarlyUseful(..)
                | Effect::Originals(_)
                | Effect::OriginalsTranslated(..)
                | Effect::Failed { .. }
                | Effect::GaveUp { .. } => {}
                Effect::Admitted(_)
                | Effect::Refused(_)
                | Effect::Typing(..)
                | Effect::Holding(_) => {
                    return Err("the other side's words became the user's".to_owned());
                }
            }
        }
        if self.jobs.values().filter(|job| !job.stopped).count() > if self.local() { 12 } else { 2 }
        {
            return Err("too many pieces are translated at once".to_owned());
        }
        if self
            .conversation
            .next_wake()
            .is_some_and(|wake| wake <= self.now)
        {
            return Err("time stands still".to_owned());
        }
        let words = self.words();
        if words.len() != words.iter().collect::<BTreeSet<_>>().len() {
            return Err("words are in the history twice".to_owned());
        }
        Ok(())
    }

    fn words(&self) -> Vec<Arc<str>> {
        let lines = self.history.iter().map(|turn| turn.source.text.clone());
        lines
            .flat_map(|line| line.split_whitespace().map(Arc::from).collect::<Vec<_>>())
            .collect()
    }

    fn cut_off(&mut self, event: Event) -> Result<(), String> {
        let mut words: BTreeSet<Arc<str>> = self.words().into_iter().collect();
        let repairs = self.jobs.values().filter(|job| job.repair && !job.stopped);
        for speech in self.closed.iter().filter(|_| self.corrects()) {
            let word = format!("w{speech}");
            if repairs.clone().any(|job| job.source.contains(&word)) {
                words.extend([format!("{word}a").into(), format!("{word}b.").into()]);
            }
        }
        self.closed.clear();
        self.send(event)?;
        if words.is_subset(&self.words().into_iter().collect()) {
            Ok(())
        } else {
            Err("words of an unfinished correction were lost".to_owned())
        }
    }

    fn record(&mut self, turn: Arc<Turn>) -> Result<(), String> {
        if let TargetState::Ready(text) = &turn.targets[0].state {
            self.fits(&turn.source.text, text)?;
        }
        let place = |id: TurnId| self.history.iter().position(|known| known.id == id);
        match (place(turn.id), turn.after.and_then(place)) {
            (Some(known), _) => self.history[known] = turn,
            (None, Some(before)) => self.history.insert(before + 1, turn),
            (None, None) => self.history.push(turn),
        }
        let spoken: Vec<&str> = self
            .history
            .iter()
            .flat_map(|turn| turn.source.text.split_whitespace())
            .collect();
        if spoken.is_sorted() {
            Ok(())
        } else {
            Err("the lines are not in the order they were spoken".to_owned())
        }
    }

    fn show(&mut self, piece: Arc<Piece>) -> Result<(), String> {
        if let Some(text) = &piece.translation {
            self.fits(&piece.source.text, text)?;
        }
        let gone = |id: &TurnId| self.over.contains(id);
        if self.corrects() && (gone(&piece.id) || piece.needs.iter().any(gone)) {
            return Err("a piece that is over came back".to_owned());
        }
        if piece.preview && matches!(piece.voice, Voice::Known { .. }) && !self.corrects() {
            return Err("an early piece has a speaker".to_owned());
        }
        self.over.remove(&piece.id);
        for id in &piece.absorbs {
            self.pieces.remove(id);
        }
        self.pieces.insert(piece.id, piece);
        Ok(())
    }

    fn fits(&self, source: &str, translation: &Arc<str>) -> Result<(), String> {
        if self.banned.contains(translation) {
            return Err("old text appeared".to_owned());
        }
        if translation.split('#').next().map(str::trim) != Some(source.trim()) {
            return Err("a translation belongs to other text".to_owned());
        }
        Ok(())
    }

    fn transcript(&self, number: u64, labels: usize) -> Transcript {
        let text = format!("w{number}a w{number}b.");
        Transcript {
            speakers: if self.corrects() {
                runs(&text, &LABELS[labels])
            } else {
                Arc::default()
            },
            text: text.into(),
            ..Transcript::default()
        }
    }
}

impl crate::World for World {
    type Act = Act;

    fn acts(&self) -> Vec<Act> {
        let left = &self.left;
        let speaking = self.speeches.last().filter(|speech| !speech.ended);
        let ended = self.speeches.first().filter(|speech| speech.ended);
        let mut acts = Vec::new();
        let mut allow = |allowed: bool, act: Act| {
            if allowed {
                acts.push(act);
            }
        };
        allow(
            left.speeches > 0 && speaking.is_none() && self.speeches.len() < 2,
            Act::Begin,
        );
        allow(speaking.is_some(), Act::End);
        for (index, speech) in self.speeches.iter().enumerate() {
            allow(
                left.guesses > 0 && speech.guesses < if self.local() { 1 } else { 2 },
                Act::Guess(index),
            );
        }
        let labels = if self.corrects() { LABELS.len() } else { 1 };
        for label in 0..labels {
            allow(ended.is_some(), Act::Close(label));
        }
        allow(left.empty > 0 && ended.is_some(), Act::Empty);
        if self.corrects() && left.revised > 0 {
            for speech in &self.closed {
                for label in 0..labels {
                    allow(true, Act::Revise(*speech, label));
                }
            }
        }
        for (id, piece) in &self.pieces {
            allow(left.over > 0 && !self.over.contains(id), Act::Over(*id));
            allow(
                left.whole > 0 && !self.over.contains(id) && piece.translation.is_some(),
                Act::Whole(*id),
            );
        }
        for (index, job) in self.jobs.values().enumerate() {
            allow(true, Act::Answer(index));
            allow(left.failed > 0 && !job.stopped, Act::Fail(index));
        }
        allow(left.service > 0, Act::ReplaceService);
        allow(left.service > 0, Act::LoseService);
        allow(left.switched > 0, Act::Switch);
        allow(left.languages > 0, Act::ChangeLanguages);
        allow(left.cleared > 0, Act::Clear);
        allow(left.cleared > 0, Act::Stop);
        allow(self.conversation.next_wake().is_some(), Act::Sleep);
        acts
    }

    fn act(&mut self, act: Act) -> Result<(), String> {
        let id = |number: u64| segment(Channel::Peer, number);
        let event = match act {
            Act::Begin => {
                self.left.speeches -= 1;
                self.count += 1;
                self.speeches.push(Speech {
                    number: self.count,
                    ended: false,
                    guesses: 0,
                });
                began(id(self.count), &self.recognizer, self.now)
            }
            Act::End => {
                let speech = self.speeches.last_mut().expect("someone speaks");
                speech.ended = true;
                ended(id(speech.number), self.now)
            }
            Act::Guess(index) => {
                self.left.guesses -= 1;
                let speech = &mut self.speeches[index];
                speech.guesses += 1;
                let number = speech.number;
                let text = if speech.guesses == 1 {
                    format!("w{number}a")
                } else {
                    format!("w{number}a w{number}b")
                };
                guess(id(number), &self.recognizer, &text, 0, false, self.now)
            }
            Act::Close(labels) => {
                let speech = self.speeches.remove(0);
                self.closed.insert(speech.number);
                let words = Outcome::Final(self.transcript(speech.number, labels));
                closed(id(speech.number), &self.recognizer, words, self.now)
            }
            Act::Empty => {
                self.left.empty -= 1;
                let speech = self.speeches.remove(0);
                closed(
                    id(speech.number),
                    &self.recognizer,
                    Outcome::Empty,
                    self.now,
                )
            }
            Act::Revise(number, labels) => {
                self.left.revised -= 1;
                Event::Recognized(Recognized::Speakers(SpeakerChange::Revised {
                    speech: SpeechId::Segment(id(number)),
                    speakers: self.transcript(number, labels).speakers,
                }))
            }
            Act::Over(piece) => {
                self.left.over -= 1;
                self.over.insert(piece);
                Event::Seen {
                    piece,
                    seen: Seen::Over,
                }
            }
            Act::Whole(piece) => {
                self.left.whole -= 1;
                let text = self.pieces[&piece].translation.clone();
                let text = text.expect("only translations are read");
                self.whole.insert(text.clone());
                Event::Seen {
                    piece,
                    seen: Seen::Whole(text),
                }
            }
            Act::Answer(index) | Act::Fail(index) => {
                let ticket = *self.jobs.keys().nth(index).expect("the request is open");
                let job = self.jobs.remove(&ticket).expect("the request is open");
                let result = if matches!(act, Act::Fail(_)) {
                    self.left.failed -= 1;
                    Err(failure())
                } else {
                    if job.stopped {
                        self.banned.insert(job.answer.clone());
                    } else if !job.preview {
                        self.known.insert(job.answer.clone());
                    }
                    Ok(job.answer)
                };
                Event::Answered { ticket, result }
            }
            Act::ReplaceService | Act::LoseService => {
                self.left.service -= 1;
                Event::ServiceReplaced((act == Act::ReplaceService).then_some(SERVICE))
            }
            Act::Switch => {
                self.left.switched -= 1;
                self.settings.translating = !self.settings.translating;
                Event::Configured(Arc::new(self.settings.clone()))
            }
            Act::ChangeLanguages => {
                self.left.languages -= 1;
                self.settings.peer = languages("en", &["ja"]);
                return self.cut_off(Event::Configured(Arc::new(self.settings.clone())));
            }
            Act::Clear | Act::Stop => {
                self.left.cleared -= 1;
                self.speeches.clear();
                if act == Act::Clear {
                    self.known.clear();
                    return self.cut_off(Event::Cleared);
                }
                return self.cut_off(Event::Stopped(Channel::Peer));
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
        for speech in &self.closed {
            for part in ["a", "b"] {
                let word = format!("w{speech}{part}");
                let mut lines = self.history.iter().filter(|turn| {
                    let pending = turn.targets[0].state == TargetState::Pending;
                    !pending && turn.source.text.contains(&word)
                });
                if lines.next().is_none() || lines.next().is_some() {
                    return Err("words were lost or shown twice".to_owned());
                }
            }
        }
        Ok(())
    }
}

fn heard(provider: &str, left: Budget) {
    let name = format!("{provider} {left:?}");
    explore(&name, World::new(provider, left));
}

#[test]
fn pieces_of_a_service_that_joins() {
    let none = Budget::default();
    for change in [
        Budget { guesses: 2, ..none },
        Budget {
            guesses: 1,
            over: 1,
            ..none
        },
        Budget {
            guesses: 1,
            whole: 1,
            ..none
        },
        Budget {
            guesses: 1,
            empty: 1,
            ..none
        },
        Budget {
            guesses: 1,
            service: 1,
            ..none
        },
        Budget {
            guesses: 1,
            switched: 1,
            ..none
        },
        Budget {
            guesses: 1,
            cleared: 1,
            ..none
        },
        Budget {
            guesses: 2,
            over: 1,
            languages: 1,
            ..none
        },
        Budget { failed: 1, ..none },
    ] {
        heard(
            "soniox",
            Budget {
                speeches: 2,
                ..change
            },
        );
    }
}

#[test]
fn pieces_whose_speakers_are_corrected() {
    let none = Budget::default();
    for change in [
        Budget { revised: 2, ..none },
        Budget {
            revised: 1,
            over: 1,
            ..none
        },
        Budget {
            revised: 1,
            guesses: 1,
            over: 1,
            ..none
        },
        Budget {
            revised: 1,
            failed: 1,
            ..none
        },
        Budget {
            revised: 2,
            cleared: 1,
            ..none
        },
        Budget {
            revised: 2,
            languages: 1,
            ..none
        },
        Budget {
            revised: 1,
            guesses: 2,
            over: 1,
            languages: 1,
            ..none
        },
    ] {
        heard(
            "elevenlabs_scribe",
            Budget {
                speeches: 1,
                ..change
            },
        );
    }
    heard(
        "elevenlabs_scribe",
        Budget {
            speeches: 2,
            revised: 1,
            ..none
        },
    );
}

#[test]
fn pieces_of_a_model_on_this_computer() {
    let none = Budget::default();
    for change in [
        Budget {
            guesses: 2,
            over: 1,
            ..none
        },
        Budget {
            guesses: 1,
            empty: 1,
            ..none
        },
        Budget {
            guesses: 1,
            service: 1,
            ..none
        },
        Budget {
            guesses: 1,
            switched: 1,
            ..none
        },
        Budget {
            guesses: 1,
            cleared: 1,
            ..none
        },
        Budget {
            guesses: 2,
            over: 1,
            languages: 1,
            ..none
        },
        Budget { failed: 1, ..none },
    ] {
        heard(
            "local_cohere_nano",
            Budget {
                speeches: 2,
                ..change
            },
        );
    }
}

impl World {
    fn follow(&mut self, acts: &[Act]) {
        for act in acts {
            crate::World::act(self, *act).unwrap();
        }
    }

    fn hear(&mut self, text: &str, speakers: &[Option<&str>]) {
        let speech = self.speeches.remove(0);
        let words = Outcome::Final(Transcript {
            text: text.into(),
            speakers: runs(text, speakers),
            ..Transcript::default()
        });
        let id = segment(Channel::Peer, speech.number);
        self.send(closed(id, &self.recognizer, words, self.now))
            .unwrap();
    }

    fn correct(&mut self, text: &str, speakers: &[Option<&str>]) {
        self.send(Event::Recognized(Recognized::Speakers(
            SpeakerChange::Revised {
                speech: SpeechId::Segment(segment(Channel::Peer, 1)),
                speakers: runs(text, speakers),
            },
        )))
        .unwrap();
    }

    fn answer(&mut self, source: &str) {
        let asked = |job: &Job| !job.stopped && &*job.source == source;
        let index = self.jobs.values().position(asked).expect("it was asked");
        self.follow(&[Act::Answer(index)]);
    }

    fn endings(&self) -> Vec<(&str, &TargetState)> {
        let lines = self.history.iter();
        lines
            .map(|turn| (&*turn.source.text, &turn.targets[0].state))
            .collect()
    }

    fn lines(&self) -> Vec<&str> {
        let lines = self.history.iter();
        lines.map(|turn| &*turn.source.text).collect()
    }
}

#[test]
fn a_line_that_replaces_others_holds_back_the_line_after_it() {
    let budget = Budget {
        speeches: 1,
        ..Budget::default()
    };
    let mut world = World::new("elevenlabs_scribe", budget);
    let text = "w1a w1b w1c.";
    let [a, b, c] = [Some("a"), Some("b"), Some("c")];
    world.follow(&[Act::Begin, Act::End]);
    world.hear(text, &[a, b, b]);
    world.answer("w1a ");
    world.answer("w1b w1c.");
    world.correct(text, &[b, b, b]);
    world.correct(text, &[a, a, c]);
    world.answer("w1c.");
    world.answer("w1a w1b ");
    assert_eq!(world.lines(), ["w1a w1b", "w1c."]);
}

#[test]
fn a_sentence_of_punctuation_takes_its_early_piece_away() {
    for ending in ["...", " ？！ "] {
        let budget = Budget {
            speeches: 2,
            guesses: 1,
            ..Budget::default()
        };
        let mut world = World::new("soniox", budget);
        world.follow(&[Act::Begin, Act::Guess(0), Act::Sleep, Act::End]);
        world.answer("w1a");
        assert_eq!(world.pieces.len(), 1);
        world.hear(ending, &[]);
        assert!(world.pieces.is_empty(), "{ending}");
        assert!(world.jobs.is_empty(), "{ending}");
        world.follow(&[Act::Begin, Act::End]);
        world.hear("w2a w2b", &[]);
        world.answer("w2a w2b");
        assert_eq!(world.lines(), ["w2a w2b"]);
    }
}

#[test]
fn speech_does_not_join_across_a_line_that_was_not_translated() {
    let budget = Budget {
        speeches: 3,
        guesses: 1,
        switched: 2,
        ..Budget::default()
    };
    let mut world = World::new("soniox", budget);
    world.follow(&[Act::Begin, Act::End]);
    world.hear("w1a w1b", &[]);
    world.follow(&[Act::Switch, Act::Begin, Act::End]);
    world.hear("w2a w2b", &[]);
    world.follow(&[Act::Switch, Act::Begin, Act::Guess(0), Act::End]);
    world.hear("w3a w3b", &[]);
    world.answer("w1a w1b");
    world.answer("w3a w3b");
    assert_eq!(world.lines(), ["w1a w1b", "w2a w2b", "w3a w3b"]);
}

#[test]
fn words_appear_although_their_early_piece_left_after_the_languages_changed() {
    let budget = Budget {
        speeches: 1,
        guesses: 2,
        languages: 1,
        over: 1,
        ..Budget::default()
    };
    let mut world = World::new("elevenlabs_scribe", budget);
    world.follow(&[Act::Begin, Act::Guess(0), Act::Sleep]);
    world.answer("w1a");
    let early = *world.pieces.keys().next().expect("an early piece");
    world.follow(&[
        Act::ChangeLanguages,
        Act::Guess(0),
        Act::Over(early),
        Act::End,
    ]);
    world.hear("w1a w1b.", &[Some("a"), Some("a")]);
    world.answer("w1a w1b.");
    let shown = world
        .pieces
        .values()
        .filter(|piece| !world.over.contains(&piece.id));
    let shown: Vec<_> = shown.map(|piece| &*piece.source.text).collect();
    assert_eq!(shown, ["w1a w1b."]);
}

#[test]
fn a_corrected_speaker_does_not_bring_up_words_spoken_while_captions_were_off() {
    let shown_again = |captions: bool, later: u64, speakers: [Option<&str>; 2]| {
        let mut world = World::new(
            "elevenlabs_scribe",
            Budget {
                speeches: 1,
                ..Budget::default()
            },
        );
        let show = |world: &mut World, captions| {
            world.settings.captions = captions;
            let settings = Arc::new(world.settings.clone());
            world.send(Event::Configured(settings)).unwrap();
        };
        show(&mut world, captions);
        world.follow(&[Act::Begin, Act::End]);
        world.hear("w1a w1b.", &[Some("a"), Some("a")]);
        world.answer("w1a w1b.");
        world.pieces.clear();
        show(&mut world, true);
        world.now = world.now.after(later);
        world.correct("w1a w1b.", &speakers);
        if speakers[0] != speakers[1] {
            world.answer("w1a ");
            world.answer("w1b.");
            assert_eq!(world.lines(), ["w1a", "w1b."]);
        }
        world.pieces.len()
    };
    let [a, b] = [Some("a"), Some("b")];
    assert_eq!(shown_again(true, 0, [b, b]), 1);
    assert_eq!(shown_again(false, 0, [b, b]), 0);
    assert_eq!(shown_again(true, 8_000, [a, b]), 2);
    assert_eq!(shown_again(false, 7_999, [a, b]), 2);
    assert_eq!(shown_again(false, 8_000, [a, b]), 0);
}

#[test]
fn an_unfinished_correction_leaves_the_lines_as_they_were_when_the_languages_change() {
    let text = "w1a w1b w1c.";
    let corrected = || {
        let budget = Budget {
            speeches: 1,
            languages: 1,
            ..Budget::default()
        };
        let mut world = World::new("elevenlabs_scribe", budget);
        world.follow(&[Act::Begin, Act::End]);
        world
    };

    let mut world = corrected();
    world.hear(text, &[Some("a"), Some("a"), Some("a")]);
    world.correct(text, &[Some("a"), Some("b"), Some("c")]);
    world.answer("w1a ");
    world.answer("w1b ");
    world.correct(text, &[Some("a"), Some("a"), Some("c")]);
    world.answer("w1c.");
    world.follow(&[Act::ChangeLanguages]);
    assert_eq!(world.lines(), ["w1a", "w1b", "w1c."]);

    let mut world = corrected();
    world.hear(text, &[Some("a"), Some("a"), Some("b")]);
    world.answer("w1a w1b ");
    world.answer("w1c.");
    world.correct(text, &[Some("b"), Some("b"), Some("b")]);
    world.correct(text, &[Some("a"), Some("b"), Some("b")]);
    world.answer("w1b w1c.");
    world.follow(&[Act::ChangeLanguages]);
    assert_eq!(world.lines(), ["w1a w1b", "w1c."]);
}

#[test]
fn words_of_a_correction_that_is_cut_off_stay_in_the_history_once() {
    let text = "w1a w1b w1c.";
    let [a, b] = [Some("a"), Some("b")];
    for cut in [Act::ChangeLanguages, Act::Stop, Act::Clear] {
        let begun = |speakers: [Option<&str>; 3]| {
            let budget = Budget {
                speeches: 1,
                languages: 1,
                cleared: 1,
                ..Budget::default()
            };
            let mut world = World::new("elevenlabs_scribe", budget);
            world.follow(&[Act::Begin, Act::End]);
            world.hear(text, &speakers);
            world
        };
        let after = |mut world: World, lines: &[(&str, bool)]| {
            let shown = world.pieces.clone();
            world.follow(&[cut]);
            let endings: Vec<_> = world.endings();
            let endings: Vec<_> = endings
                .iter()
                .map(|(line, state)| (*line, matches!(state, TargetState::Ready(_))))
                .collect();
            assert_eq!(endings, lines, "{cut:?}");
            assert_eq!(world.pieces, shown);
        };

        let mut world = begun([a, a, a]);
        world.answer(text);
        world.correct(text, &[a, a, b]);
        let mut other = world.clone();
        world.answer("w1a w1b ");
        after(world, &[("w1a w1b", true), ("w1c.", false)]);

        other.answer("w1c.");
        assert_eq!(other.lines(), [text]);
        after(other, &[(text, true)]);

        let mut world = begun([a, b, a]);
        world.answer("w1b ");
        world.answer("w1c.");
        world.correct(text, &[a, b, b]);
        after(world, &[("w1a", false), ("w1b", true), ("w1c.", false)]);

        let mut world = begun([a, b, a]);
        world.answer("w1b ");
        world.answer("w1c.");
        world.correct(text, &[a, a, b]);
        after(world, &[("w1a w1b", false), ("w1c.", true)]);
    }
}

#[test]
fn the_oldest_of_nine_waiting_sentences_is_not_translated() {
    let service = recognizer("local_cohere_nano", "en");
    let settings = Settings {
        concurrency: 1,
        ..settings(&["en"])
    };
    let mut conversation = conversation(&settings, Limits::default());
    let mut effects = Vec::new();
    for number in 1..=10 {
        let id = segment(Channel::Peer, number);
        let at = Time(number * 100);
        let words = Outcome::Final(Transcript {
            text: format!("Line {number} is over.").into(),
            ..Transcript::default()
        });
        for event in [
            began(id, &service, at),
            ended(id, at),
            closed(id, &service, words, at),
        ] {
            effects.extend(conversation.on_event(at, event));
        }
        let gave_up = effects.iter().filter_map(|effect| match effect {
            Effect::GaveUp { turn, reason, .. } => Some((*turn, *reason)),
            _ => None,
        });
        let expected = if number == 10 {
            vec![(TurnId(2), GiveUp::Overloaded)]
        } else {
            Vec::new()
        };
        assert_eq!(gave_up.collect::<Vec<_>>(), expected, "{number}");
    }
    let asked = effects.iter().filter_map(|effect| match effect {
        Effect::Translate(request) => Some(&*request.source.text),
        _ => None,
    });
    let asked: Vec<_> = asked.collect();
    assert_eq!(asked, ["Line 1 is over."]);
}
