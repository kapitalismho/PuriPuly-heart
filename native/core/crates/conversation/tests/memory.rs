use std::sync::Arc;

use puripuly_base::{
    Channel, Failure, FailureCategory, Target, TargetState, Text, Time, Turn, TurnId, TurnPhase,
};
use puripuly_conversation::{
    Conversation, Effect, Event, History, Languages, Limits, Request, TypedLine,
};

fn languages(source: &str) -> Languages {
    Languages {
        source: source.into(),
        targets: vec!["en".into()],
    }
}

struct Talk {
    conversation: Conversation,
}

impl Talk {
    fn new() -> Self {
        let mut conversation = Conversation::new(languages("ko"), Limits::default());
        conversation.on_event(Time::ZERO, Event::ServiceReplaced { available: true });
        conversation.on_event(Time::ZERO, Event::TranslationSwitched(true));
        Self { conversation }
    }

    fn ask(&mut self, at: u64, text: &str) -> Request {
        let line = TypedLine::new(text).expect("text");
        let effects = self.conversation.on_event(Time(at), Event::Typed(line));
        let request = effects.into_iter().find_map(|effect| match effect {
            Effect::Translate(request) => Some(request),
            _ => None,
        });
        request.expect("a request")
    }

    fn say(&mut self, at: u64, text: &str) -> Request {
        let request = self.ask(at, text);
        let result = Ok(format!("<{text}>").into());
        self.conversation.on_event(
            Time(at),
            Event::Answered {
                ticket: request.ticket,
                result,
            },
        );
        request
    }
}

fn sources(request: &Request) -> Vec<&str> {
    request
        .context
        .iter()
        .map(|entry| &*entry.source.text)
        .collect()
}

fn context(request: &Request) -> Vec<(&str, Vec<&str>)> {
    request
        .context
        .iter()
        .map(|entry| {
            (
                &*entry.source.text,
                entry.translations.iter().map(|text| &*text.text).collect(),
            )
        })
        .collect()
}

#[test]
fn context_holds_the_last_four_lines_of_one_minute_in_the_same_language() {
    let mut talk = Talk::new();
    assert_eq!(context(&talk.say(0, "one")), []);
    talk.say(1_000, "x");
    talk.say(2_000, "two");
    let failed = talk.ask(3_000, "three");
    let failure = Failure::new(
        "translation",
        "translate",
        "provider_error",
        FailureCategory::Provider,
    );
    talk.conversation.on_event(
        Time(3_000),
        Event::Answered {
            ticket: failed.ticket,
            result: Err(failure),
        },
    );
    let request = talk.say(59_999, "four");
    assert_eq!(
        context(&request),
        [
            ("one", vec!["<one>"]),
            ("two", vec!["<two>"]),
            ("three", vec![])
        ]
    );
    let entry = &request.context[0];
    assert_eq!(
        (
            &*entry.origin,
            entry.channel,
            &*entry.translations[0].language
        ),
        ("manual", Channel::Own, "en")
    );
    let request = talk.say(60_000, "five");
    assert_eq!(sources(&request), ["two", "three", "four"]);
    let request = talk.say(60_001, "six");
    assert_eq!(sources(&request), ["two", "three", "four", "five"]);
    talk.conversation
        .on_event(Time(60_002), Event::LanguagesChanged(languages("ja")));
    assert_eq!(context(&talk.say(60_002, "seven")), []);
    talk.conversation
        .on_event(Time(60_003), Event::LanguagesChanged(languages("ko")));
    assert_eq!(sources(&talk.say(60_003, "eight")), ["four", "five", "six"]);
    talk.conversation
        .on_event(Time(60_004), Event::TranslationSwitched(true));
    assert_eq!(context(&talk.say(60_004, "nine")), []);
}

fn turn(id: u64, typed: bool, phase: TurnPhase, states: &[TargetState]) -> Turn {
    let languages: [Arc<str>; 2] = ["en".into(), "ja".into()];
    Turn {
        id: TurnId(id),
        channel: Channel::Own,
        typed,
        source: Text {
            text: "line".into(),
            language: "ko".into(),
        },
        targets: states
            .iter()
            .zip(languages)
            .map(|(state, language)| Target {
                language,
                state: state.clone(),
            })
            .collect(),
        phase,
        started: Time::ZERO,
    }
}

#[test]
fn a_typed_line_enters_the_history_with_its_first_result() {
    let mut history = History::default();
    let ready = TargetState::Ready("answer".into());
    let pending = TargetState::Pending;
    assert!(!history.apply(
        Time(1),
        &turn(
            1,
            true,
            TurnPhase::Closed,
            &[pending.clone(), pending.clone()]
        )
    ));
    assert!(!history.apply(Time(1), &turn(9, true, TurnPhase::Complete, &[])));
    assert!(history.apply(
        Time(2),
        &turn(
            1,
            true,
            TurnPhase::Closed,
            &[pending.clone(), ready.clone()]
        )
    ));
    assert!(!history.apply(
        Time(3),
        &turn(
            1,
            true,
            TurnPhase::Failed,
            &[TargetState::Failed, ready.clone()]
        )
    ));
    let entry = &history.entries()[0];
    assert_eq!(
        (
            entry.at,
            entry.active,
            entry.failed,
            entry.translations.len()
        ),
        (Time(2), false, false, 1)
    );
    assert!(history.apply(
        Time(4),
        &turn(2, true, TurnPhase::Failed, &[TargetState::Failed])
    ));
    assert!(history.apply(
        Time(5),
        &turn(3, true, TurnPhase::Expired, &[TargetState::SourceOnly])
    ));
    assert!(history.apply(
        Time(6),
        &turn(4, true, TurnPhase::Cancelled, &[TargetState::Cancelled])
    ));
    let shown: Vec<_> = history
        .entries()
        .iter()
        .map(|entry| (entry.id.0, entry.failed, entry.readable))
        .collect();
    assert_eq!(
        shown,
        [
            (1, false, true),
            (2, true, true),
            (3, false, false),
            (4, false, false)
        ]
    );
}

#[test]
fn a_spoken_line_is_in_the_history_while_it_is_open() {
    let mut history = History::default();
    assert!(history.apply(
        Time(1),
        &turn(1, false, TurnPhase::Open, &[TargetState::Pending])
    ));
    assert!(history.entries()[0].active);
    assert!(history.withdraw(TurnId(1)));
    assert!(history.entries().is_empty());
}

#[test]
fn the_history_drops_five_hundred_entries_above_fifteen_hundred() {
    let mut history = History::default();
    for id in 1..=1_500 {
        history.apply(
            Time(id),
            &turn(id, true, TurnPhase::Complete, &[TargetState::SourceOnly]),
        );
    }
    assert_eq!(history.entries().len(), 1_500);
    history.apply(
        Time(1_501),
        &turn(1_501, true, TurnPhase::Complete, &[TargetState::SourceOnly]),
    );
    assert_eq!(
        (history.entries().len(), history.entries()[0].id),
        (1_001, TurnId(501))
    );
}
