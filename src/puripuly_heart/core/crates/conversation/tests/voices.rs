use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, VoiceId, Voiced};
use puripuly_base::{Channel, TargetState, Time, Turn};
use puripuly_conversation::{Conversation, Effect, Event, Languages, Limits, Settings};

fn conversation() -> Conversation {
    let languages = Languages {
        source: "ko".into(),
        detected: false,
        targets: vec!["en".into()],
    };
    let settings = Settings {
        own: languages.clone(),
        peer: languages,
        peer_speakers: false,
        translating: true,
        concurrency: 10,
        prompt: None,
        captions: true,
        caption_scale_percent: 100,
    };
    Conversation::new(Arc::new(settings), Limits::default())
}

fn turns(conversation: &mut Conversation, voiced: Voiced) -> Vec<Arc<Turn>> {
    let effects = conversation.on_event(Time::ZERO, Event::Voiced(Channel::Own, voiced));
    let turns = effects.into_iter().filter_map(|effect| match effect {
        Effect::Turn(turn) => Some(turn),
        _ => None,
    });
    turns.collect()
}

fn speak(conversation: &mut Conversation, targets: &[&str], translations: &[&str]) {
    let voice = VoiceId(1);
    let began = Voiced::Began {
        voice,
        continues: None,
        source: "ko".into(),
        targets: targets.iter().map(|target| (*target).into()).collect(),
        at: Time::ZERO,
    };
    turns(conversation, began);
    let text = Voiced::Text {
        voice,
        source: "안녕".into(),
        translations: translations.iter().map(|text| (*text).into()).collect(),
        at: Time::ZERO,
    };
    assert_eq!(turns(conversation, text).len(), 1);
}

fn complete() -> Voiced {
    Voiced::Ended {
        voice: VoiceId(1),
        end: VoiceEnd::Complete,
        at: Time::ZERO,
    }
}

#[test]
fn a_language_without_a_translation_has_failed() {
    let end = |targets: &[&str], translations: &[&str]| {
        let mut conversation = conversation();
        speak(&mut conversation, targets, translations);
        let turns = turns(&mut conversation, complete());
        let states = turns[0].targets.iter().map(|target| target.state.clone());
        states.collect::<Vec<_>>()
    };
    let failed = TargetState::Failed;
    assert_eq!(end(&["en"], &[""]), vec![failed.clone()]);
    assert_eq!(
        end(&["en", "ja"], &["", ""]),
        [failed.clone(), failed.clone()]
    );
    let hello = TargetState::Ready("Hello".into());
    assert_eq!(end(&["en", "ja"], &["Hello", ""]), [hello, failed]);
}

#[test]
fn nothing_more_is_said_after_the_user_stopped() {
    for stop in [Event::Stopped(Channel::Own), Event::Cleared] {
        let mut conversation = conversation();
        speak(&mut conversation, &["en"], &["Hello"]);
        let effects = conversation.on_event(Time::ZERO, stop);
        assert!(
            effects
                .iter()
                .any(|effect| matches!(effect, Effect::Withdrawn(_)))
        );
        assert_eq!(turns(&mut conversation, complete()), []);
    }
}
