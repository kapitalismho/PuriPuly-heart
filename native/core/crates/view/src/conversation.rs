use puripuly_base::{Channel, Target, TargetState, Text, Turn, TurnId, TurnPhase};
use puripuly_messages::{
    Channel as Side, ConversationEntry, ConversationText, LiveSource, LiveState, LiveStatus,
    LiveTurn, Message, ReadingSpan,
};

const LIVE_CHARACTERS: usize = 180;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Typed,
    Microphone,
    Clipboard,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Passage<'a> {
    pub text: &'a Text,
    pub read: bool,
    pub readings: Option<Vec<ReadingSpan>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry<'a> {
    pub id: TurnId,
    pub channel: Channel,
    pub origin: Origin,
    pub time: &'a str,
    pub active: bool,
    pub source: Passage<'a>,
    pub translations: Vec<Passage<'a>>,
    pub failed: bool,
}

pub fn side(channel: Channel) -> Side {
    match channel {
        Channel::Own => Side::Own,
        Channel::Peer => Side::Peer,
    }
}

pub fn conversation_id(channel: Channel, turn: TurnId) -> String {
    format!("{}:{}", channel.as_str(), turn.0)
}

pub fn conversation_entry(entry: Entry<'_>) -> ConversationEntry {
    let origin = match entry.origin {
        Origin::Typed => "source.you",
        Origin::Microphone => "source.mic",
        Origin::Clipboard => "source.clipboard",
    };
    let mut translations: Vec<ConversationText> = Vec::with_capacity(entry.translations.len());
    for passage in entry.translations {
        let shown = passage_text(passage);
        let repeated = translations
            .iter()
            .any(|known| known.text == shown.text && known.language == shown.language);
        if !shown.text.is_empty() && !repeated {
            translations.push(shown);
        }
    }
    let source = passage_text(entry.source);
    ConversationEntry {
        id: conversation_id(entry.channel, entry.id),
        time: entry.time.to_owned(),
        channel: side(entry.channel),
        origin: (entry.channel == Channel::Own).then(|| Message::new(origin)),
        active: entry.active,
        source: if source.text.is_empty() {
            Vec::new()
        } else {
            vec![source]
        },
        failed: entry.failed && translations.is_empty(),
        translations,
    }
}

fn passage_text(passage: Passage<'_>) -> ConversationText {
    let read = passage.read;
    ConversationText {
        text: passage.text.text.to_string(),
        language: language(&passage.text.language),
        readings_pending: read && passage.readings.is_none(),
        readings: passage
            .readings
            .filter(|spans| read || spans.iter().any(|span| span.reading.is_some())),
    }
}

fn language(code: &str) -> Option<String> {
    (!code.is_empty()).then(|| code.to_owned())
}

#[derive(Clone, Debug, Default)]
pub struct LiveSpeech {
    own: Option<Shown>,
    peer: Option<Shown>,
    latest: Option<Channel>,
}

#[derive(Clone, Debug)]
struct Shown {
    place: TurnId,
    id: TurnId,
    turn: Option<LiveTurn>,
}

impl LiveSpeech {
    pub fn show(&mut self, turn: &Turn, direct_voice: bool) -> bool {
        let shown = self.shown(turn.channel);
        let newer = |shown: &Shown| (shown.place, shown.id) > (turn.place, turn.id);
        if shown.as_ref().is_some_and(newer) {
            return false;
        }
        *shown = Some(Shown {
            place: turn.place,
            id: turn.id,
            turn: Some(live_turn(turn, direct_voice)),
        });
        self.latest = Some(turn.channel);
        true
    }

    pub fn withdraw(&mut self, channel: Channel, turn: TurnId) -> bool {
        match self.shown(channel) {
            Some(shown) if shown.id == turn => shown.turn.take().is_some(),
            _ => false,
        }
    }

    pub fn section(&self) -> LiveState {
        let turn = |shown: &Option<Shown>| shown.as_ref().and_then(|shown| shown.turn.clone());
        LiveState {
            own: turn(&self.own),
            peer: turn(&self.peer),
            latest: self.latest.map(side),
            direct_link: Vec::new(),
            voice_command: None,
        }
    }

    fn shown(&mut self, channel: Channel) -> &mut Option<Shown> {
        match channel {
            Channel::Own => &mut self.own,
            Channel::Peer => &mut self.peer,
        }
    }
}

fn live_turn(turn: &Turn, direct_voice: bool) -> LiveTurn {
    let source = |text: &str, code: &str| LiveSource {
        text: if direct_voice {
            newest(text)
        } else {
            text.to_owned()
        },
        language: language(code),
    };
    let ready = |target: &Target| match &target.state {
        TargetState::Ready(text) => Some(source(text, &target.language)),
        _ => None,
    };
    let id = Some(turn.id.0.to_string());
    let said = Some(source(&turn.source.text, &turn.source.language));
    if turn.typed() {
        let translations: Vec<_> = turn.targets.first().and_then(ready).into_iter().collect();
        return LiveTurn {
            id,
            source: said,
            status: if translations.is_empty() {
                LiveStatus::Active
            } else {
                LiveStatus::Complete
            },
            translations,
        };
    }
    let status = match turn.phase {
        TurnPhase::Open | TurnPhase::Closed => LiveStatus::Active,
        TurnPhase::Complete => LiveStatus::Complete,
        TurnPhase::Failed => LiveStatus::Failed,
        TurnPhase::Cancelled => LiveStatus::Cancelled,
        TurnPhase::Expired => LiveStatus::Expired,
    };
    let given_up = matches!(turn.phase, TurnPhase::Cancelled | TurnPhase::Expired);
    LiveTurn {
        id,
        source: said,
        translations: turn
            .targets
            .iter()
            .map_while(|target| ready(target).filter(|_| !given_up))
            .collect(),
        status,
    }
}

fn newest(text: &str) -> String {
    let length = text.chars().count();
    if length <= LIVE_CHARACTERS {
        return text.to_owned();
    }
    std::iter::once('…')
        .chain(text.chars().skip(length + 1 - LIVE_CHARACTERS))
        .collect()
}

#[cfg(test)]
mod tests {
    use puripuly_base::Time;

    use super::*;

    fn turn(id: u64, targets: Vec<TargetState>, phase: TurnPhase) -> Turn {
        Turn {
            id: TurnId(id),
            place: TurnId(id),
            after: None,
            channel: Channel::Own,
            origin: puripuly_base::Origin::Spoken,
            heard: std::sync::Arc::default(),
            source: Text {
                text: "hello".into(),
                language: "en".into(),
            },
            targets: targets
                .into_iter()
                .map(|state| Target {
                    language: "ko".into(),
                    state,
                })
                .collect(),
            phase,
            started: Time::default(),
        }
    }

    fn shown(live: &LiveSpeech) -> Vec<String> {
        live.section()
            .own
            .unwrap()
            .translations
            .into_iter()
            .map(|text| text.text)
            .collect()
    }

    #[test]
    fn a_translation_waits_for_the_ones_before_it() {
        let mut live = LiveSpeech::default();
        let ready = || TargetState::Ready("ready".into());
        live.show(
            &turn(1, vec![TargetState::Pending, ready()], TurnPhase::Closed),
            false,
        );
        assert!(shown(&live).is_empty());
        live.show(
            &turn(
                1,
                vec![ready(), TargetState::Failed, ready()],
                TurnPhase::Failed,
            ),
            false,
        );
        assert_eq!(shown(&live), ["ready"]);
        live.show(&turn(1, vec![ready()], TurnPhase::Cancelled), false);
        assert!(shown(&live).is_empty());
    }

    #[test]
    fn a_typed_line_shows_its_first_translation_and_stays_when_given_up() {
        let ready = || TargetState::Ready("ready".into());
        let shown = |targets, phase| {
            let mut live = LiveSpeech::default();
            let mut typed = turn(1, targets, phase);
            typed.origin = puripuly_base::Origin::Typed;
            live.show(&typed, false);
            let own = live.section().own.unwrap();
            (own.status, own.translations.len())
        };
        let (active, complete) = ((LiveStatus::Active, 0), (LiveStatus::Complete, 1));
        for (targets, phase, expected) in [
            (vec![TargetState::Pending], TurnPhase::Closed, active),
            (vec![TargetState::SourceOnly], TurnPhase::Complete, active),
            (
                vec![TargetState::Failed, ready()],
                TurnPhase::Failed,
                active,
            ),
            (vec![TargetState::Cancelled], TurnPhase::Cancelled, active),
            (
                vec![ready(), TargetState::Pending],
                TurnPhase::Closed,
                complete,
            ),
            (vec![ready(), ready()], TurnPhase::Complete, complete),
            (
                vec![ready(), TargetState::Cancelled],
                TurnPhase::Cancelled,
                complete,
            ),
        ] {
            assert_eq!(shown(targets, phase), expected);
        }
    }

    #[test]
    fn a_direct_voice_turn_shows_its_newest_characters() {
        let mut live = LiveSpeech::default();
        let mut long = turn(1, Vec::new(), TurnPhase::Open);
        long.source.text = format!("{}가", "a".repeat(180)).into();
        live.show(&long, true);
        let cut = live.section().own.unwrap().source.unwrap().text;
        assert_eq!(cut, format!("…{}가", "a".repeat(178)));
        live.show(&long, false);
        assert_eq!(
            live.section()
                .own
                .unwrap()
                .source
                .unwrap()
                .text
                .chars()
                .count(),
            181
        );
    }

    #[test]
    fn a_line_waits_for_its_readings_and_names_each_translation_once() {
        let text = |text: &str| Text {
            text: text.into(),
            language: "ja".into(),
        };
        let (source, translated) = (text("漢字"), text("かな"));
        let span = |reading: Option<&str>| ReadingSpan {
            text: "漢字".into(),
            reading: reading.map(str::to_owned),
            language: Some("ja".into()),
        };
        let shown = |read: bool, readings: Option<Vec<ReadingSpan>>| {
            let plain = || Passage {
                text: &translated,
                read: false,
                readings: None,
            };
            conversation_entry(Entry {
                id: TurnId(7),
                channel: Channel::Peer,
                origin: Origin::Microphone,
                time: "12:30",
                active: false,
                source: Passage {
                    text: &source,
                    read,
                    readings,
                },
                translations: vec![plain(), plain()],
                failed: true,
            })
        };
        let waiting = shown(true, None);
        assert_eq!(waiting.id, "peer:7");
        assert_eq!(waiting.origin, None);
        assert_eq!(waiting.translations.len(), 1);
        assert!(!waiting.failed);
        assert!(waiting.source[0].readings_pending);
        assert!(
            shown(true, Some(vec![span(None)])).source[0]
                .readings
                .is_some()
        );
        assert!(
            shown(false, Some(vec![span(None)])).source[0]
                .readings
                .is_none()
        );
        assert!(
            shown(false, Some(vec![span(Some("かんじ"))])).source[0]
                .readings
                .is_some()
        );
    }

    #[test]
    fn a_late_change_to_an_older_turn_stays_hidden_even_after_the_newer_one_is_withdrawn() {
        let mut live = LiveSpeech::default();
        live.show(&turn(2, Vec::new(), TurnPhase::Open), false);
        assert!(!live.show(&turn(1, Vec::new(), TurnPhase::Complete), false));
        assert!(live.withdraw(Channel::Own, TurnId(2)));
        assert!(!live.show(&turn(1, Vec::new(), TurnPhase::Complete), false));
        assert_eq!(live.section().own, None);
    }

    #[test]
    fn a_line_split_from_an_older_one_does_not_replace_the_newer_line() {
        let mut live = LiveSpeech::default();
        live.show(&turn(2, Vec::new(), TurnPhase::Open), false);
        let mut split = turn(3, Vec::new(), TurnPhase::Open);
        split.place = TurnId(1);
        assert!(!live.show(&split, false));
        assert_eq!(live.section().own.unwrap().id.as_deref(), Some("2"));
    }
}
