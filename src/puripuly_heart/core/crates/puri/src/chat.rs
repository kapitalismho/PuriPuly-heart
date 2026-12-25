use std::collections::HashMap;
use std::sync::Arc;

use puripuly_messages::{
    ChatAccountCard, ChatCard, ChatChange, ChatChangeCard, ChatDictation, ChatKeyCard,
    ChatKeyEntryCard, ChatMessage, ChatMessageKind, ChatReply, ChatReportCard, ChatState,
    ChatStatus, Map, Message, Phrase, ReportStatus,
};
use serde_json::Value;

use crate::conversation::{Role, Said};
use crate::fields::{self, Labels, Words};
use crate::machine::{KeyEntry, Link, Machine, ReportState, Used};
use crate::proposal::{Card, named_choices};
use crate::provider::{ACCOUNT_SETUP, CONSOLE, PUBLIC_USAGE};
use crate::sentences;

const LONG: usize = 24;
const TRANSLATION: [&str; 2] = ["translation.model", "translation.connection"];
const AUDIO: [&str; 2] = ["audio.input_device", "audio.input_host_api"];

#[derive(Clone, Debug, PartialEq)]
pub struct Chat {
    pub state: Arc<ChatState>,
    pub messages: Vec<Arc<ChatMessage>>,
}

#[derive(Debug, Default)]
pub(crate) struct Shown {
    messages: Vec<Option<Arc<ChatMessage>>>,
    lines: HashMap<usize, Vec<Phrase>>,
}

impl Shown {
    pub fn first(machine: &Machine) -> Chat {
        Chat {
            state: Arc::new(state(machine)),
            messages: Vec::new(),
        }
    }

    pub fn show(&mut self, machine: &mut Machine, before: &Chat) -> Option<Chat> {
        let settled = self.settle(machine);
        let said = machine.conversation.said();
        let known = self.messages.len();
        let mut changed = said.len() > known;
        for (index, said) in said.iter().enumerate() {
            let same = match self.messages.get(index) {
                Some(Some(shown)) => shown.archived == said.archived && settled != Some(index),
                Some(None) => true,
                None => false,
            };
            if same {
                continue;
            }
            changed = true;
            let shown = (!said.hidden()).then(|| {
                let status = self.lines.get(&index).cloned();
                Arc::new(message(index, said, status.unwrap_or_default()))
            });
            match self.messages.get_mut(index) {
                Some(slot) => *slot = shown,
                None => self.messages.push(shown),
            }
        }
        let state = state(machine);
        if machine.on_screen
            && let Some(ChatCard::Report(shown)) = state.cards.first()
            && let Some(offer) = machine.offers.iter_mut().find(|offer| offer.id == shown.id)
        {
            offer.displayed = true;
        }
        if !changed {
            if *before.state == state {
                return None;
            }
            return Some(Chat {
                state: Arc::new(state),
                messages: before.messages.clone(),
            });
        }
        Some(Chat {
            state: Arc::new(state),
            messages: self.messages.iter().flatten().cloned().collect(),
        })
    }

    fn settle(&mut self, machine: &mut Machine) -> Option<usize> {
        if machine.busy() {
            return None;
        }
        let said = machine.conversation.said().iter().enumerate().rev();
        let last = said
            .take_while(|(_, said)| said.role != Role::User)
            .find(|(_, said)| !said.hidden());
        let (index, _) = last?;
        if self.lines.contains_key(&index) {
            return None;
        }
        let mut lines = std::mem::take(&mut machine.applied);
        lines.extend(done(&machine.used));
        if lines.is_empty() {
            return None;
        }
        self.lines.insert(index, lines);
        Some(index)
    }
}

fn message(index: usize, said: &Said, status: Vec<Phrase>) -> ChatMessage {
    let (kind, lines, message, greets) = match said.role {
        Role::User => (ChatMessageKind::User, vec![said.text.clone()], None, false),
        Role::Puri => (
            ChatMessageKind::Assistant,
            sentences::whole(&said.text),
            said.message.clone(),
            false,
        ),
        Role::Reset { idle } => (
            ChatMessageKind::Reset,
            Vec::new(),
            Some(Message::new("agent_chat.reset_line")),
            idle,
        ),
        Role::Notice => (
            ChatMessageKind::Notice,
            match said.message {
                Some(_) => Vec::new(),
                None => vec![said.text.clone()],
            },
            said.message.clone(),
            false,
        ),
    };
    ChatMessage {
        id: index.to_string(),
        kind,
        archived: said.archived,
        greets,
        lines,
        message,
        status,
    }
}

fn state(machine: &Machine) -> ChatState {
    let enabled = machine.enabled && !machine.closed;
    let live = machine
        .live
        .as_ref()
        .filter(|live| !live.sentences.lines().is_empty());
    ChatState {
        enabled,
        unavailable: (!enabled).then(|| Message::new("agent_chat.unavailable")),
        busy: machine.busy(),
        status: status(machine),
        reply: live.map(|live| ChatReply {
            id: live.id.clone(),
            lines: live.sentences.lines().to_vec(),
        }),
        cards: cards(machine),
        dictation: ChatDictation {
            active: machine.dictation.active(),
            text: machine.dictation.text(),
        },
    }
}

fn status(machine: &Machine) -> Option<ChatStatus> {
    if !machine.busy() {
        return None;
    }
    let working = machine.working_on.as_ref();
    if let Some(label) = working.and_then(|(family, topic)| label(family, *topic, false)) {
        return Some(ChatStatus {
            parts: vec![label.into()],
            busy: true,
        });
    }
    let speaking = machine.live.as_ref();
    if speaking.is_some_and(|live| !live.sentences.lines().is_empty()) {
        let parts = done(&machine.used);
        return (!parts.is_empty()).then_some(ChatStatus { parts, busy: false });
    }
    Some(ChatStatus {
        parts: vec![Message::new("agent_chat.status.thinking").into()],
        busy: true,
    })
}

fn checks(family: &str, topic: Option<&str>) -> bool {
    family == "read_app" || (family == "open_app" && topic == Some("accounts"))
}

fn subject(topic: Option<&str>) -> Message {
    let known = [
        "recognition",
        "translation",
        "languages",
        "general",
        "output",
        "audio",
        "accounts",
        "diagnostics",
    ];
    let named = topic.filter(|topic| known.contains(topic));
    Message::new(format!(
        "agent_chat.subject.{}",
        named.unwrap_or("overview")
    ))
}

fn label(family: &str, topic: Option<&str>, done: bool) -> Option<Message> {
    let ending = if done { "done" } else { "active" };
    if checks(family, topic) {
        let checked = Message::new(format!("agent_chat.status.check.{ending}"));
        return Some(checked.with("subject", subject(topic)));
    }
    let name = match (family, topic?) {
        ("probe_app", "microphone") => "microphone",
        ("probe_app", "recognition.self" | "recognition.peer") => "recognition_probe",
        ("probe_app", "translation.self" | "translation.peer") => "translation_probe",
        (
            "manage_proposal",
            "settings" | "secrets.delete" | "auth.logout" | "overlay.position.reset",
        ) => "change_settings",
        ("open_app", "settings") => "open_settings",
        ("open_app", "provider_setup") => "provider_setup",
        ("retry_app", "osc_discovery") => "osc",
        ("retry_app", "audio") => "peer_retry",
        ("retry_app", "gpu_activation") => "gpu_retry",
        ("set_app", "capture.self" | "capture.peer") => "capture",
        ("set_app", "translation") => "translation_toggle",
        ("set_app", "overlay") => "overlay_toggle",
        _ => return None,
    };
    Some(Message::new(format!("agent_chat.status.{name}.{ending}")))
}

fn done(used: &[Used]) -> Vec<Phrase> {
    let mut subjects: Vec<Message> = Vec::new();
    let mut others: Vec<Message> = Vec::new();
    for used in used {
        let undone = matches!(
            used.status.as_str(),
            "rejected"
                | "failed"
                | "cancelled"
                | "unavailable"
                | "not_executed"
                | "needs_confirmation"
                | "declined"
                | "withdrawn"
                | "pending"
                | "action_required"
        );
        if undone || used.family == "manage_proposal" {
            continue;
        }
        let (list, label) = match checks(&used.family, used.topic) {
            true => (&mut subjects, Some(subject(used.topic))),
            false => (&mut others, label(&used.family, used.topic, true)),
        };
        list.extend(label.filter(|label| !list.contains(label)));
    }
    let listed = subjects.into_iter().reduce(|first, next| {
        Message::new("agent_chat.status.check.list")
            .with("first", first)
            .with("next", next)
    });
    let checked =
        listed.map(|listed| Message::new("agent_chat.status.check.done").with("subject", listed));
    checked
        .into_iter()
        .chain(others)
        .map(Phrase::from)
        .collect()
}

pub(crate) fn applied(words: &Words, changes: &Map) -> Option<Phrase> {
    let labels = blocks(words, changes, &Map::new(), &Map::new());
    let count = labels.len();
    let first = fields::value(labels.into_iter().next()?.label);
    let only = changes.keys().next().filter(|_| changes.len() == 1);
    let id = match only.map(String::as_str) {
        Some(name) if name.starts_with("secrets.") => "secret_deleted",
        Some(name) if name.starts_with("accounts.") => "signed_out",
        Some("overlay.desktop_position") => "position_reset",
        _ if count == 1 => "changed_one",
        _ => "changed_many",
    };
    let message = Message::new(format!("agent_chat.status.{id}")).with("label", first);
    Some(match id {
        "changed_many" => message.with("count", count as i64 - 1).into(),
        _ => message.into(),
    })
}

fn blocks(words: &Words, changes: &Map, previous: &Map, presentation: &Map) -> Vec<ChatChange> {
    let mut blocks = Vec::new();
    let block = |name: &str, before, after| ChatChange {
        label: fields::label(words, name),
        before,
        after,
        long: false,
    };
    for (name, names) in [("translation", TRANSLATION), ("audio", AUDIO)] {
        if names.iter().any(|name| changes.contains_key(*name)) {
            let shown = |given: &Map| match name {
                "translation" => translation(words, given),
                _ => vec![audio(words, given)],
            };
            let before = match previous.is_empty() {
                true => Vec::new(),
                false => shown(previous),
            };
            blocks.push(block(name, before, shown(changes)));
        }
    }
    for (name, given) in changes {
        if TRANSLATION.contains(&name.as_str()) || AUDIO.contains(&name.as_str()) {
            continue;
        }
        if let ("languages", Value::Object(languages)) = (name.as_str(), given) {
            for (language, given) in languages {
                let path = format!("languages.{language}");
                let shown = |given: &Value| fields::phrases(words, &path, given, &Labels::none());
                let before = previous
                    .get("languages")
                    .and_then(|languages| languages.get(language));
                let before = before.map(shown).unwrap_or_default();
                blocks.push(block(&path, before, shown(given)));
            }
            continue;
        }
        let labels = named_choices(presentation, name);
        let shown = |given: &Value| fields::phrases(words, name, given, &labels);
        let after = shown(given);
        let long = matches!(&after[..], [Phrase::Text(text)] if text.chars().count() > LONG);
        let nothing = |given: &Value| given.is_null() || given == "";
        let before = match previous.get(name) {
            Some(given) if long && nothing(given) => {
                vec![Message::new("agent_chat.value.default").into()]
            }
            Some(given) => shown(given),
            None => Vec::new(),
        };
        blocks.push(ChatChange {
            long,
            ..block(name, before, after)
        });
    }
    blocks
}

fn translation(words: &Words, given: &Map) -> Vec<Phrase> {
    let parts = TRANSLATION.iter().filter_map(|name| {
        let given = given.get(*name).filter(|given| given.is_string())?;
        Some(fields::phrases(words, name, given, &Labels::none()))
    });
    let parts: Vec<_> = parts.flatten().collect();
    match parts.is_empty() {
        true => vec![Message::new("agent_chat.value.none").into()],
        false => parts,
    }
}

fn audio(words: &Words, given: &Map) -> Phrase {
    let chosen = |name: &str| {
        let given = given.get(name)?.as_str()?;
        (!given.is_empty()).then(|| Value::from(given))
    };
    if let Some(Value::String(device)) = chosen(AUDIO[0]) {
        return Phrase::Text(device);
    }
    chosen(AUDIO[1])
        .and_then(|host| fields::phrases(words, AUDIO[1], &host, &Labels::none()).pop())
        .unwrap_or_else(|| Message::new("agent_chat.value.default_device").into())
}

fn change(words: &Words, card: &Card) -> ChatCard {
    let draft = &card.draft;
    ChatCard::Change(ChatChangeCard {
        id: card.id.clone(),
        dismissible: true,
        changes: blocks(words, &draft.changes, &draft.previous, &draft.presentation),
    })
}

fn entry(machine: &Machine, entry: &KeyEntry) -> ChatKeyEntryCard {
    let console =
        |link: &&Link| link.entry.as_ref() == Some(&entry.id) && link.kind == CONSOLE && link.shown;
    let console = machine.links.iter().rev().find(console);
    ChatKeyEntryCard {
        id: entry.id.clone(),
        dismissible: true,
        provider: entry.provider.id.to_owned(),
        console_action: console.map(|link| link.id.clone()),
        failed: entry.failed,
    }
}

pub(crate) fn cards(machine: &Machine) -> Vec<ChatCard> {
    let settled = machine.live.is_none();
    let mut cards = Vec::new();
    let mut console = None;
    if settled && let Some(shown) = machine.entries.iter().find(|entry| entry.shown()) {
        let card = entry(machine, shown);
        console = card.console_action.clone();
        cards.push(ChatCard::KeyEntry(card));
    }
    let changed = machine.card.as_ref();
    cards.extend(changed.map(|card| change(machine.words(), card)));
    if settled {
        let report = machine.offers.iter().rev().find_map(|offer| {
            offer.message?;
            let status = match offer.state {
                ReportState::Offered => ReportStatus::Offered,
                ReportState::Sending => ReportStatus::Sending,
                ReportState::Sent => ReportStatus::Sent,
                ReportState::Failed => ReportStatus::Failed,
                _ => return None,
            };
            Some(ChatCard::Report(ChatReportCard {
                id: offer.id.clone(),
                dismissible: status != ReportStatus::Sending,
                status,
                ticket: offer.ticket.clone(),
            }))
        });
        cards.extend(report);
        let link = |kinds: &[&str]| {
            let shown = |link: &&Link| link.shown && kinds.contains(&link.kind);
            let link = machine.links.iter().rev().find(shown)?;
            (console.as_ref() != Some(&link.id)).then_some(link)
        };
        if let Some(link) = link(&[ACCOUNT_SETUP, PUBLIC_USAGE]) {
            cards.push(ChatCard::Account(ChatAccountCard {
                id: link.id.clone(),
                dismissible: true,
                provider: link.provider.to_owned(),
                action: link.kind.to_owned(),
            }));
        }
        if let Some(link) = link(&[CONSOLE]) {
            cards.push(ChatCard::Key(ChatKeyCard {
                id: link.id.clone(),
                dismissible: true,
                provider: link.provider.to_owned(),
                action: link.kind.to_owned(),
            }));
        }
    }
    cards.retain(|card| !machine.dismissed.iter().any(|gone| gone == card_id(card)));
    cards
}

pub(crate) fn card_id(card: &ChatCard) -> &str {
    match card {
        ChatCard::KeyEntry(card) => &card.id,
        ChatCard::Change(card) => &card.id,
        ChatCard::Report(card) => &card.id,
        ChatCard::Account(card) => &card.id,
        ChatCard::Key(card) => &card.id,
    }
}
