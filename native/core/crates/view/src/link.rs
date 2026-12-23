use puripuly_messages::{
    DirectLinkMode, DirectLinkState, LinkPerson, LinkState, Message, ReceiveRoute,
};

use crate::status::{LinkParticipant, LinkPresence, LinkStatus};

const MOST_OTHERS: usize = 3;
const WAITING: &str = "direct_link.waiting";
const APART: &str = "direct_link.say.not_together";

pub fn direct_link_section(status: Option<&LinkStatus>) -> DirectLinkState {
    let unavailable = LinkStatus::unavailable();
    let status = status.unwrap_or(&unavailable);
    let mut section = DirectLinkState {
        available: status.available,
        active: status.active,
        mode: status.mode,
        receive_route: status.receive_route,
        outgoing_ready: status.outgoing_ready,
        notice_accepted: status.notice_accepted,
        people: Vec::new(),
        can_invite: false,
        can_leave: false,
        message: None,
        passing: false,
        blocked: None,
    };
    if !status.active {
        return section;
    }
    let manual = status.mode == DirectLinkMode::Manual;
    section.can_leave = manual;
    let reason = status.fallback_reason.as_deref();
    let blocked = match reason {
        Some("fifth_participant") => Some("direct_link.room.crowded"),
        Some("room_ineligible") => Some("direct_link.room.ineligible"),
        Some("roster_unknown") => Some("direct_link.room.unknown"),
        _ => None,
    };
    if let Some(blocked) = blocked {
        section.blocked = Some(Message::new(blocked));
        return section;
    }
    let people = &status.participants;
    let alone = people
        .iter()
        .all(|person| person.presence == LinkPresence::Absent);
    let say = match reason {
        Some("listen_off") => Some("direct_link.say.listen_off"),
        Some("listen_unavailable") => Some("direct_link.say.listen_unavailable"),
        Some("receiver_saturated" | "receiver_unavailable") => Some("direct_link.say.game_audio"),
        Some("network_unavailable") => Some("direct_link.say.network"),
        Some("roster_mismatch") if manual => Some("direct_link.say.uninvited"),
        Some("not_together") => Some(APART),
        _ if alone && (manual || !people.is_empty()) => Some(WAITING),
        _ => None,
    };
    let direct = status.receive_route == ReceiveRoute::Direct;
    let quiet = alone || say.is_some();
    section.people = people
        .iter()
        .map(|person| link_person(person, direct, quiet))
        .collect();
    section.can_invite = people.is_empty() || (manual && people.len() < MOST_OTHERS);
    section.passing = matches!(say, Some(WAITING | APART));
    section.message = say.map(Message::new);
    section
}

fn link_person(person: &LinkParticipant, direct: bool, quiet: bool) -> LinkPerson {
    let note = match person.presence {
        LinkPresence::Absent => Some(WAITING),
        LinkPresence::Preparing => Some("direct_link.preparing"),
        LinkPresence::Connected => None,
    };
    LinkPerson {
        number: person.number,
        name: person.name.clone(),
        link: match person.presence {
            LinkPresence::Absent => LinkState::None,
            _ if direct => LinkState::Direct,
            _ => LinkState::Linked,
        },
        palette_index: person.palette_index,
        note: note.filter(|_| !quiet).map(Message::new),
    }
}
