use std::sync::Arc;

use puripuly_base::Room;

pub const MOST_MEMBERS: usize = 4;

pub fn present(room: &Room) -> Option<&Arc<str>> {
    let own = room.own.as_ref();
    own.filter(|own| room.members.contains(*own))
}

pub fn known(room: &Room) -> Option<&Arc<str>> {
    let user = |member: &Arc<str>| member.starts_with("usr_");
    let named = !room.instance.is_empty() && room.members.iter().all(user);
    present(room).filter(|_| named)
}

pub fn shared(room: &Room) -> Option<&Arc<str>> {
    let count = (2..=MOST_MEMBERS).contains(&room.members.len());
    known(room).filter(|_| room.eligible && count)
}
