use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use crate::line::{Line, Place};

#[derive(Clone)]
pub struct Room {
    pub instance: String,
    pub members: BTreeSet<String>,
    pub own: Option<String>,
    pub eligible: bool,
    pub names: BTreeMap<String, String>,
}

impl PartialEq for Room {
    fn eq(&self, other: &Self) -> bool {
        self.instance == other.instance
            && self.members == other.members
            && self.own == other.own
            && self.eligible == other.eligible
    }
}

impl Eq for Room {}

impl fmt::Debug for Room {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Room")
            .field("members", &self.members.len())
            .field("eligible", &self.eligible)
            .finish_non_exhaustive()
    }
}

struct Inside {
    place: Place,
    entered: bool,
    members: BTreeSet<String>,
    names: BTreeMap<String, String>,
    first_id: HashMap<String, Option<String>>,
    local_name: Option<String>,
}

#[derive(Default)]
pub struct RoomTracker {
    inside: Option<Inside>,
    login: Option<String>,
    conflict: bool,
}

impl RoomTracker {
    pub fn on_line(&mut self, line: &Line) {
        match line {
            Line::LoggedIn(user) => {
                let before = std::mem::replace(&mut self.login, user.clone());
                self.conflict |= user.is_none() || before.is_some() && before != *user;
            }
            Line::Joining(place) => {
                self.inside = place.clone().map(|place| Inside {
                    place,
                    entered: false,
                    members: BTreeSet::new(),
                    names: BTreeMap::new(),
                    first_id: HashMap::new(),
                    local_name: None,
                });
            }
            Line::Entering if self.inside.as_ref().is_some_and(|inside| !inside.entered) => {
                self.inside
                    .iter_mut()
                    .for_each(|inside| inside.entered = true);
            }
            Line::Entering => self.inside = None,
            _ => {
                let own = self.login.as_deref();
                if let Some(inside) = &mut self.inside
                    && !inside.follow(line, own)
                {
                    self.inside = None;
                }
            }
        }
    }

    pub fn room(&self) -> Option<Arc<Room>> {
        let inside = self.inside.as_ref().filter(|_| !self.conflict)?;
        let login = self.login.as_deref();
        let own = inside
            .own()
            .filter(|own| inside.members.contains(*own))
            .filter(|own| login.is_none_or(|login| login == *own));
        Some(Arc::new(Room {
            instance: inside.place.instance.clone(),
            members: inside.members.clone(),
            own: own.map(str::to_owned),
            eligible: inside.place.eligible,
            names: inside.names.clone(),
        }))
    }
}

impl Inside {
    fn own(&self) -> Option<&str> {
        self.first_id.get(self.local_name.as_ref()?)?.as_deref()
    }

    fn follow(&mut self, line: &Line, login: Option<&str>) -> bool {
        self.entered = true;
        match line {
            Line::Joined {
                id,
                name: Some(name),
            } => {
                self.members.insert(id.clone());
                let shown = name.trim_matches(blank);
                if !shown.is_empty() {
                    self.names.insert(id.clone(), shown.to_owned());
                }
                if self.local_name.as_ref().is_none_or(|local| local == name) {
                    self.first_id
                        .entry(name.clone())
                        .and_modify(|first| {
                            if first.as_ref() != Some(id) {
                                *first = None;
                            }
                        })
                        .or_insert_with(|| Some(id.clone()));
                }
                true
            }
            Line::Left(id) => {
                let stays = login == Some(id) || self.own() == Some(id);
                self.names.remove(id);
                !stays && self.members.remove(id)
            }
            Line::LocalReady(Some(name)) => {
                let local = self.local_name.get_or_insert_with(|| name.clone());
                self.first_id.retain(|known, _| known == local);
                local == name
            }
            _ => false,
        }
    }
}

fn blank(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}
