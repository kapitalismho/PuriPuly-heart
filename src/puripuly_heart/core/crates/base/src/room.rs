use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Clone, Default)]
pub struct Room {
    pub instance: Arc<str>,
    pub members: BTreeSet<Arc<str>>,
    pub own: Option<Arc<str>>,
    pub eligible: bool,
    pub names: BTreeMap<Arc<str>, Arc<str>>,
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

impl Hash for Room {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        (&self.instance, &self.members, &self.own, self.eligible).hash(hasher);
    }
}

impl fmt::Debug for Room {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Room")
            .field("members", &self.members.len())
            .field("eligible", &self.eligible)
            .finish_non_exhaustive()
    }
}
