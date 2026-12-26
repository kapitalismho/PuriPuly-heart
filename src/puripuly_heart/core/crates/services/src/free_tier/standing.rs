use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_recognition::Refusal;

use crate::failure;
use crate::free_tier::PROVIDER;

const PAYMENT_REST: Duration = Duration::from_millis(1_600);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Name {
    Scribe,
    Gemini,
    Deepgram,
}

impl Name {
    pub(crate) const IN_ORDER: [Self; 3] = [Self::Scribe, Self::Gemini, Self::Deepgram];

    pub(crate) fn provider(self) -> &'static str {
        match self {
            Self::Scribe => "elevenlabs_scribe",
            Self::Gemini => "gemini_transcribe",
            Self::Deepgram => "deepgram",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Ticket {
    pub(crate) name: Name,
    pub(crate) key: u64,
}

#[derive(Clone, Debug, Default)]
struct Member {
    key: u64,
    configured: bool,
    out: bool,
    last: Option<Failure>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Standing {
    members: [Member; 3],
    fell_back: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Walk {
    among: Vec<Name>,
    ahead: Vec<Name>,
    lost: Vec<(Ticket, Refusal)>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Step {
    Open(Ticket),
    Stop(Refusal),
}

impl Walk {
    pub(crate) fn among(chosen: &[Name], language_known: bool) -> Self {
        let mut among: Vec<Name> = Name::IN_ORDER
            .into_iter()
            .filter(|name| chosen.contains(name))
            .filter(|name| language_known || *name != Name::Deepgram)
            .collect();
        if among.is_empty() {
            among.push(Name::Scribe);
        }
        Self {
            ahead: among.iter().rev().copied().collect(),
            among,
            lost: Vec::new(),
        }
    }
}

impl Standing {
    pub(crate) fn rekey(&mut self, name: Name, configured: bool) {
        let member = &mut self.members[name as usize];
        *member = Member {
            key: member.key + 1,
            configured,
            ..Member::default()
        };
    }

    fn may_open(&self, name: Name) -> bool {
        let member = &self.members[name as usize];
        member.configured && !member.out
    }

    #[cfg(test)]
    pub(crate) fn is_out(&self, name: Name) -> bool {
        self.members[name as usize].out
    }

    fn holds(&self, ticket: Ticket) -> bool {
        self.members[ticket.name as usize].key == ticket.key
    }

    pub(crate) fn next(&self, walk: &mut Walk) -> Step {
        while let Some(name) = walk.ahead.pop() {
            if self.may_open(name) {
                return Step::Open(Ticket {
                    name,
                    key: self.members[name as usize].key,
                });
            }
        }
        Step::Stop(self.refusal(walk))
    }

    fn refusal(&self, walk: &Walk) -> Refusal {
        let tried = |worth: &dyn Fn(Ticket, &Refusal) -> bool| {
            walk.lost
                .iter()
                .any(|(ticket, refusal)| self.may_open(ticket.name) && worth(*ticket, refusal))
        };
        let unpaid = tried(&|ticket, refusal| self.holds(ticket) && unclear(ticket, refusal));
        let again = unpaid || tried(&|ticket, refusal| !self.holds(ticket) || refusal.again);
        let configured = walk
            .among
            .iter()
            .any(|name| self.members[*name as usize].configured);
        let category = if configured {
            FailureCategory::Unknown
        } else {
            FailureCategory::Configuration
        };
        let mut failure = failure::failure(PROVIDER, "readiness", "provider_not_ready", category);
        failure.causes = walk
            .among
            .iter()
            .filter_map(|name| self.members[*name as usize].last.clone())
            .collect();
        Refusal {
            failure,
            again,
            rest: unpaid.then_some(PAYMENT_REST),
        }
    }

    pub(crate) fn none_left(&self, walk: &Walk) -> bool {
        let configured = |name: &Name| self.members[*name as usize].configured;
        walk.among.iter().any(configured) && !walk.among.iter().any(|name| self.may_open(*name))
    }

    pub(crate) fn not_opened(&mut self, walk: &mut Walk, ticket: Ticket, refusal: Refusal) -> bool {
        let out = self.failed(ticket, &refusal.failure);
        walk.lost.push((ticket, refusal));
        out
    }

    pub(crate) fn failed(&mut self, ticket: Ticket, failure: &Failure) -> bool {
        if !self.holds(ticket) {
            return false;
        }
        let member = &mut self.members[ticket.name as usize];
        member.out |= excludes(ticket.name, failure);
        member.last = Some(failure.clone());
        self.fell_back = true;
        member.out
    }

    pub(crate) fn lost(&mut self, walk: &Walk, ticket: Ticket, mut refusal: Refusal) -> Refusal {
        let out = self.failed(ticket, &refusal.failure);
        let elsewhere = out || !self.holds(ticket) || unclear(ticket, &refusal);
        refusal.again |= elsewhere && walk.among.iter().any(|name| self.may_open(*name));
        refusal
    }

    pub(crate) fn answered(&mut self, ticket: Ticket) -> bool {
        self.holds(ticket) && std::mem::take(&mut self.fell_back)
    }
}

fn excludes(name: Name, failure: &Failure) -> bool {
    match failure.category {
        FailureCategory::Authentication | FailureCategory::Authorization => true,
        FailureCategory::Quota => name != Name::Scribe || failure.status.is_none(),
        _ => false,
    }
}

fn unclear(ticket: Ticket, refusal: &Refusal) -> bool {
    ticket.name != Name::Scribe
        && refusal.failure.status == Some(402)
        && !excludes(ticket.name, &refusal.failure)
}
