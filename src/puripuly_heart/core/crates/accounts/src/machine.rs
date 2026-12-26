use std::collections::VecDeque;

use puripuly_secrets::Secret;
use puripuly_settings::{ClaimSource, ManagedConnection};

use crate::Source;
use crate::binding::Binding;
use crate::ticket::Ticket;

const QUESTIONS: u8 = 60;
const FAILED_QUESTIONS: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goal {
    SignIn(Source),
    Prepare(Source),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reading<T> {
    Missing,
    Unreadable,
    Found(T),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    pub key: Reading<Secret>,
    pub binding: Reading<Option<Binding>>,
    pub ack_token: Reading<Secret>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub saved: ManagedConnection,
    pub resume_token: Reading<Secret>,
    pub discord: Slot,
    pub qq: Slot,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub key: Secret,
    pub reference: String,
    pub expires_at: Option<String>,
    pub user: Option<String>,
    pub id: String,
    pub ack_token: Secret,
    pub ack_expires_at: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchanged {
    pub key: Secret,
    pub reference: Option<String>,
    pub expires_at: Option<String>,
    pub user: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub delivery_id: String,
    pub reference: String,
    pub token: Secret,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edit {
    Claim(Source),
    Begin(Source, Ticket),
    Deliver {
        source: Source,
        delivery_id: String,
        reference: String,
        expires_at: Option<String>,
        ack_expires_at: Option<String>,
    },
    Settle {
        source: Source,
        reference: String,
    },
    Drop {
        source: Source,
        active: bool,
    },
    ClearRelease,
    Exchange {
        reference: Option<String>,
        expires_at: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Write {
    Settings(Edit),
    ResumeToken(Option<Secret>),
    Key(Source, Option<Secret>),
    Binding(Source, Option<Binding>),
    AckToken(Source, Option<Secret>),
    User {
        user: String,
        installation_id: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    KeysUnreadable,
    Claimed,
    ClaimUnsaved,
    OtherPending,
    Authorization,
    NotStarted,
    TokenUnreadable,
    StartUnreadable,
    Request,
    Resume,
    Stalled,
    Expired,
    Stopped,
    Unusable,
    ElsewhereInstalled,
    TokenMissing,
    Unbound,
    DeliveryLost,
    Recovering,
    Unreadable,
    AckLater,
    BindingUnstored,
    AckTokenUnstored,
    KeyUnstored,
    DeliveryUnsaved,
    KeyRequired,
    ReleaseUnverified,
    Exchange,
    ExchangeUnstored,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Write(Write),
    Outside(Outside),
    End(Result<(), Trouble>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outside {
    Authorize,
    Issue(Ticket),
    Status(Ticket),
    Resume(Ticket),
    Acknowledge(Receipt),
    Exchange,
    Pause { ms: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Standing {
    Unknown,
    Unanswered,
    Refused,
    Failed {
        expired: bool,
    },
    Active {
        reference: String,
    },
    Delivered(Delivery),
    Deliverable {
        delivery_id: String,
        reference: String,
    },
    Ready {
        again: bool,
    },
    Waiting,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Authorized(Option<Ticket>),
    Written(bool),
    Issued(Issued),
    Status(Standing),
    Resumed(Option<Standing>),
    Acknowledged(Acknowledged),
    Exchanged(Result<Exchanged, ReleaseSpent>),
    Paused,
    Cancel,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Issued {
    Key(Delivery),
    Unusable,
    Refused { busy: bool },
    Unsent,
    Failed,
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acknowledged {
    Yes,
    Later,
    Void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseSpent(pub bool);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    Nothing,
    Refused,
    Failed,
    Lost,
    Busy,
}

#[derive(Clone, Debug, PartialEq)]
enum Then {
    Claims,
    Authorize,
    Issue,
    Acknowledge(Receipt),
    Look,
    Exchanged,
    KeyCheck(Source),
    End(Result<(), Trouble>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    goal: Goal,
    kept: Kept,
    writes: VecDeque<Write>,
    then: Then,
    ticket: Option<Ticket>,
    reference: String,
    asked: Asked,
    authorized: bool,
    reissued: bool,
    to_acknowledge: bool,
    acknowledged_in_vain: bool,
    questions: u8,
    failed_questions: u8,
}

impl Goal {
    pub fn source(self) -> Source {
        match self {
            Self::SignIn(source) | Self::Prepare(source) => source,
        }
    }
}

impl<T> Reading<T> {
    pub fn found(&self) -> Option<&T> {
        match self {
            Self::Found(value) => Some(value),
            Self::Missing | Self::Unreadable => None,
        }
    }
}

impl<T> From<Option<T>> for Reading<T> {
    fn from(value: Option<T>) -> Self {
        value.map_or(Self::Missing, Self::Found)
    }
}

impl Slot {
    fn is_unreadable(&self) -> bool {
        self.key == Reading::Unreadable || self.binding == Reading::Unreadable
    }
}

impl Kept {
    pub fn slot(&self, source: Source) -> &Slot {
        match source {
            Source::Discord => &self.discord,
            Source::Qq => &self.qq,
        }
    }

    pub fn slot_mut(&mut self, source: Source) -> &mut Slot {
        match source {
            Source::Discord => &mut self.discord,
            Source::Qq => &mut self.qq,
        }
    }

    pub fn usable(&self, source: Source) -> Reading<()> {
        let slot = self.slot(source);
        let key = match &slot.key {
            Reading::Found(key) => key,
            Reading::Missing => return Reading::Missing,
            Reading::Unreadable => return Reading::Unreadable,
        };
        let proved = match &slot.binding {
            Reading::Missing => true,
            Reading::Unreadable => return Reading::Unreadable,
            Reading::Found(binding) => binding
                .as_ref()
                .is_some_and(|binding| binding.proves(source, &self.saved, key)),
        };
        proved.then_some(()).into()
    }

    pub fn apply(&mut self, write: Write) {
        match write {
            Write::Settings(edit) => edit.apply(&mut self.saved),
            Write::ResumeToken(token) => self.resume_token = token.into(),
            Write::Key(source, key) => self.slot_mut(source).key = key.into(),
            Write::Binding(source, binding) => {
                self.slot_mut(source).binding = binding.map(Some).into();
            }
            Write::AckToken(source, token) => self.slot_mut(source).ack_token = token.into(),
            Write::User { .. } => {}
        }
    }

    fn operation(&self) -> Option<(Source, &str, &str)> {
        let saved = &self.saved;
        let source = Source::parse(saved.pending_managed_operation_source.as_deref()?)?;
        let id = saved.pending_managed_operation_id.as_deref()?;
        let installation = saved.pending_managed_operation_installation_id.as_deref()?;
        let valid = Ticket::is_operation_id(id) && !installation.trim().is_empty();
        valid.then_some((source, id, installation))
    }

    fn acknowledgement(&self) -> Option<(Source, &str, &str)> {
        let saved = &self.saved;
        let filled = |text: &'_ Option<String>| text.as_ref().is_some_and(|text| !text.is_empty());
        let source = Source::parse(saved.pending_delivery_ack_source.as_deref()?)?;
        (filled(&saved.pending_delivery_ack_delivery_id)
            && filled(&saved.pending_delivery_ack_managed_credential_ref))
        .then_some(())?;
        Some((
            source,
            saved.pending_delivery_ack_delivery_id.as_deref()?,
            saved
                .pending_delivery_ack_managed_credential_ref
                .as_deref()?,
        ))
    }

    fn receipt(&self, source: Source, delivery_id: &str, reference: &str) -> Reading<Receipt> {
        let slot = self.slot(source);
        let (key, binding, token) = match (&slot.key, &slot.binding, &slot.ack_token) {
            (Reading::Found(key), Reading::Found(Some(binding)), Reading::Found(token)) => {
                (key, binding, token)
            }
            (Reading::Unreadable, ..) | (_, Reading::Unreadable, _) | (.., Reading::Unreadable) => {
                return Reading::Unreadable;
            }
            _ => return Reading::Missing,
        };
        let own = self.operation().filter(|(owner, ..)| *owner == source);
        let holds = binding.holds(source, &self.saved.installation_id, key)
            && binding.delivery_id == delivery_id
            && binding.managed_credential_ref == reference
            && own.is_none_or(|(_, id, _)| binding.operation_id == id);
        holds
            .then(|| Receipt {
                delivery_id: delivery_id.to_owned(),
                reference: reference.to_owned(),
                token: token.clone(),
            })
            .into()
    }
}

impl Edit {
    pub fn apply(self, saved: &mut ManagedConnection) {
        match self {
            Self::Claim(source) => claim(saved, source.claim()),
            Self::Begin(source, ticket) => {
                saved.installation_id.clone_from(&ticket.installation_id);
                saved.pending_managed_operation_id = Some(ticket.operation_id);
                saved.pending_managed_operation_source = Some(source.as_str().to_owned());
                saved.pending_managed_operation_installation_id = Some(ticket.installation_id);
                saved.pending_managed_operation_state = None;
            }
            Self::Deliver {
                source,
                delivery_id,
                reference,
                expires_at,
                ack_expires_at,
            } => {
                activate(saved, &reference);
                saved.active_managed_expires_at = expires_at;
                saved.pending_delivery_ack_source = Some(source.as_str().to_owned());
                saved.pending_delivery_ack_delivery_id = Some(delivery_id);
                saved.pending_delivery_ack_managed_credential_ref = Some(reference);
                saved.pending_delivery_ack_expires_at = ack_expires_at;
            }
            Self::Settle { source, reference } => {
                activate(saved, &reference);
                claim(saved, source.claim());
                let other = Some(source.other().as_str());
                if saved.pending_managed_operation_source.as_deref() != other {
                    forget_operation(saved);
                }
                forget_acknowledgement(saved);
            }
            Self::Drop { source, active } => {
                if active {
                    saved.active_managed_credential_ref = None;
                    saved.active_managed_expires_at = None;
                    saved.founder_letter_seen_credential_ref = None;
                }
                forget_operation(saved);
                if saved.pending_delivery_ack_source.as_deref() == Some(source.as_str()) {
                    forget_acknowledgement(saved);
                }
            }
            Self::ClearRelease => clear_release(saved),
            Self::Exchange {
                reference,
                expires_at,
            } => {
                let reference = reference
                    .or_else(|| saved.active_managed_credential_ref.clone())
                    .or_else(|| expires_at.clone())
                    .unwrap_or_else(|| saved.installation_id.clone());
                activate(saved, &reference);
                saved.active_managed_expires_at = expires_at;
                claim(saved, ClaimSource::Discord);
                clear_release(saved);
            }
        }
    }
}

fn claim(saved: &mut ManagedConnection, source: ClaimSource) {
    let claims = &mut saved.local_managed_claim_sources;
    *claims = ClaimSource::ALL
        .iter()
        .copied()
        .filter(|known| *known == source || claims.contains(known))
        .collect();
}

fn activate(saved: &mut ManagedConnection, reference: &str) {
    if saved.active_managed_credential_ref.as_deref() != Some(reference) {
        saved.active_managed_credential_ref = Some(reference.to_owned());
        saved.founder_letter_seen_credential_ref = None;
    }
}

fn forget_operation(saved: &mut ManagedConnection) {
    saved.pending_managed_operation_id = None;
    saved.pending_managed_operation_source = None;
    saved.pending_managed_operation_installation_id = None;
    saved.pending_managed_operation_state = None;
}

fn forget_acknowledgement(saved: &mut ManagedConnection) {
    saved.pending_delivery_ack_source = None;
    saved.pending_delivery_ack_delivery_id = None;
    saved.pending_delivery_ack_managed_credential_ref = None;
    saved.pending_delivery_ack_expires_at = None;
}

fn clear_release(saved: &mut ManagedConnection) {
    saved.release_token = None;
    saved.release_token_expires_at = None;
    saved.verified_hardware_hash = None;
    saved.verified_hardware_hash_salt_version = None;
}

impl Machine {
    pub fn begin(goal: Goal, kept: Kept) -> (Self, Effect) {
        let mut machine = Self {
            goal,
            kept,
            writes: VecDeque::new(),
            then: Then::Look,
            reference: String::new(),
            ticket: None,
            asked: Asked::Nothing,
            authorized: false,
            reissued: false,
            to_acknowledge: false,
            acknowledged_in_vain: false,
            questions: 0,
            failed_questions: 0,
        };
        let effect = machine.start();
        (machine, effect)
    }

    pub fn on_event(&mut self, event: Event) -> Effect {
        match event {
            Event::Authorized(ticket) => match ticket {
                Some(ticket) => self.authorized(ticket),
                None => end(Trouble::Authorization),
            },
            Event::Written(kept) => self.written(kept),
            Event::Issued(issued) => self.issued(issued),
            Event::Status(standing) => self.stands(standing),
            Event::Resumed(standing) => self.resumed(standing),
            Event::Acknowledged(answer) => self.acknowledged(answer),
            Event::Exchanged(answer) => self.exchanged(answer),
            Event::Paused => self.ask(),
            Event::Cancel => end(Trouble::Cancelled),
        }
    }

    fn start(&mut self) -> Effect {
        match self.goal {
            Goal::Prepare(Source::Discord) => self.claims(Then::Look),
            _ => self.look(),
        }
    }

    fn claims(&mut self, then: Then) -> Effect {
        if Source::ALL
            .iter()
            .any(|source| self.kept.slot(*source).key == Reading::Unreadable)
        {
            return end(Trouble::KeysUnreadable);
        }
        let claimed = |source: Source| {
            let known = &self.kept.saved.local_managed_claim_sources;
            known.contains(&source.claim())
        };
        let unrecorded: Vec<Source> = Source::ALL
            .into_iter()
            .filter(|source| self.kept.slot(*source).key.found().is_some() && !claimed(*source))
            .collect();
        let other = self.goal.source().other();
        let blocked = claimed(other) || unrecorded.contains(&other);
        let writes = unrecorded
            .into_iter()
            .map(|source| Write::Settings(Edit::Claim(source)))
            .collect();
        let then = if blocked {
            Then::End(Err(Trouble::Claimed))
        } else {
            then
        };
        self.write(writes, then)
    }

    fn look(&mut self) -> Effect {
        let source = self.goal.source();
        if let Some((owner, delivery_id, reference)) = self.kept.acknowledgement() {
            if owner != source {
                return end(Trouble::OtherPending);
            }
            return match self.kept.receipt(source, delivery_id, reference) {
                Reading::Found(receipt) => self.acknowledge(receipt),
                Reading::Unreadable => end(Trouble::AckLater),
                Reading::Missing => self.acknowledged(Acknowledged::Void),
            };
        }
        match self.kept.operation() {
            Some((owner, ..)) if owner != source => end(Trouble::OtherPending),
            Some(_) => self.recover(),
            None => match self.goal {
                Goal::SignIn(_) => self.claims(Then::Authorize),
                Goal::Prepare(source) => self.check_key(source),
            },
        }
    }

    fn authorized(&mut self, ticket: Ticket) -> Effect {
        self.authorized = true;
        if self.kept.resume_token == Reading::Unreadable {
            return end(Trouble::StartUnreadable);
        }
        self.ticket = Some(ticket.clone());
        let writes = [
            Write::ResumeToken(Some(ticket.token.clone())),
            Write::Settings(Edit::Begin(self.goal.source(), ticket)),
        ];
        self.write(writes.into(), Then::Issue)
    }

    fn pending_ticket(&self) -> Result<Ticket, Trouble> {
        let (_, id, installation) = self.kept.operation().ok_or(Trouble::DeliveryLost)?;
        if installation != self.kept.saved.installation_id {
            return Err(Trouble::ElsewhereInstalled);
        }
        match &self.kept.resume_token {
            Reading::Found(token) if Ticket::is_token(token.expose()) => Ok(Ticket {
                operation_id: id.to_owned(),
                installation_id: installation.to_owned(),
                token: token.clone(),
            }),
            Reading::Unreadable => Err(Trouble::TokenUnreadable),
            _ => Err(Trouble::TokenMissing),
        }
    }

    fn recover(&mut self) -> Effect {
        match self.pending_ticket() {
            Ok(ticket) => {
                self.ticket = Some(ticket);
                self.ask_again()
            }
            Err(trouble) => end(trouble),
        }
    }

    fn ask_again(&mut self) -> Effect {
        let limit = match self.goal {
            Goal::SignIn(_) => QUESTIONS,
            Goal::Prepare(_) => 1,
        };
        match self.questions {
            0 => self.ask(),
            asked if asked >= limit => end(Trouble::Recovering),
            asked => Effect::Outside(Outside::Pause {
                ms: 5000.min(1000 << (asked - 1).min(4)),
            }),
        }
    }

    fn ask(&mut self) -> Effect {
        self.questions += 1;
        Effect::Outside(Outside::Status(self.ticket().clone()))
    }

    fn resume(&mut self, to_acknowledge: bool) -> Effect {
        self.to_acknowledge = to_acknowledge;
        Effect::Outside(Outside::Resume(self.ticket().clone()))
    }

    fn issue(&self) -> Effect {
        Effect::Outside(Outside::Issue(self.ticket().clone()))
    }

    fn ticket(&self) -> &Ticket {
        self.ticket.as_ref().expect("an operation is under way")
    }

    fn issued(&mut self, issued: Issued) -> Effect {
        self.asked = match issued {
            Issued::Key(delivery) => return self.store(delivery),
            Issued::Unusable => return end(Trouble::Unusable),
            Issued::Refused { .. } | Issued::Unsent if !self.reissued => {
                return self.drop_operation(Then::End(Err(Trouble::Request)));
            }
            Issued::Refused { busy: true } => Asked::Busy,
            Issued::Refused { busy: false } => Asked::Refused,
            Issued::Failed if !self.reissued => Asked::Failed,
            Issued::Unsent | Issued::Failed | Issued::Lost => Asked::Lost,
        };
        self.ask_again()
    }

    fn stands(&mut self, standing: Standing) -> Effect {
        match standing {
            Standing::Unanswered if self.asked == Asked::Failed => return end(Trouble::Request),
            Standing::Unanswered => {
                self.failed_questions += 1;
                if self.failed_questions == FAILED_QUESTIONS {
                    return end(Trouble::Recovering);
                }
                return self.ask_again();
            }
            Standing::Unknown => {
                self.failed_questions = 0;
                return self.unknown();
            }
            _ => self.failed_questions = 0,
        }
        let refused = matches!(standing, Standing::Failed { .. }) && self.asked == Asked::Refused;
        if matches!(self.asked, Asked::Failed | Asked::Refused) {
            self.asked = Asked::Lost;
        }
        match standing {
            Standing::Active { reference } => self.active(&reference),
            Standing::Deliverable {
                delivery_id,
                reference,
            } => {
                let source = self.goal.source();
                match self.kept.receipt(source, &delivery_id, &reference) {
                    Reading::Unreadable => end(Trouble::Unreadable),
                    Reading::Found(receipt) if !self.acknowledged_in_vain => {
                        self.acknowledge(receipt)
                    }
                    _ => self.resume(true),
                }
            }
            Standing::Ready { .. } => self.resume(false),
            _ if refused => self.drop_operation(Then::End(Err(Trouble::Request))),
            other => self.settled(other),
        }
    }

    fn unknown(&mut self) -> Effect {
        match self.asked {
            Asked::Busy => self.ask_again(),
            Asked::Lost if self.may_reissue() => self.reissue(),
            Asked::Lost if self.reissued => self.ask_again(),
            Asked::Lost | Asked::Refused | Asked::Failed => {
                self.drop_operation(Then::End(Err(Trouble::Request)))
            }
            Asked::Nothing => self.drop_operation(match self.goal {
                Goal::SignIn(_) => Then::Claims,
                Goal::Prepare(source) => Then::KeyCheck(source),
            }),
        }
    }

    fn may_reissue(&self) -> bool {
        self.authorized && !self.reissued && self.goal.source() == Source::Discord
    }

    fn reissue(&mut self) -> Effect {
        self.reissued = true;
        self.issue()
    }

    fn resumed(&mut self, standing: Option<Standing>) -> Effect {
        match standing {
            None if !self.to_acknowledge => self.drop_operation(Then::End(Err(Trouble::Resume))),
            Some(Standing::Ready { again }) if !self.to_acknowledge => {
                if again && self.may_reissue() {
                    return self.reissue();
                }
                self.drop_operation(Then::End(Err(Trouble::Stalled)))
            }
            Some(standing) => self.settled(standing),
            None => self.ask_again(),
        }
    }

    fn settled(&mut self, standing: Standing) -> Effect {
        match standing {
            Standing::Delivered(delivery) => self.store(delivery),
            Standing::Refused => end(Trouble::Stopped),
            Standing::Failed { expired } => {
                let trouble = if expired {
                    Trouble::Expired
                } else {
                    Trouble::Stopped
                };
                self.drop_operation(Then::End(Err(trouble)))
            }
            _ => self.ask_again(),
        }
    }

    fn active(&mut self, reference: &str) -> Effect {
        let source = self.goal.source();
        let slot = self.kept.slot(source);
        if slot.is_unreadable() {
            return end(Trouble::Unreadable);
        }
        let bound = slot
            .key
            .found()
            .zip(slot.binding.found().and_then(Option::as_ref))
            .is_some_and(|(key, binding)| {
                binding.holds(source, &self.kept.saved.installation_id, key)
                    && binding.managed_credential_ref == reference
                    && binding.operation_id == self.ticket().operation_id
            });
        if bound {
            self.settle(reference.to_owned())
        } else {
            end(Trouble::Unbound)
        }
    }

    fn store(&mut self, delivery: Delivery) -> Effect {
        let source = self.goal.source();
        if self.kept.slot(source).is_unreadable() {
            return end(Trouble::Unreadable);
        }
        let ticket = self.ticket();
        let installation_id = ticket.installation_id.clone();
        let binding = Binding::new(
            source,
            &installation_id,
            &ticket.operation_id,
            &delivery.id,
            &delivery.reference,
            &delivery.key,
        );
        let receipt = Receipt {
            delivery_id: delivery.id.clone(),
            reference: delivery.reference.clone(),
            token: delivery.ack_token.clone(),
        };
        self.acknowledged_in_vain = false;
        let mut writes = VecDeque::from([
            Write::Binding(source, Some(binding)),
            Write::AckToken(source, Some(delivery.ack_token)),
            Write::Key(source, Some(delivery.key)),
            Write::Settings(Edit::Deliver {
                source,
                delivery_id: delivery.id,
                reference: delivery.reference,
                expires_at: delivery.expires_at,
                ack_expires_at: delivery.ack_expires_at,
            }),
        ]);
        if let Some(user) = delivery.user.filter(|_| source == Source::Discord) {
            writes.push_back(Write::User {
                user,
                installation_id,
            });
        }
        self.write(writes, Then::Acknowledge(receipt))
    }

    fn acknowledge(&mut self, receipt: Receipt) -> Effect {
        self.reference.clone_from(&receipt.reference);
        Effect::Outside(Outside::Acknowledge(receipt))
    }

    fn acknowledged(&mut self, answer: Acknowledged) -> Effect {
        match answer {
            Acknowledged::Yes => self.settle(self.reference.clone()),
            Acknowledged::Later => end(Trouble::AckLater),
            Acknowledged::Void => {
                self.acknowledged_in_vain = true;
                let source = self.goal.source();
                match self.kept.operation() {
                    Some((owner, ..)) if owner == source && self.ticket.is_some() => {
                        self.resume(true)
                    }
                    Some((owner, ..)) if owner == source => self.recover(),
                    _ => end(Trouble::DeliveryLost),
                }
            }
        }
    }

    fn settle(&mut self, reference: String) -> Effect {
        let source = self.goal.source();
        let mut writes = VecDeque::from([
            Write::Settings(Edit::Settle { source, reference }),
            Write::AckToken(source, None),
        ]);
        if self
            .kept
            .operation()
            .is_none_or(|(owner, ..)| owner == source)
        {
            writes.push_back(Write::ResumeToken(None));
        }
        self.write(writes, Then::End(Ok(())))
    }

    fn drop_operation(&mut self, then: Then) -> Effect {
        let source = self.goal.source();
        let slot = self.kept.slot(source);
        let binding = slot.binding.found().and_then(Option::as_ref);
        let active = binding.is_some_and(|binding| {
            self.kept.saved.active_managed_credential_ref.as_ref()
                == Some(&binding.managed_credential_ref)
                && binding.operation_id == self.ticket().operation_id
        });
        let writes = [
            Write::Settings(Edit::Drop { source, active }),
            Write::AckToken(source, None),
            Write::ResumeToken(None),
        ];
        self.write(writes.into(), then)
    }

    fn check_key(&mut self, source: Source) -> Effect {
        if self.kept.slot(source).is_unreadable() {
            return end(Trouble::Unreadable);
        }
        if self.kept.usable(source) == Reading::Found(()) {
            return Effect::End(Ok(()));
        }
        let filled =
            |text: &Option<String>| text.as_ref().is_some_and(|text| !text.trim().is_empty());
        let saved = &self.kept.saved;
        if source == Source::Qq || !filled(&saved.release_token) {
            return end(Trouble::KeyRequired);
        }
        if filled(&saved.verified_hardware_hash)
            && saved.verified_hardware_hash_salt_version.is_some()
        {
            return Effect::Outside(Outside::Exchange);
        }
        self.write(
            [Write::Settings(Edit::ClearRelease)].into(),
            Then::End(Err(Trouble::ReleaseUnverified)),
        )
    }

    fn exchanged(&mut self, answer: Result<Exchanged, ReleaseSpent>) -> Effect {
        let source = self.goal.source();
        let exchanged = match answer {
            Ok(exchanged) => exchanged,
            Err(ReleaseSpent(spent)) => {
                let clear = spent.then_some(Write::Settings(Edit::ClearRelease));
                return self.write(
                    clear.into_iter().collect(),
                    Then::End(Err(Trouble::Exchange)),
                );
            }
        };
        let mut writes = VecDeque::from([Write::Key(source, Some(exchanged.key))]);
        if let Some(user) = exchanged.user {
            writes.push_back(Write::User {
                user,
                installation_id: self.kept.saved.installation_id.clone(),
            });
        }
        writes.extend([
            Write::Binding(source, None),
            Write::Settings(Edit::Exchange {
                reference: exchanged.reference,
                expires_at: exchanged.expires_at,
            }),
        ]);
        self.write(writes, Then::Exchanged)
    }

    fn write(&mut self, writes: VecDeque<Write>, then: Then) -> Effect {
        self.writes = writes;
        self.then = then;
        self.next_write()
    }

    fn next_write(&mut self) -> Effect {
        match self.writes.front() {
            Some(write) => Effect::Write(write.clone()),
            None => {
                let then = self.then.clone();
                self.go_on(then)
            }
        }
    }

    fn go_on(&mut self, then: Then) -> Effect {
        match then {
            Then::Look => self.look(),
            Then::KeyCheck(source) => self.check_key(source),
            Then::Claims => self.claims(Then::Authorize),
            Then::Authorize => Effect::Outside(Outside::Authorize),
            Then::Issue => self.issue(),
            Then::Acknowledge(receipt) => self.acknowledge(receipt),
            Then::Exchanged => Effect::End(Ok(())),
            Then::End(result) => Effect::End(result),
        }
    }

    fn written(&mut self, kept: bool) -> Effect {
        let write = self.writes.pop_front().expect("a write is under way");
        if kept {
            self.kept.apply(write);
            return self.next_write();
        }
        match write {
            Write::User { .. } => self.next_write(),
            _ if self.then == Then::Exchanged => end(Trouble::ExchangeUnstored),
            Write::Key(..) => end(Trouble::KeyUnstored),
            Write::Binding(..) => end(Trouble::BindingUnstored),
            Write::AckToken(_, Some(_)) => end(Trouble::AckTokenUnstored),
            Write::ResumeToken(Some(_)) => end(Trouble::NotStarted),
            Write::Settings(Edit::Begin(..)) => self.write(
                [Write::ResumeToken(None)].into(),
                Then::End(Err(Trouble::NotStarted)),
            ),
            Write::Settings(Edit::Claim(_)) => end(Trouble::ClaimUnsaved),
            Write::Settings(Edit::Deliver { .. }) => end(Trouble::DeliveryUnsaved),
            Write::Settings(Edit::Settle { .. }) => end(Trouble::AckLater),
            Write::Settings(Edit::Drop { .. }) => match self.then.clone() {
                Then::End(result) => Effect::End(result),
                _ => end(Trouble::NotStarted),
            },
            Write::AckToken(_, None)
            | Write::ResumeToken(None)
            | Write::Settings(Edit::ClearRelease | Edit::Exchange { .. }) => self.next_write(),
        }
    }
}

fn end(trouble: Trouble) -> Effect {
    Effect::End(Err(trouble))
}

#[cfg(test)]
mod every_order;
