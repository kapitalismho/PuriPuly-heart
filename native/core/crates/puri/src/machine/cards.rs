use std::sync::Arc;

use puripuly_base::{Failure, Time};
use puripuly_messages::{Message, OperationStatus, SetupResult};
use puripuly_secrets::Secret;
use serde_json::{Value, json};

use super::{
    Answer, Bundle, Effect, EntryState, Job, KeyEntry, Link, Machine, Made, Offer, Reply,
    ReportState, Scope, joined, rejected, unavailable,
};
use crate::app::{Checked, Done};
use crate::context;
use crate::conversation::{NOTICE, Role, user};
use crate::provider::{self, Destination};

impl Machine {
    pub(super) fn cancel_entry(&mut self, now: Time, id: &str) {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) else {
            return;
        };
        entry.state = EntryState::Over;
        let provider = entry.provider.id;
        self.links.retain(|link| link.entry.as_deref() != Some(id));
        self.watched.take_if(|(watched, _)| *watched == provider);
        let text = format!("{NOTICE} secure_entry provider={provider} result=cancelled");
        self.quiet_notice(now, &text);
    }

    pub(super) fn enter_key(&mut self, reply: Reply, id: String, secret: Secret) {
        let current = |entry: &&mut KeyEntry| entry.id == id && entry.shown();
        let Some(entry) = self.entries.iter_mut().find(current) else {
            return self.answer(reply, rejected("stale_request"));
        };
        if secret.expose().trim().is_empty() {
            return self.answer(reply, rejected("empty_credential"));
        }
        if matches!(entry.state, EntryState::Verifying(_)) {
            return self.answer(reply, rejected("verification_in_progress"));
        }
        self.jobs += 1;
        let job = self.jobs;
        entry.state = EntryState::Verifying(job);
        let provider = entry.provider;
        self.watched = Some((provider.id, self.scope.clone()));
        self.entering.insert(job, reply);
        self.push(Effect::EnterKey(job, provider.secret, secret));
    }

    pub(super) fn key_entered(&mut self, now: Time, job: Job, checked: Checked) {
        let Some(reply) = self.entering.remove(&job) else {
            return;
        };
        let done = match &checked {
            Checked::Verified => Done::applied(),
            Checked::Replaced => Done::new(OperationStatus::Cancelled).code("replaced"),
            Checked::Failed { message, failure } => Done {
                message: Some(
                    message
                        .clone()
                        .unwrap_or_else(|| Message::new("error.api_key_invalid")),
                ),
                diagnostic_id: failure.as_ref().map(|failure| failure.id.clone()),
                ..Done::new(OperationStatus::Failed).code("verification_failed")
            },
        };
        self.answer(reply, done);
        let waiting = |entry: &&mut KeyEntry| entry.state == EntryState::Verifying(job);
        if let Some(entry) = self.entries.iter_mut().find(waiting) {
            entry.failed = matches!(checked, Checked::Failed { .. });
            if checked == Checked::Replaced {
                entry.state = EntryState::Ready;
                return;
            }
            let provider = entry.provider.id;
            self.key_checked(now, provider, &checked);
        }
    }

    pub(super) fn key_checked(&mut self, now: Time, provider: &str, checked: &Checked) {
        let verified = *checked == Checked::Verified;
        if !matches!(&self.watched, Some((watched, _)) if *watched == provider) {
            return;
        }
        let scope = match verified {
            true => self.watched.take().map(|(_, scope)| scope),
            false => None,
        };
        let theirs = |entry: &&mut KeyEntry| entry.provider.id == provider;
        if let Some(entry) = self.entries.iter_mut().find(theirs) {
            if verified {
                entry.state = EntryState::Over;
            } else if matches!(entry.state, EntryState::Verifying(_)) {
                entry.state = EntryState::Ready;
            }
        }
        let mut text = format!(
            "{NOTICE} key_verification provider={provider} result={}",
            if verified { "success" } else { "failed" }
        );
        if let Checked::Failed { failure, .. } = checked {
            let code = failure.as_ref().map(|failure| failure.code.as_str());
            text.push_str(" code=");
            text.push_str(code.unwrap_or("verification_failed"));
            if let Some(failure) = failure {
                text.push_str(" diagnostics=");
                text.push_str(&described(failure).to_string());
            }
        }
        match scope {
            Some(scope) => {
                let modules = joined(&scope, &context::about_provider(provider));
                self.accept_notice(now, text, Scope { modules, ..scope });
            }
            None => self.quiet_notice(now, &text),
        }
    }

    pub(super) fn open_setup(&mut self, reply: Reply, id: &str) {
        let current = |link: &&Link| link.id == id && link.shown;
        let link = self.links.iter().find(current);
        let Some(link) = link else {
            return self.answer(reply, rejected("stale_action"));
        };
        let result = match provider::destination(&link.action) {
            Some(Destination::Page(url)) => SetupResult {
                url: Some(url.to_owned()),
                sign_in: None,
            },
            Some(Destination::SignIn(account)) => SetupResult {
                url: None,
                sign_in: Some(account.to_owned()),
            },
            None => return self.answer(reply, rejected("stale_action")),
        };
        self.push(Effect::Answer(reply, Answer::Setup(result)));
    }

    pub(super) fn send_report(&mut self, reply: Reply, id: String) {
        if !self.enabled {
            return self.answer(reply, unavailable());
        }
        let ticket = self.id()[..16].to_uppercase();
        let Some(offer) = self.offers.iter_mut().find(|offer| offer.id == id) else {
            return self.answer(reply, rejected("unknown_offer"));
        };
        match offer.state {
            ReportState::Sending | ReportState::Sent => {
                return self.answer(reply, Done::applied());
            }
            ReportState::Offered | ReportState::Failed => {}
            _ => return self.answer(reply, rejected("unavailable_offer")),
        }
        offer.clicked = true;
        offer.state = ReportState::Sending;
        let ticket = offer
            .ticket
            .get_or_insert_with(|| {
                offer.archive = Arc::new(self.conversation.archive().to_vec());
                format!("PP-{ticket}")
            })
            .clone();
        let bundle = Bundle {
            ticket,
            summary: offer.summary.clone(),
            archive: offer.archive.clone(),
            made: offer.made.clone(),
        };
        let job = self.job();
        self.reporting.insert(job, (reply, id));
        self.push(Effect::Report(job, bundle));
    }

    pub(super) fn reported(
        &mut self,
        job: Job,
        made: Option<Made>,
        result: Result<(), Box<Failure>>,
    ) {
        let Some((reply, id)) = self.reporting.remove(&job) else {
            return;
        };
        let Some(offer) = self.offers.iter_mut().find(|offer| offer.id == id) else {
            return;
        };
        if let Err(failure) = result {
            offer.state = ReportState::Failed;
            if made.is_some() {
                offer.archive = Arc::default();
            }
            offer.made = made;
            let mut done = Done::new(OperationStatus::Failed).told("agent_chat.report.failed");
            done.diagnostic_id = Some(failure.id.clone());
            self.push(Effect::Failed(failure, false));
            return self.answer(reply, done);
        }
        offer.state = ReportState::Sent;
        offer.archive = Arc::default();
        offer.made = None;
        let ticket = offer.ticket.clone().unwrap_or_default();
        self.answer(reply, Done::applied());
        let text = format!("{NOTICE} support_report sent ticket={ticket}");
        self.conversation
            .display_alone(Role::Notice, text.clone(), None);
        self.conversation
            .record(json!({ "type": "support_report", "role": "system", "content": text }));
        self.quiet
            .push_back((self.conversation.said().len(), user(&text)));
        let message = Message::new("agent_chat.report.sent").with("ticket", ticket.as_str());
        let text = (self.words)(&message).unwrap_or(ticket);
        self.conversation.display(Role::Puri, text, Some(message));
    }
}

fn described(failure: &Failure) -> Value {
    json!({
        "diagnostic_id": failure.id,
        "component": failure.component,
        "operation": failure.operation,
        "code": failure.code,
        "category": failure.category,
        "status_code": failure.status,
        "retry_after_ms": failure.retry_after_ms,
        "fields": failure.fields,
    })
}

impl KeyEntry {
    pub(crate) fn shown(&self) -> bool {
        matches!(self.state, EntryState::Ready | EntryState::Verifying(_))
    }
}

impl ReportState {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Offered => "offered",
            Self::Sending => "sending",
            Self::Sent => "sent",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
            Self::Cancelled => "cancelled",
        }
    }
}

impl Offer {
    pub(super) fn to_model(&self) -> Value {
        let mut told = json!({
            "status": self.state.as_str(),
            "offer_id": self.id,
            "displayed": self.displayed,
            "clicked": self.clicked,
        });
        if self.state == ReportState::Sent {
            told["ticket"] = self.ticket.clone().into();
        }
        told
    }
}
