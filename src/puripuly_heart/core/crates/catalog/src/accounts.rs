use puripuly_settings::Settings;
use puripuly_view::ManagedStatus;
use serde_json::{Map, Value, json};

use crate::arguments::Account;
use crate::diagnostics::Diagnostic;
use crate::receipt::{Outcome, Status};
use crate::status::Base;

#[derive(Clone, Copy, Debug)]
pub struct ChatGptStatus<'a> {
    pub signed_in: Option<bool>,
    pub in_progress: bool,
    pub sign_in_required: bool,
    pub failure: Option<&'a Diagnostic>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage<'a> {
    pub stale: bool,
    pub failure: Option<&'a Diagnostic>,
}

#[derive(Clone, Copy, Debug)]
pub struct Challenge<'a> {
    pub operation_id: &'a str,
    pub provider: Account,
    pub authorization_url: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct AuthStatus<'a> {
    pub action: &'a str,
    pub prompt_kind: &'a str,
    pub failure_kind: &'a str,
    pub challenge: Option<Challenge<'a>>,
}

impl Base<'_> {
    pub fn accounts_status(
        self,
        chatgpt: ChatGptStatus<'_>,
        managed: &ManagedStatus,
        usage: Usage<'_>,
    ) -> Value {
        let mut account = json!({
            "available": true,
            "signed_in": chatgpt.signed_in,
            "in_progress": chatgpt.in_progress,
            "sign_in_required": chatgpt.signed_in.map(|_| chatgpt.sign_in_required),
        });
        if let Some(failure) = chatgpt.failure {
            account["diagnostics"] = failure.to_json();
            account["diagnostic_id"] = failure.field("diagnostic_id");
        }
        let availability = match managed.remaining_percent {
            Some(_) => "cached",
            None if usage.stale => "stale",
            None => "unknown",
        };
        let mut trial = json!({
            "available": managed.available,
            "selected": managed.selected,
            "credential_present": managed.selected.then_some(managed.key_present),
            "in_progress": managed.in_progress,
            "provider": managed.provider,
            "trial": managed.trial.as_deref().unwrap_or("unknown"),
            "budget": {
                "unit": "percent",
                "availability": availability,
                "remaining_percent": managed.remaining_percent,
                "freshness": "unknown",
            },
        });
        if let Some(failure) = usage.failure {
            trial["diagnostics"] = failure.to_json();
        }
        self.answer(json!({ "chatgpt": account, "managed": trial }))
    }

    pub fn auth_status(
        self,
        settings: &Settings,
        status: AuthStatus<'_>,
        chatgpt: ChatGptStatus<'_>,
    ) -> Value {
        let challenge = status.challenge.map(|challenge| {
            json!({
                "operation_id": challenge.operation_id,
                "provider": challenge.provider.as_str(),
                "authorization_url": challenge.authorization_url,
            })
        });
        self.answer(json!({
            "action": status.action,
            "prompt_kind": status.prompt_kind,
            "failure_kind": status.failure_kind,
            "consent_accepted": settings.state.peer_translation.eula_accepted,
            "challenge": challenge,
            "chatgpt": {
                "signed_in": chatgpt.signed_in,
                "in_progress": chatgpt.in_progress,
                "sign_in_required": chatgpt.sign_in_required,
                "diagnostics": chatgpt.failure.map(Diagnostic::to_json),
                "diagnostic_id": chatgpt.failure.map(|failure| failure.field("diagnostic_id")),
            },
        }))
    }
}

impl Outcome {
    pub fn signed_in(saved: Self, account: Account) -> Self {
        let mut outcome = Self::new(saved.status)
            .with("provider", account.as_str())
            .with("authorization", "complete");
        outcome.details.extend(saved.details);
        outcome
    }

    pub fn not_signed_in(status: Status, account: Account, reason: &str) -> Self {
        Self::new(status)
            .with("provider", account.as_str())
            .with("reason", reason)
    }

    pub fn chatgpt_signed_in(first: bool) -> Self {
        Self::signed_in(Self::new(Status::Applied), Account::Chatgpt)
            .with("first_sign_in", first)
            .because(None)
    }

    pub fn chatgpt_not_signed_in(code: &str, failure: &Diagnostic) -> Self {
        let status = match code {
            "access_denied" | "plan_scope_missing" => Status::Rejected,
            _ => Status::Failed,
        };
        Self::not_signed_in(status, Account::Chatgpt, code).because(Some(failure))
    }

    pub fn chatgpt_signed_out(
        credentials_removed: bool,
        remote_revoked: bool,
        failure: Option<&Diagnostic>,
    ) -> Self {
        let (status, scope) = match (credentials_removed, remote_revoked) {
            (true, true) => (Status::Applied, "remote_revoked"),
            (true, false) => (Status::Applied, "local_only"),
            (false, true) => (Status::Failed, "remote_revoked"),
            (false, false) => (Status::Failed, "unknown"),
        };
        Self::new(status)
            .with("provider", Account::Chatgpt.as_str())
            .with("local_credentials_removed", credentials_removed)
            .with("remote_revoked", remote_revoked)
            .with("scope", scope)
            .because(failure)
    }

    pub fn signed_out(saved: Self, account: Account) -> Self {
        saved
            .with("provider", account.as_str())
            .with("scope", "local_only")
    }

    pub fn pending_authorization() -> Self {
        Self::new(Status::ActionRequired).with("action", "resolve_pending_managed_authorization")
    }

    pub fn usage_checked(remaining_percent: Option<u8>, used_up: bool) -> Self {
        let (status, access) = if used_up {
            (Status::Failed, "unusable")
        } else {
            (Status::Applied, "usable")
        };
        Self::new(status)
            .with("managed_access", access)
            .with("managed_remaining_percent", remaining_percent)
    }

    pub fn usage_unknown(refused: bool, failure: Option<&Diagnostic>) -> Self {
        Self::new(Status::Failed)
            .with(
                "managed_access",
                if refused { "unusable" } else { "unknown" },
            )
            .with("diagnostics", failure.map(Diagnostic::to_json))
    }

    pub fn no_managed_key() -> Self {
        Self::new(Status::ActionRequired).with("reason", "credential_unavailable")
    }

    fn because(mut self, failure: Option<&Diagnostic>) -> Self {
        let evidence = json!({
            "diagnostics": failure.map(Diagnostic::to_json),
            "diagnostic_id": failure.map(|failure| failure.field("diagnostic_id")),
            "secondary_diagnostics": [],
            "secondary_omitted_count": 0,
            "secondary_truncated": false,
        });
        if let Value::Object(evidence) = evidence {
            self.details.extend::<Map<String, Value>>(evidence);
        }
        self
    }
}
