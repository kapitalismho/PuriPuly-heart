use puripuly_base::{Failure, FailureCategory};
use puripuly_messages::{Message, Value};

use crate::Source;
use crate::machine::{Goal, Trouble};
use crate::owner::{Refusal, Refused};
use crate::rejection::{QqTrouble, Rejection, Stuck};

#[derive(Default)]
pub struct Causes {
    pub halt: Option<Halt>,
    pub request: Option<Rejection>,
    pub question: Option<Rejection>,
    pub storage: Option<Failure>,
}

pub struct Halt {
    pub message: Message,
    pub failure: Failure,
}

impl Halt {
    pub fn new(id: &str, failure: Failure) -> Self {
        Self {
            message: Message::new(id),
            failure,
        }
    }

    pub fn at_discord(rejection: &Rejection) -> Self {
        Self::new(discord_text(rejection), rejection.failure())
    }

    pub fn of_identity(failure: Failure) -> Self {
        let id = if failure.category == FailureCategory::Configuration
            && failure.fields.contains_key("network_error_kind")
        {
            "discord_auth.error.network_configuration"
        } else {
            "discord_auth.error.retry"
        };
        Self::new(id, failure)
    }
}

impl Refusal {
    pub fn new(refused: Refused, code: &'static str, message: Option<&str>) -> Self {
        Self {
            refused,
            code,
            message: message.map(Message::new),
            failure: None,
        }
    }

    pub fn with(self, failure: Option<Failure>) -> Self {
        Self { failure, ..self }
    }

    pub fn used_up() -> Self {
        Self::new(Refused::ActionRequired, "managed_trial_exhausted", None)
    }

    pub fn in_progress(refused: Refused) -> Self {
        let message = Some("dashboard.managed_auth_pending");
        Self::new(refused, "in_progress", message)
    }

    pub fn of(goal: Goal, trouble: Trouble, causes: Causes) -> Self {
        if trouble == Trouble::Cancelled {
            return Self::new(Refused::Cancelled, "cancelled", None);
        }
        let (message, resumable) = match goal {
            Goal::SignIn(Source::Qq) | Goal::Prepare(Source::Qq) => qq(trouble, &causes),
            Goal::SignIn(Source::Discord) | Goal::Prepare(Source::Discord) => {
                discord(goal, trouble, &causes)
            }
        };
        let (refused, code) = match (goal, resumable) {
            (Goal::SignIn(Source::Qq), true) => {
                (Refused::ActionRequired, "resolve_pending_authorization")
            }
            (Goal::SignIn(Source::Qq), false) => (Refused::Rejected, "authorization_failed"),
            (Goal::SignIn(Source::Discord), true) => {
                (Refused::ActionRequired, "authorization_failed")
            }
            (Goal::SignIn(Source::Discord), false) => (Refused::Failed, "authorization_failed"),
            (Goal::Prepare(_), true) => (Refused::ActionRequired, "translation_unavailable"),
            (Goal::Prepare(_), false) => (Refused::Failed, "translation_unavailable"),
        };
        Self {
            refused,
            code,
            message: Some(message),
            failure: Some(causes.failure(goal, trouble)),
        }
    }
}

impl Causes {
    fn failure(self, goal: Goal, trouble: Trouble) -> Failure {
        let refused = |rejection: Rejection| rejection.failure();
        let cause = match trouble {
            Trouble::Authorization => self.halt.map(|halt| halt.failure),
            Trouble::Request | Trouble::Resume | Trouble::Unusable => self.request.map(refused),
            Trouble::Recovering
            | Trouble::Expired
            | Trouble::Stopped
            | Trouble::Stalled
            | Trouble::DeliveryLost => self.question.or(self.request).map(refused),
            Trouble::AckLater => self.question.map(refused).or(self.storage),
            _ => self.storage,
        };
        let (operation, source) = match goal {
            Goal::SignIn(source) => ("sign_in", source),
            Goal::Prepare(source) => ("prepare", source),
        };
        let failure = Failure::new(
            "managed_auth",
            operation,
            trouble.code(),
            trouble.category(),
        )
        .with("source", source.as_str());
        match cause {
            Some(cause) => failure.because(cause),
            None => failure,
        }
    }
}

impl Trouble {
    pub fn code(self) -> &'static str {
        match self {
            Self::Claimed => "managed_already_claimed",
            Self::ClaimUnsaved => "managed_claim_save_failed",
            Self::OtherPending => "managed_other_source_pending",
            Self::Authorization => "managed_authorization_failed",
            Self::NotStarted => "managed_operation_not_started",
            Self::TokenUnreadable | Self::StartUnreadable => {
                "managed_operation_resume_token_unreadable"
            }
            Self::Request => "managed_issue_failed",
            Self::Resume => "managed_operation_resume_failed",
            Self::Stalled => "operation_resume_failed",
            Self::Expired => "managed_operation_authorization_expired",
            Self::Stopped => "managed_operation_action_required",
            Self::Unusable => "managed_delivery_protocol_mismatch",
            Self::ElsewhereInstalled => "managed_operation_installation_mismatch",
            Self::TokenMissing => "managed_operation_resume_token_missing",
            Self::Unbound => "managed_operation_active_key_unbound",
            Self::DeliveryLost => "managed_delivery_ack_state_missing",
            Self::Recovering => "managed_operation_recovery_pending",
            Self::Unreadable | Self::KeysUnreadable => "managed_key_unreadable",
            Self::AckLater => "managed_delivery_ack_pending",
            Self::BindingUnstored => "managed_binding_store_failed",
            Self::AckTokenUnstored => "managed_delivery_ack_store_failed",
            Self::KeyUnstored => "managed_key_store_failed",
            Self::DeliveryUnsaved => "managed_delivery_save_failed",
            Self::KeyRequired => "managed_key_required",
            Self::ReleaseUnverified => "managed_release_unverified",
            Self::Cancelled => "cancelled",
        }
    }

    fn category(self) -> FailureCategory {
        match self {
            Self::ClaimUnsaved
            | Self::NotStarted
            | Self::TokenUnreadable
            | Self::StartUnreadable
            | Self::Unreadable
            | Self::KeysUnreadable
            | Self::BindingUnstored
            | Self::AckTokenUnstored
            | Self::KeyUnstored
            | Self::DeliveryUnsaved => FailureCategory::Persistence,
            Self::Claimed
            | Self::OtherPending
            | Self::Authorization
            | Self::Expired
            | Self::KeyRequired
            | Self::ReleaseUnverified => FailureCategory::Authorization,
            _ => FailureCategory::Provider,
        }
    }
}

fn discord(goal: Goal, trouble: Trouble, causes: &Causes) -> (Message, bool) {
    let halted = causes.halt.as_ref().map(|halt| halt.message.clone());
    let refused = || causes.request.as_ref().map_or(DISCORD_RETRY, discord_text);
    let preparing = matches!(goal, Goal::Prepare(_));
    let is_full = |rejection: &Rejection| rejection.is("global_cap_reached");
    let id = match trouble {
        Trouble::Claimed => "discord_auth.error.already_claimed_qq",
        Trouble::ClaimUnsaved => "managed_auth.error.claim_conflict",
        Trouble::OtherPending => "discord_auth.error.other_source_pending",
        Trouble::Request | Trouble::Resume => refused(),
        Trouble::Expired => "discord_auth.error.authorization_expired",
        Trouble::Stopped
        | Trouble::StartUnreadable
        | Trouble::Unusable
        | Trouble::ElsewhereInstalled
        | Trouble::TokenMissing
        | Trouble::Unbound
        | Trouble::DeliveryLost
        | Trouble::KeyRequired => "discord_auth.error.action_required",
        Trouble::Recovering if causes.question.as_ref().is_some_and(is_full) => {
            "discord_auth.error.daily_cap"
        }
        Trouble::Recovering | Trouble::TokenUnreadable => "discord_auth.error.recovery_pending",
        Trouble::Unreadable if !preparing => "discord_auth.error.recovery_pending",
        Trouble::ReleaseUnverified => "managed_release.restart",
        Trouble::Unreadable
        | Trouble::KeysUnreadable
        | Trouble::AckLater
        | Trouble::BindingUnstored
        | Trouble::AckTokenUnstored
        | Trouble::KeyUnstored
        | Trouble::DeliveryUnsaved
            if preparing =>
        {
            "managed_release.retry"
        }
        _ => DISCORD_RETRY,
    };
    let message = halted.unwrap_or_else(|| Message::new(id));
    let resumable = [
        ".action_required",
        ".authorization_expired",
        ".other_source_pending",
        ".recovery_pending",
    ]
    .iter()
    .any(|end| message.id.ends_with(end))
        || matches!(
            trouble,
            Trouble::Recovering
                | Trouble::AckLater
                | Trouble::BindingUnstored
                | Trouble::AckTokenUnstored
        );
    (message, resumable)
}

const DISCORD_RETRY: &str = "discord_auth.error.retry";

fn discord_text(rejection: &Rejection) -> &'static str {
    if rejection.is_misconfigured() {
        return "discord_auth.error.network_configuration";
    }
    match rejection.stuck {
        Some(Stuck::Expired) => return "discord_auth.error.expired",
        Some(Stuck::Stopped) => return "discord_auth.error.action_required",
        None => {}
    }
    match rejection.subcode.as_deref().unwrap_or_default() {
        "authorization_expired" | "discord_oauth_session_expired" | "oauth_session_expired" => {
            "discord_auth.error.expired"
        }
        "device_public_key_registered"
        | "discord_legacy_cleanup_required"
        | "installation_binding_mismatch"
        | "installation_upgrade_required" => "discord_auth.error.action_required",
        "discord_account_too_new" => "discord_auth.error.account_too_new",
        "discord_email_unverified" => "discord_auth.error.email_unverified",
        "discord_lifetime_used" => "discord_auth.error.lifetime_used",
        "global_cap_reached" => "discord_auth.error.daily_cap",
        "hardware_duplicate" => "discord_auth.error.hardware_duplicate",
        _ if rejection.code == "authorization_expired" => "discord_auth.error.expired",
        _ => DISCORD_RETRY,
    }
}

fn qq(trouble: Trouble, causes: &Causes) -> (Message, bool) {
    if let Some(halt) = &causes.halt {
        return (halt.message.clone(), false);
    }
    let request = causes.request.as_ref();
    let network = request.and_then(|rejection| Some(qq_network(rejection.transport?)));
    let message = match trouble {
        Trouble::Request => request.map_or_else(
            || Message::new("qq_auth.error.key_unavailable"),
            |rejection| match network {
                Some(id) => Message::new(id),
                None => qq_text(rejection),
            },
        ),
        Trouble::Resume => {
            request.map_or_else(|| Message::new("qq_auth.error.key_unavailable"), qq_text)
        }
        Trouble::Recovering => Message::new(network.unwrap_or("qq_auth.error.recovery_pending")),
        _ => Message::new(match trouble {
            Trouble::Claimed => "qq_auth.error.already_claimed_discord",
            Trouble::ClaimUnsaved => "managed_auth.error.claim_conflict",
            Trouble::OtherPending => "qq_auth.error.other_source_pending",
            Trouble::KeysUnreadable | Trouble::NotStarted | Trouble::StartUnreadable => {
                "qq_auth.error.local_storage_unavailable"
            }
            Trouble::Expired => "qq_auth.error.authorization_expired",
            Trouble::Stalled => "qq_auth.error.rate_limited",
            Trouble::TokenUnreadable | Trouble::Unreadable => "qq_auth.error.recovery_pending",
            Trouble::DeliveryLost => "qq_auth.error.managed_secret_missing",
            Trouble::AckLater | Trouble::BindingUnstored => "qq_auth.error.delivery_ack_pending",
            Trouble::AckTokenUnstored | Trouble::KeyUnstored | Trouble::DeliveryUnsaved => {
                "qq_auth.error.key_unavailable"
            }
            Trouble::KeyRequired => "qq_managed_auth.required",
            _ => "qq_auth.error.action_required",
        }),
    };
    let resumable = message.id.ends_with(".action_required")
        || message.id.ends_with(".recovery_pending")
        || matches!(
            trouble,
            Trouble::Recovering
                | Trouble::DeliveryLost
                | Trouble::AckLater
                | Trouble::BindingUnstored
        );
    (message, resumable)
}

fn qq_network(error: puripuly_network::TransportError) -> &'static str {
    use puripuly_network::TransportError;
    match error {
        TransportError::Timeout => "qq_auth.error.network_timeout",
        TransportError::Tls => "qq_auth.error.network_tls",
        TransportError::Proxy => "qq_auth.error.network_proxy",
        TransportError::Network => "qq_auth.error.network_network",
        TransportError::Misconfigured(_) => "qq_auth.error.network_configuration",
    }
}

fn qq_text(rejection: &Rejection) -> Message {
    let id = match rejection.qq_trouble() {
        QqTrouble::Credential => "qq_auth.error.credential_mismatch",
        QqTrouble::LifetimeUsed => "qq_auth.error.lifetime_used",
        QqTrouble::RateLimited => {
            let message = Message::new("qq_auth.error.rate_limited");
            return match rejection.retry_after_ms {
                Some(ms) => message.with("retry_after_ms", Value::Number(ms.into())),
                None => message,
            };
        }
        QqTrouble::KeyUnavailable if rejection.code != "internal_error" => {
            "qq_auth.error.key_unavailable"
        }
        QqTrouble::KeyUnavailable | QqTrouble::BrokerUnavailable => {
            "qq_auth.error.broker_unavailable"
        }
    };
    Message::new(id)
}

#[cfg(test)]
mod tests {
    use puripuly_network::TransportError;

    use super::*;

    #[test]
    fn a_person_is_told_what_kept_the_request_from_arriving() {
        let retry = "discord_auth.error.retry";
        for (error, qq, discord) in [
            (TransportError::Timeout, "network_timeout", retry),
            (TransportError::Tls, "network_tls", retry),
            (TransportError::Proxy, "network_proxy", retry),
            (TransportError::Network, "network_network", retry),
            (
                TransportError::Misconfigured("invalid_proxy"),
                "network_configuration",
                "discord_auth.error.network_configuration",
            ),
        ] {
            let qq = format!("qq_auth.error.{qq}");
            for (source, id) in [(Source::Qq, qq.as_str()), (Source::Discord, discord)] {
                let causes = Causes {
                    request: Some(Rejection::transport("issue", error, true)),
                    ..Causes::default()
                };
                let refusal = Refusal::of(Goal::SignIn(source), Trouble::Request, causes);
                assert_eq!(refusal.message.unwrap().id, id, "{error:?}");
            }
        }
    }
}
