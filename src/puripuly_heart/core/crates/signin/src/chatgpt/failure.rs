use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    SecretRead,
    LoopbackBind,
    AuthorizationWait,
    TokenExchange,
    IdentityVerification,
    CredentialStore,
    RefreshRequest,
    RefreshRejected,
    RefreshResponse,
    RefreshStore,
    RemoteRevoke,
    LocalCredentialDelete,
}

impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Self::SecretRead => "secret_read",
            Self::LoopbackBind => "loopback_bind",
            Self::AuthorizationWait => "authorization_wait",
            Self::TokenExchange => "token_exchange",
            Self::IdentityVerification => "identity_verification",
            Self::CredentialStore => "credential_store",
            Self::RefreshRequest => "refresh_request",
            Self::RefreshRejected => "refresh_rejected",
            Self::RefreshResponse => "refresh_response",
            Self::RefreshStore => "refresh_store",
            Self::RemoteRevoke => "remote_revoke",
            Self::LocalCredentialDelete => "local_credential_delete",
        }
    }
}

fn failure(component: &str, phase: Phase, code: &str, category: FailureCategory) -> Failure {
    let phase = phase.as_str();
    Failure::new(component, phase, &format!("chatgpt_{code}"), category).with("phase", phase)
}

pub(super) fn account(phase: Phase, code: &str, category: FailureCategory) -> Failure {
    failure("chatgpt_account", phase, code, category)
}

pub(super) fn session(phase: Phase, code: &str) -> Failure {
    let category = match code {
        "refresh_network_error" => FailureCategory::Connectivity,
        "token_response_invalid" => FailureCategory::Provider,
        "remote_revocation_unconfirmed" => FailureCategory::Unknown,
        _ => FailureCategory::Authentication,
    };
    failure("chatgpt_session", phase, code, category)
}

pub(super) fn storage(phase: Phase, code: &str, cause: Failure) -> Failure {
    failure("chatgpt_session", phase, code, FailureCategory::Persistence).because(cause)
}

pub(super) fn unreachable(failure: Failure, error: TransportError) -> Failure {
    failure.with("transport_error", error.reason())
}

pub(super) fn answered(mut failure: Failure, status: u16) -> Failure {
    failure.status = Some(status);
    failure
}
