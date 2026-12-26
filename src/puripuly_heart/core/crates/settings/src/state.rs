use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Invalid;
use crate::extensions::is_secret_name;
use crate::ids::{CheckOutcome, ClaimSource, VerifiedProvider};
use crate::intent::section;

#[derive(Clone, Debug, PartialEq)]
pub struct Evidence {
    pub outcome: CheckOutcome,
    pub provider: String,
    pub secret_key: String,
    pub secret_revision: Option<String>,
    pub secret_fingerprint: Option<String>,
    pub verifier_context: Map<String, Value>,
    pub verifier_evidence: Map<String, Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawVerification", into = "RawVerification")]
pub enum Verification {
    #[default]
    Unknown,
    Checked(Box<Evidence>),
}

const INVALID: Invalid = Invalid("state.provider_verification");

impl Verification {
    pub fn checked(evidence: Evidence) -> Result<Self, Invalid> {
        let bound = !evidence.provider.is_empty()
            && !evidence.secret_key.is_empty()
            && (evidence.secret_revision.is_some() || evidence.secret_fingerprint.is_some())
            && !evidence.verifier_context.is_empty();
        if bound
            && plain_metadata(&evidence.verifier_context)
            && plain_metadata(&evidence.verifier_evidence)
        {
            Ok(Self::Checked(Box::new(evidence)))
        } else {
            Err(INVALID)
        }
    }

    pub fn outcome(&self) -> Option<CheckOutcome> {
        match self {
            Self::Unknown => None,
            Self::Checked(evidence) => Some(evidence.outcome),
        }
    }

    pub fn is_verified(&self) -> bool {
        self.outcome() == Some(CheckOutcome::Verified)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct RawVerification {
    status: String,
    provider: Option<String>,
    secret_key: Option<String>,
    secret_revision: Option<String>,
    secret_fingerprint: Option<String>,
    verifier_context: Map<String, Value>,
    verifier_evidence: Map<String, Value>,
}

impl Default for RawVerification {
    fn default() -> Self {
        Self {
            status: "unknown".into(),
            provider: None,
            secret_key: None,
            secret_revision: None,
            secret_fingerprint: None,
            verifier_context: Map::new(),
            verifier_evidence: Map::new(),
        }
    }
}

pub(crate) fn stripped(text: Option<String>) -> Option<String> {
    text.map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
}

fn plain_metadata(values: &Map<String, Value>) -> bool {
    values.iter().all(|(name, value)| {
        !is_secret_name(name) && !matches!(value, Value::Array(_) | Value::Object(_))
    })
}

impl TryFrom<RawVerification> for Verification {
    type Error = Invalid;

    fn try_from(raw: RawVerification) -> Result<Self, Invalid> {
        if raw.status == "unknown" {
            return Ok(Self::Unknown);
        }
        let outcome = CheckOutcome::parse(&raw.status).ok_or(INVALID)?;
        let secret_revision = stripped(raw.secret_revision);
        let secret_fingerprint = stripped(raw.secret_fingerprint);
        let (Some(provider), Some(secret_key)) = (stripped(raw.provider), stripped(raw.secret_key))
        else {
            return Ok(Self::Unknown);
        };
        if (secret_revision.is_none() && secret_fingerprint.is_none())
            || raw.verifier_context.is_empty()
        {
            return Ok(Self::Unknown);
        }
        Self::checked(Evidence {
            outcome,
            provider,
            secret_key,
            secret_revision,
            secret_fingerprint,
            verifier_context: raw.verifier_context,
            verifier_evidence: raw.verifier_evidence,
        })
    }
}

impl From<Verification> for RawVerification {
    fn from(entry: Verification) -> Self {
        match entry {
            Verification::Unknown => Self::default(),
            Verification::Checked(evidence) => Self {
                status: evidence.outcome.as_str().into(),
                provider: Some(evidence.provider),
                secret_key: Some(evidence.secret_key),
                secret_revision: evidence.secret_revision,
                secret_fingerprint: evidence.secret_fingerprint,
                verifier_context: evidence.verifier_context,
                verifier_evidence: evidence.verifier_evidence,
            },
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderVerification {
    pub deepgram: Verification,
    pub gemini: Verification,
    pub elevenlabs_scribe: Verification,
    pub soniox: Verification,
    pub openrouter: Verification,
    pub openai: Verification,
    pub deepseek: Verification,
    pub alibaba_beijing: Verification,
    pub alibaba_singapore: Verification,
}

impl ProviderVerification {
    pub fn get(&self, provider: VerifiedProvider) -> &Verification {
        match provider {
            VerifiedProvider::Deepgram => &self.deepgram,
            VerifiedProvider::Gemini => &self.gemini,
            VerifiedProvider::ElevenlabsScribe => &self.elevenlabs_scribe,
            VerifiedProvider::Soniox => &self.soniox,
            VerifiedProvider::Openrouter => &self.openrouter,
            VerifiedProvider::Openai => &self.openai,
            VerifiedProvider::Deepseek => &self.deepseek,
            VerifiedProvider::AlibabaBeijing => &self.alibaba_beijing,
            VerifiedProvider::AlibabaSingapore => &self.alibaba_singapore,
        }
    }

    pub fn set(&mut self, provider: VerifiedProvider, entry: Verification) {
        *match provider {
            VerifiedProvider::Deepgram => &mut self.deepgram,
            VerifiedProvider::Gemini => &mut self.gemini,
            VerifiedProvider::ElevenlabsScribe => &mut self.elevenlabs_scribe,
            VerifiedProvider::Soniox => &mut self.soniox,
            VerifiedProvider::Openrouter => &mut self.openrouter,
            VerifiedProvider::Openai => &mut self.openai,
            VerifiedProvider::Deepseek => &mut self.deepseek,
            VerifiedProvider::AlibabaBeijing => &mut self.alibaba_beijing,
            VerifiedProvider::AlibabaSingapore => &mut self.alibaba_singapore,
        } = entry;
    }
}

fn claim_sources<'de, D: serde::Deserializer<'de>>(
    source: D,
) -> Result<Vec<ClaimSource>, D::Error> {
    let raw = Vec::<String>::deserialize(source)?;
    let named = |claim: &ClaimSource| {
        raw.iter()
            .any(|text| text.trim().to_lowercase() == claim.as_str())
    };
    Ok(ClaimSource::ALL.iter().copied().filter(named).collect())
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ManagedConnection {
    pub installation_id: String,
    pub release_token: Option<String>,
    pub release_token_expires_at: Option<String>,
    pub verified_hardware_hash: Option<String>,
    pub verified_hardware_hash_salt_version: Option<i64>,
    pub active_managed_credential_ref: Option<String>,
    pub active_managed_expires_at: Option<String>,
    pub founder_letter_seen_credential_ref: Option<String>,
    #[serde(deserialize_with = "claim_sources")]
    pub local_managed_claim_sources: Vec<ClaimSource>,
    pub pending_delivery_ack_source: Option<String>,
    pub pending_delivery_ack_delivery_id: Option<String>,
    pub pending_delivery_ack_managed_credential_ref: Option<String>,
    pub pending_delivery_ack_expires_at: Option<String>,
    pub pending_managed_operation_id: Option<String>,
    pub pending_managed_operation_source: Option<String>,
    pub pending_managed_operation_installation_id: Option<String>,
    pub pending_managed_operation_state: Option<String>,
}

section!(GithubStarPrompt {
    clicked: bool = false,
    last_shown_at: Option<String> = None,
    show_count: i64 = 0,
    translation_success_observed: bool = false,
    eligible_launch_count: i64 = 0,
});

section!(PeerTranslationState {
    eula_accepted: bool = false,
});

section!(PeerSharingState {
    notice_version: i64 = 0,
});

section!(IntegratedContextState {
    bootstrapped: bool = false,
});

section!(MainInputHint {
    first_launch_completed: bool = false,
});

section!(TelemetryState {
    anonymous_id: Option<String> = None,
    last_sent_date_utc: Option<String> = None,
});

section!(PhotoState {
    helium_day: Option<String> = None,
    helium_used: i64 = 0,
    coordinates: Option<String> = None,
    coordinates_identity: Option<String> = None,
});

impl PhotoState {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    pub provider_verification: ProviderVerification,
    pub managed_connection: ManagedConnection,
    pub github_star_prompt: GithubStarPrompt,
    pub peer_translation: PeerTranslationState,
    pub peer_sharing: PeerSharingState,
    pub integrated_context: IntegratedContextState,
    pub main_input_hint: MainInputHint,
    pub telemetry: TelemetryState,
    #[serde(skip_serializing_if = "PhotoState::is_default")]
    pub photo: PhotoState,
}
