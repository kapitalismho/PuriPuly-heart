use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use puripuly_secrets::Secret;

const PREFIX: &str = "ph-mop-v1_";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub operation_id: String,
    pub installation_id: String,
    pub token: Secret,
}

impl Ticket {
    pub fn new(installation_id: String) -> Result<Self, getrandom::Error> {
        let (mut id, mut token) = ([0; 24], [0; 32]);
        getrandom::fill(&mut id)?;
        getrandom::fill(&mut token)?;
        Ok(Self {
            operation_id: format!("{PREFIX}{}", URL_SAFE_NO_PAD.encode(id)),
            installation_id,
            token: URL_SAFE_NO_PAD.encode(token).into(),
        })
    }

    pub fn is_operation_id(text: &str) -> bool {
        text.strip_prefix(PREFIX).is_some_and(|id| is_code(id, 32))
    }

    pub fn is_token(text: &str) -> bool {
        is_code(text, 43)
    }
}

fn is_code(text: &str, length: usize) -> bool {
    let allowed = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_');
    text.len() == length && text.bytes().all(allowed)
}
