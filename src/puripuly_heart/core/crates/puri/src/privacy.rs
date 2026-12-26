use std::sync::LazyLock;

use puripuly_settings::contains_private_transport_value;
use regex::Regex;

const LONGEST_LABEL: usize = 160;
const REDACTED: &str = "[redacted]";

static KEYS: LazyLock<Regex> = LazyLock::new(|| {
    let patterns = [
        r"(?i)\bmanaged[\s_-]?private[\s_-]?key\b\s*[\x22']?\s*[:=]",
        r"(?i)\b(?:api[_-]?key|authorization|password|private[_-]?key|secret|session[_-]?token|token)\b[\x22']?\s*[:=]\s*[\x22']?[^\s\x22',;}]+",
        r"(?i)\bBearer\s+[A-Za-z0-9._~+\-/]{8,}",
        r"\bsk-[A-Za-z0-9][A-Za-z0-9._-]{8,}\b",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"(?i)\b(?:(?:access|auth|bearer|id|refresh|session)[_ -]?)?token\b[\x22']?\s*[=:]\s*",
    ];
    Regex::new(&patterns.join("|")).expect("fixed pattern")
});

static PERSONAL: LazyLock<Regex> = LazyLock::new(|| {
    let patterns = [
        r"(?i)\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@",
        r"(?i)[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\s\x22'<>|]+",
        r"(?i)/(?:home|Users)/[^\s\x22'<>]+",
    ];
    Regex::new(&patterns.join("|")).expect("fixed pattern")
});

pub(crate) fn has_key(text: &str) -> bool {
    KEYS.is_match(text)
}

pub(crate) fn label(text: &str) -> String {
    let shown: String = text
        .chars()
        .filter(|next| !next.is_control() && (*next == ' ' || !next.is_whitespace()))
        .collect();
    let shown: String = shown.trim().chars().take(LONGEST_LABEL).collect();
    if has_key(&shown) || PERSONAL.is_match(&shown) || contains_private_transport_value(&shown) {
        return REDACTED.to_owned();
    }
    shown
}

pub(crate) fn is_label(text: &str) -> bool {
    text.chars().count() <= 128 && label(text) == text
}

#[cfg(test)]
mod tests {
    use super::has_key;

    #[test]
    fn a_message_with_a_key_is_told_from_one_about_keys() {
        for text in [
            "use sk-or-v1-0123456789abcdef please",
            "Bearer abcdefgh12345678",
            "-----BEGIN RSA PRIVATE KEY-----",
            "-----BEGIN PRIVATE KEY-----",
            "token:",
            "access_token = abc",
            "api_key: 123",
            "\"password\": \"hunter2\"",
            "managed private key: abc",
        ] {
            assert!(has_key(text), "{text}");
        }
        for text in [
            "Where do I enter my API key?",
            "My token expired",
            "The key starts with sk-",
            "What is a bearer token?",
            "비밀번호를 잊었어요",
        ] {
            assert!(!has_key(text), "{text}");
        }
    }
}
