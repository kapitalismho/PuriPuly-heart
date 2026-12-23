use std::borrow::Cow;
use std::sync::LazyLock;

use regex::{Captures, Regex, Replacer};

const MARKER: &str = "[redacted]";
const LONGEST_TEXT: usize = 4096;

struct Secrets {
    key_block: Regex,
    assignment: Regex,
    bearer: Regex,
    openai: Regex,
    url_login: Regex,
}

static SECRETS: LazyLock<Secrets> = LazyLock::new(|| {
    let pattern = |text| Regex::new(text).expect("the pattern is fixed");
    Secrets {
        key_block: pattern(
            r"(?is)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        ),
        assignment: pattern(concat!(
            r"(?i)\b(api[_-]?key|authorization|password|private[_-]?key|secret|session[_-]?token|token)\b",
            r#"["']?\s*[:=]\s*["']?(?:Bearer\s+[A-Za-z0-9._~+\-/]{8,}|[^\s"',;}]+)"#,
        )),
        bearer: pattern(r"(?i)\bBearer\s+[A-Za-z0-9._~+\-/]{8,}"),
        openai: pattern(r"\bsk-[A-Za-z0-9][A-Za-z0-9._-]{8,}\b"),
        url_login: pattern(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@"),
    }
});

pub(crate) struct Redacted {
    pub(crate) text: String,
    pub(crate) changed: bool,
}

pub(crate) fn conversation(text: &str) -> Redacted {
    let normal = text.replace("\r\n", "\n").replace('\r', "\n");
    let normal = normal.trim();
    let (kept, cut) = match normal.char_indices().nth(LONGEST_TEXT) {
        Some((end, _)) => (Cow::Owned(format!("{}…[truncated]", &normal[..end])), true),
        None => (Cow::Borrowed(normal), false),
    };
    let secrets = secrets(&kept);
    let changed = cut || matches!(secrets, Cow::Owned(_));
    let text = if secrets.is_empty() {
        MARKER.to_owned()
    } else {
        secrets.into_owned()
    };
    Redacted { text, changed }
}

pub(crate) fn secrets(text: &str) -> Cow<'_, str> {
    let named = |found: &Captures| format!("{}={MARKER}", &found[1]);
    let login = |found: &Captures| format!("{}{MARKER}@", &found[1]);
    let text = replace(Cow::Borrowed(text), &SECRETS.key_block, MARKER);
    let text = replace(text, &SECRETS.assignment, named);
    let text = replace(text, &SECRETS.bearer, "Bearer [redacted]");
    let text = replace(text, &SECRETS.openai, MARKER);
    replace(text, &SECRETS.url_login, login)
}

fn replace<'a>(text: Cow<'a, str>, pattern: &Regex, with: impl Replacer) -> Cow<'a, str> {
    if !pattern.is_match(&text) {
        return text;
    }
    Cow::Owned(pattern.replace_all(&text, with).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_leave_conversation_text() {
        for (spoken, logged) in [
            ("내 token: abcdef", "내 token=[redacted]"),
            ("Bearer abcdefgh12", "Bearer [redacted]"),
            ("use sk-abcdefghijk now", "use [redacted] now"),
            ("https://me:pw@host/x", "https://[redacted]@host/x"),
            ("nothing here\r\nat all ", "nothing here\nat all"),
        ] {
            assert_eq!(conversation(spoken).text, logged);
        }
        assert!(!conversation(" plain ").changed);
        assert!(
            conversation(&"가".repeat(4097))
                .text
                .ends_with("가…[truncated]")
        );
    }
}
