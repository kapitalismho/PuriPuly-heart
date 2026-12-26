use serde_json::{Value, json};

pub(crate) const CONSOLE: &str = "key_console";
const DOCUMENTATION: &str = "key_documentation";
pub(crate) const ACCOUNT_SETUP: &str = "account_setup";
pub(crate) const PUBLIC_USAGE: &str = "public_usage";

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Provider {
    pub id: &'static str,
    pub secret: &'static str,
    pub links: &'static [(&'static str, &'static str)],
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct AccountAction {
    pub id: &'static str,
    pub provider: &'static str,
    pub kind: &'static str,
    url: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Destination {
    Page(&'static str),
    SignIn(&'static str),
}

pub(crate) const PROVIDERS: [Provider; 9] = [
    Provider {
        id: "openrouter",
        secret: "openrouter_api_key",
        links: &[
            (CONSOLE, "https://openrouter.ai/keys"),
            (
                DOCUMENTATION,
                "https://openrouter.ai/docs/api-reference/authentication",
            ),
        ],
    },
    Provider {
        id: "openai",
        secret: "openai_api_key",
        links: &[(CONSOLE, "https://platform.openai.com/api-keys")],
    },
    Provider {
        id: "deepseek",
        secret: "deepseek_api_key",
        links: &[(CONSOLE, "https://platform.deepseek.com/api_keys")],
    },
    Provider {
        id: "deepgram",
        secret: "deepgram_api_key",
        links: &[
            (CONSOLE, "https://console.deepgram.com/"),
            (
                DOCUMENTATION,
                "https://developers.deepgram.com/docs/create-additional-api-keys",
            ),
        ],
    },
    Provider {
        id: "gemini",
        secret: "gemini_api_key",
        links: &[
            (CONSOLE, "https://aistudio.google.com/apikey"),
            (
                DOCUMENTATION,
                "https://ai.google.dev/gemini-api/docs/api-key",
            ),
        ],
    },
    Provider {
        id: "elevenlabs_scribe",
        secret: "elevenlabs_scribe_api_key",
        links: &[(
            DOCUMENTATION,
            "https://elevenlabs.io/docs/overview/administration/workspaces/api-keys",
        )],
    },
    Provider {
        id: "soniox",
        secret: "soniox_api_key",
        links: &[(CONSOLE, "https://console.soniox.com/")],
    },
    Provider {
        id: "alibaba_beijing",
        secret: "alibaba_api_key_beijing",
        links: &[
            (CONSOLE, "https://bailian.console.aliyun.com/cn-beijing"),
            (
                DOCUMENTATION,
                "https://www.alibabacloud.com/help/en/model-studio/get-api-key",
            ),
        ],
    },
    Provider {
        id: "alibaba_singapore",
        secret: "alibaba_api_key_singapore",
        links: &[
            (CONSOLE, "https://bailian.console.alibabacloud.com"),
            (
                DOCUMENTATION,
                "https://www.alibabacloud.com/help/en/model-studio/get-api-key",
            ),
        ],
    },
];

pub(crate) const ACCOUNT_ACTIONS: [AccountAction; 4] = [
    AccountAction {
        id: "account.chatgpt.setup",
        provider: "chatgpt",
        kind: ACCOUNT_SETUP,
        url: None,
    },
    AccountAction {
        id: "account.qq.setup",
        provider: "qq",
        kind: ACCOUNT_SETUP,
        url: None,
    },
    AccountAction {
        id: "account.discord.setup",
        provider: "discord",
        kind: ACCOUNT_SETUP,
        url: None,
    },
    AccountAction {
        id: "account.chatgpt.usage",
        provider: "chatgpt",
        kind: PUBLIC_USAGE,
        url: Some("https://chatgpt.com/settings/usage"),
    },
];

impl Provider {
    pub fn action(&self, kind: &str) -> String {
        format!("provider.{}.{kind}", self.id)
    }

    pub fn describe(&self) -> Value {
        let links = self.links.iter().map(|(kind, url)| {
            json!({
                "action_id": self.action(kind),
                "kind": kind,
                "url": url,
                "requires_user_click": true,
            })
        });
        let mut described = json!({
            "provider": self.id,
            "secure_field": {
                "section": "api",
                "provider": self.id,
                "secret_key": self.secret,
                "request_kind": "provider_api_key",
                "masked": true,
                "submit_action": "save_and_verify",
                "cancel_action": "cancel",
                "settings_alternative": true,
            },
            "links": links.collect::<Vec<_>>(),
        });
        let recognizer = match self.id {
            "gemini" => "gemini_transcribe",
            id => id,
        };
        if let Some(allowance) = allowance(recognizer) {
            described["cost"] = json!({
                "category": "free_credit_or_allowance",
                "allowance_kind": allowance,
                "remaining": null,
                "billing_state": "unknown",
            });
        }
        if self.id == "openrouter" {
            described["browser_authorization"] = json!({
                "method": "oauth_pkce",
                "entry": "user_action_in_app_settings",
                "requires_selected_connection": self.id,
                "applies_selection_on_success": true,
                "manual_key_fallback": true,
            });
        }
        described
    }
}

pub(crate) fn find(id: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|provider| provider.id == id)
}

pub(crate) fn allowance(recognizer: &str) -> Option<&'static str> {
    Some(match recognizer {
        "deepgram" => "trial_credit",
        "elevenlabs_scribe" => "recurring_free_allowance",
        "gemini_transcribe" => "ample_free_tier",
        _ => return None,
    })
}

pub(crate) fn destination(action: &str) -> Option<Destination> {
    let link = PROVIDERS.iter().find_map(|provider| {
        let mut links = provider.links.iter();
        links.find(|(kind, _)| provider.action(kind) == action)
    });
    if let Some((_, url)) = link {
        return Some(Destination::Page(url));
    }
    let action = ACCOUNT_ACTIONS.iter().find(|known| known.id == action)?;
    Some(match action.url {
        Some(url) => Destination::Page(url),
        None => Destination::SignIn(action.provider),
    })
}
