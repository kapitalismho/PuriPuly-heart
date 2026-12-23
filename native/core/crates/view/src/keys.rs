use crate::evidence::{Keys, Stored};

pub struct Credential {
    pub id: &'static str,
    pub label: &'static str,
    pub provider: Option<&'static str>,
    pub links: &'static [(&'static str, &'static str)],
    pub shared: Option<&'static str>,
    pub environment: &'static [&'static str],
}

const CONSOLE: &str = "key_console";
const DOCUMENTATION: &str = "key_documentation";

pub static CREDENTIALS: [Credential; 12] = [
    Credential {
        id: "openrouter_api_key",
        label: "settings.openrouter_api_key",
        provider: Some("openrouter"),
        links: &[
            (CONSOLE, "https://openrouter.ai/keys"),
            (
                DOCUMENTATION,
                "https://openrouter.ai/docs/api-reference/authentication",
            ),
        ],
        shared: None,
        environment: &["OPENROUTER_API_KEY"],
    },
    Credential {
        id: "openai_api_key",
        label: "settings.openai_api_key",
        provider: Some("openai"),
        links: &[(CONSOLE, "https://platform.openai.com/api-keys")],
        shared: None,
        environment: &["OPENAI_API_KEY"],
    },
    Credential {
        id: "deepseek_api_key",
        label: "settings.deepseek_api_key",
        provider: Some("deepseek"),
        links: &[(CONSOLE, "https://platform.deepseek.com/api_keys")],
        shared: None,
        environment: &["DEEPSEEK_API_KEY"],
    },
    Credential {
        id: "deepgram_api_key",
        label: "settings.deepgram_api_key",
        provider: Some("deepgram"),
        links: &[
            (CONSOLE, "https://console.deepgram.com/"),
            (
                DOCUMENTATION,
                "https://developers.deepgram.com/docs/create-additional-api-keys",
            ),
        ],
        shared: None,
        environment: &["DEEPGRAM_API_KEY"],
    },
    Credential {
        id: "gemini_api_key",
        label: "settings.gemini_api_key",
        provider: Some("gemini"),
        links: &[
            (CONSOLE, "https://aistudio.google.com/apikey"),
            (
                DOCUMENTATION,
                "https://ai.google.dev/gemini-api/docs/api-key",
            ),
        ],
        shared: None,
        environment: &["GEMINI_API_KEY"],
    },
    Credential {
        id: "elevenlabs_scribe_api_key",
        label: "settings.elevenlabs_scribe_api_key",
        provider: Some("elevenlabs_scribe"),
        links: &[(
            DOCUMENTATION,
            "https://elevenlabs.io/docs/overview/administration/workspaces/api-keys",
        )],
        shared: None,
        environment: &["ELEVENLABS_API_KEY"],
    },
    Credential {
        id: "soniox_api_key",
        label: "settings.soniox_api_key",
        provider: Some("soniox"),
        links: &[(CONSOLE, "https://console.soniox.com/")],
        shared: None,
        environment: &["SONIOX_API_KEY"],
    },
    Credential {
        id: "alibaba_api_key_beijing",
        label: "settings.alibaba_api_key_beijing",
        provider: Some("alibaba_beijing"),
        links: &[
            (CONSOLE, "https://bailian.console.aliyun.com/cn-beijing"),
            (
                DOCUMENTATION,
                "https://www.alibabacloud.com/help/en/model-studio/get-api-key",
            ),
        ],
        shared: Some("alibaba_api_key"),
        environment: &[
            "ALIBABA_API_KEY_BEIJING",
            "ALIBABA_API_KEY",
            "DASHSCOPE_API_KEY",
        ],
    },
    Credential {
        id: "alibaba_api_key_singapore",
        label: "settings.alibaba_api_key_singapore",
        provider: Some("alibaba_singapore"),
        links: &[
            (CONSOLE, "https://bailian.console.alibabacloud.com"),
            (
                DOCUMENTATION,
                "https://www.alibabacloud.com/help/en/model-studio/get-api-key",
            ),
        ],
        shared: Some("alibaba_api_key"),
        environment: &[
            "ALIBABA_API_KEY_SINGAPORE",
            "ALIBABA_API_KEY",
            "DASHSCOPE_API_KEY",
        ],
    },
    Credential {
        id: "local_llm_api_key",
        label: "settings.local_llm.api_key",
        provider: None,
        links: &[],
        shared: None,
        environment: &[],
    },
    Credential {
        id: "custom_stt_api_key",
        label: "settings.custom_stt.api_key",
        provider: None,
        links: &[],
        shared: None,
        environment: &[],
    },
    Credential {
        id: "photo_api_key",
        label: "settings.local_llm.api_key",
        provider: None,
        links: &[],
        shared: None,
        environment: &[],
    },
];

pub const CHATGPT_KEYS: [&str; 2] = ["chatgpt_refresh_token", "chatgpt_client_id"];
const OLDER_GEMINI_KEY: &str = "gemini_transcribe_api_key";

pub fn stored_names() -> impl Iterator<Item = &'static str> {
    CREDENTIALS
        .iter()
        .map(|credential| credential.id)
        .chain(["alibaba_api_key", OLDER_GEMINI_KEY])
        .chain(CHATGPT_KEYS)
}

pub fn environment_names() -> impl Iterator<Item = &'static str> {
    CREDENTIALS
        .iter()
        .flat_map(|credential| credential.environment.iter().copied())
}

pub fn credential(id: &str) -> Option<&'static Credential> {
    CREDENTIALS.iter().find(|credential| credential.id == id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    Present,
    Missing,
    Unreadable,
}

impl Keys {
    pub fn present(&self, id: &str) -> bool {
        self.readable() && self.find(id) == Found::Present
    }

    pub fn usable(&self, id: &str) -> bool {
        self.present(id) && !self.rejected(id)
    }

    pub(crate) fn find(&self, id: &str) -> Found {
        let known = credential(id);
        for name in std::iter::once(id).chain(known.and_then(|found| found.shared)) {
            match self.stored.get(name) {
                Some(Stored::Present) => return Found::Present,
                Some(Stored::Unreadable) => return Found::Unreadable,
                None => {}
            }
        }
        let set = known.is_some_and(|found| {
            found
                .environment
                .iter()
                .any(|name| self.environment.contains(*name))
        });
        if set { Found::Present } else { Found::Missing }
    }

    pub(crate) fn find_for_use(&self, id: &str) -> Found {
        match self.find(id) {
            Found::Missing if id == "gemini_api_key" => self.find(OLDER_GEMINI_KEY),
            found => found,
        }
    }

    pub(crate) fn find_chatgpt(&self) -> Found {
        CHATGPT_KEYS
            .into_iter()
            .map(|name| self.find(name))
            .find(|found| *found != Found::Present)
            .unwrap_or(Found::Present)
    }
}
