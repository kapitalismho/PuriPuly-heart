pub const OPENROUTER: &str = "openrouter_api_key";
pub const OPENAI: &str = "openai_api_key";
pub const DEEPSEEK: &str = "deepseek_api_key";
pub const DEEPGRAM: &str = "deepgram_api_key";
pub const GEMINI: &str = "gemini_api_key";
pub const ELEVENLABS: &str = "elevenlabs_scribe_api_key";
pub const SONIOX: &str = "soniox_api_key";
pub const LOCAL_LLM: &str = "local_llm_api_key";
pub const ALIBABA_BEIJING: &str = "alibaba_api_key_beijing";
pub const ALIBABA_SINGAPORE: &str = "alibaba_api_key_singapore";

pub const OPENROUTER_MANAGED: &str = "openrouter_managed_api_key";
pub const OPENROUTER_MANAGED_QQ: &str = "openrouter_managed_qq_api_key";
pub const OPENROUTER_MANAGED_BINDING: &str = "openrouter_managed_discord_credential_binding";
pub const OPENROUTER_MANAGED_QQ_BINDING: &str = "openrouter_managed_qq_credential_binding";
pub const OPENROUTER_MANAGED_USER: &str = "openrouter_managed_user_id";
pub const OPENROUTER_MANAGED_USER_INSTALLATION: &str = "openrouter_managed_user_installation_id";
pub const OPENROUTER_MANAGED_RESUME_TOKEN: &str = "openrouter_managed_operation_resume_token";
pub const OPENROUTER_MANAGED_DELIVERY_ACK: &str = "openrouter_managed_delivery_ack_token";
pub const OPENROUTER_MANAGED_QQ_DELIVERY_ACK: &str = "openrouter_managed_qq_delivery_ack_token";
pub const OPENROUTER_MANAGED_QQ_STATUS_AUTH: &str = "openrouter_managed_qq_status_auth";
pub const OPENROUTER_MANAGED_QQ_OPERATION_AUTH: &str = "openrouter_managed_qq_operation_auth";

pub(crate) const GEMINI_TRANSCRIBE: &str = "gemini_transcribe_api_key";
pub(crate) const GOOGLE: &str = "google_api_key";
const ALIBABA: &str = "alibaba_api_key";

pub(crate) fn earlier(name: &str) -> Option<&'static str> {
    matches!(name, ALIBABA_BEIJING | ALIBABA_SINGAPORE).then_some(ALIBABA)
}

pub fn environment(name: &str) -> &'static [&'static str] {
    match name {
        OPENROUTER => &["OPENROUTER_API_KEY"],
        OPENAI => &["OPENAI_API_KEY"],
        DEEPSEEK => &["DEEPSEEK_API_KEY"],
        DEEPGRAM => &["DEEPGRAM_API_KEY"],
        GEMINI => &["GEMINI_API_KEY"],
        ELEVENLABS => &["ELEVENLABS_API_KEY"],
        SONIOX => &["SONIOX_API_KEY"],
        ALIBABA_BEIJING => &[
            "ALIBABA_API_KEY_BEIJING",
            "ALIBABA_API_KEY",
            "DASHSCOPE_API_KEY",
        ],
        ALIBABA_SINGAPORE => &[
            "ALIBABA_API_KEY_SINGAPORE",
            "ALIBABA_API_KEY",
            "DASHSCOPE_API_KEY",
        ],
        _ => &[],
    }
}
