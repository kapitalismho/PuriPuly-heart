use crate::intent::{OPENAI_GPT_6_LUNA, OPENROUTER_GPT_6_LUNA};

macro_rules! prompt {
    ($name:literal) => {
        include_str!(concat!(
            "../../../../../src/puripuly_heart/data/prompts/",
            $name
        ))
    };
}

pub fn default_prompt() -> &'static str {
    prompt!("translation_prompt.md").trim()
}

pub fn luna_prompt() -> &'static str {
    prompt!("translation_prompt_luna.md").trim()
}

pub fn normalize_prompt_override(text: &str) -> Option<&str> {
    (!text.trim().is_empty() && text != default_prompt()).then_some(text)
}

pub fn resolve_prompt<'a>(override_text: Option<&'a str>, model: Option<&str>) -> &'a str {
    match override_text {
        Some(text) if !text.trim().is_empty() => text,
        _ if matches!(model, Some(OPENAI_GPT_6_LUNA | OPENROUTER_GPT_6_LUNA)) => luna_prompt(),
        _ => default_prompt(),
    }
}
