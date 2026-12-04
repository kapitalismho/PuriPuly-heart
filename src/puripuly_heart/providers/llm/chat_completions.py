from __future__ import annotations

from puripuly_heart.providers.llm.error_details import LLMResponseError

_MISSING_CONTENT = "did not contain message content"


def decode_chat_completion_text(
    data: dict[str, object],
    *,
    provider: str,
    label: str,
    length_limit: str | None,
    malformed_choice: str = "did not contain a valid choice",
    missing_message: str = _MISSING_CONTENT,
    malformed_message: str | None = None,
) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError(f"{label} response did not contain choices", provider=provider)

    if length_limit is not None:
        for choice in choices:
            if isinstance(choice, dict) and choice.get("finish_reason") == "length":
                raise LLMResponseError(
                    f"{label} response was truncated by {length_limit} limit", provider=provider
                )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise LLMResponseError(f"{label} response {malformed_choice}", provider=provider)
    message = first_choice.get("message")
    if not isinstance(message, dict):
        detail = (
            malformed_message
            if malformed_message is not None and "message" in first_choice
            else missing_message
        )
        raise LLMResponseError(f"{label} response {detail}", provider=provider)

    content = message.get("content")
    if isinstance(content, str):
        result = content.strip()
        if result:
            return result
        raise LLMResponseError(
            f"{label} response contained empty message content", provider=provider
        )
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and (part := text.strip()):
                    parts.append(part)
        if parts:
            return "\n".join(parts)
    raise LLMResponseError(f"{label} response {_MISSING_CONTENT}", provider=provider)


def reasoning_token_count(data: dict[str, object]) -> int | None:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("completion_tokens_details")
    token_count = (
        details.get("reasoning_tokens")
        if isinstance(details, dict)
        else usage.get("reasoning_tokens")
    )
    if isinstance(token_count, int) and not isinstance(token_count, bool) and token_count >= 0:
        return token_count
    return None
