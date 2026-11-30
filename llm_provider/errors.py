import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMErrorInfo:
    kind: str
    retryable: bool
    user_message: str
    retry_after_s: Optional[float] = None


def _status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) if response is not None else None


def _retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for key in ("retry-after", "Retry-After"):
        value = headers.get(key) if hasattr(headers, "get") else None
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def classify_llm_error(exc: Exception) -> LLMErrorInfo:
    name = type(exc).__name__
    status = _status_code(exc)

    message = str(exc).lower()

    # Rate limits (429, TPM quota exceeded, or rate limit headers/messages) are transient and retryable with backoff
    is_tpm_rate_limit = (
        "tokens per minute" in message
        or "tpm" in message
        or "token_quota_exceeded" in message
        or "too_many_tokens" in message
        or "rate_limit_exceeded" in message
    )
    if "ratelimit" in name.lower() or status == 429 or "rate limit" in message or is_tpm_rate_limit:
        retry_sec = _retry_after_seconds(exc)
        if retry_sec is None:
            m = re.search(r"try again in (\d+(?:\.\d+)?)s?", message)
            if m:
                retry_sec = float(m.group(1)) + 1.0
            else:
                retry_sec = 4.0
        return LLMErrorInfo(
            kind="rate_limit",
            retryable=True,
            user_message=(
                f"The AI provider is temporarily rate-limited. Retrying automatically in {retry_sec:.1f}s."
            ),
            retry_after_s=retry_sec,
        )

    if status == 413 or "context_length_exceeded" in message or ("request too large" in message and not is_tpm_rate_limit):
        return LLMErrorInfo(
            kind="token_limit",
            retryable=False,
            user_message=(
                "The request was too large for the AI provider's token limit. Trimming context "
                "and retrying automatically."
            ),
        )

    if "Authentication" in name or "PermissionDenied" in name or status in (401, 403):
        return LLMErrorInfo(
            kind="auth",
            retryable=False,
            user_message=(
                "The AI provider rejected the request due to a credentials or permissions issue. "
                "This needs attention from an administrator, not a retry."
            ),
        )

    if "Timeout" in name or "timed out" in message:
        return LLMErrorInfo(
            kind="timeout",
            retryable=True,
            user_message="The AI provider timed out - retrying or switching providers.",
        )

    if "Connection" in name or status in (502, 503, 504):
        return LLMErrorInfo(
            kind="connection",
            retryable=True,
            user_message="Had trouble reaching the AI provider - retrying automatically.",
        )

    if status is not None and status >= 500:
        return LLMErrorInfo(
            kind="server",
            retryable=True,
            user_message="The AI provider had a temporary server error - retrying automatically.",
        )

    return LLMErrorInfo(
        kind="unknown",
        retryable=False,
        user_message="Something went wrong talking to the AI provider.",
    )
