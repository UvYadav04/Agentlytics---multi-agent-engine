import math
import re
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMErrorInfo:
    kind: str
    retryable: bool
    user_message: str
    retry_after_s: Optional[float] = None
    retry_after_explicit: bool = False


def _status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) if response is not None else None


_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|m|s)(?![a-zA-Z])", re.IGNORECASE)


def _parse_duration_seconds(raw: object) -> Optional[float]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        num = float(text)
        if not math.isfinite(num) or num < 0:
            return None
        # Header values > 1e9 are Unix epoch reset timestamps (seconds).
        if num > 1_000_000_000:
            return max(0.0, num - time.time())
        return num
    except ValueError:
        pass

    matches = list(_DURATION_TOKEN_RE.finditer(text))
    if not matches:
        return None
    total = 0.0
    for m in matches:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "ms":
            total += val / 1000.0
        elif unit == "m":
            total += val * 60.0
        else:
            total += val
    return total if math.isfinite(total) and total >= 0 else None


def _retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers or not hasattr(headers, "get"):
        return None

    for key in ("retry-after-ms", "Retry-After-Ms"):
        val = headers.get(key)
        if val is not None:
            try:
                ms = float(val)
                if math.isfinite(ms) and ms >= 0:
                    return ms / 1000.0
            except (TypeError, ValueError):
                pass

    for key in (
        "retry-after",
        "Retry-After",
        "x-ratelimit-reset-requests",
        "X-RateLimit-Reset-Requests",
        "x-ratelimit-reset-tokens",
        "X-RateLimit-Reset-Tokens",
    ):
        parsed = _parse_duration_seconds(headers.get(key))
        if parsed is not None:
            return parsed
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
        explicit = retry_sec is not None
        if retry_sec is None:
            m = re.search(
                r"(?:try again in|retry after|reset in)\s+((?:\d+(?:\.\d+)?\s*(?:ms|m|s)(?![a-zA-Z])\s*)+|\d+(?:\.\d+)?)",
                message,
            )
            if m:
                parsed = _parse_duration_seconds(m.group(1))
                if parsed is not None:
                    retry_sec = parsed + (0.5 if parsed < 1.0 else 1.0)
                    explicit = True
        if retry_sec is None:
            retry_sec = 4.0
        return LLMErrorInfo(
            kind="rate_limit",
            retryable=True,
            user_message=(
                f"The AI provider is temporarily rate-limited. Retrying automatically in {retry_sec:.1f}s."
            ),
            retry_after_s=retry_sec,
            retry_after_explicit=explicit,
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

    if name == "HarmonyToolCallLeakError":
        return LLMErrorInfo(
            kind="malformed_tool_call",
            retryable=True,
            user_message="The AI model returned a malformed tool call - retrying automatically.",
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
