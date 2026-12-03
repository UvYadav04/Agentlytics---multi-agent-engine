import logging
import threading
import time
from typing import Sequence

from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelCapabilities,
    ModelInfo,
    RequestUsage,
)
from autogen_core.tools import Tool, ToolSchema

from llm_provider.errors import classify_llm_error
from llm_provider.events import emit_llm_event

logger = logging.getLogger("llm_provider.fallback")

DEFAULT_RPM_COOLDOWN_S = 60.0
DEFAULT_RATE_LIMIT_COOLDOWN_S = 30.0
MIN_COOLDOWN_S = 1.0
MAX_COOLDOWN_S = 300.0

_COOLDOWN_LOCK = threading.Lock()
# Maps (provider, model) -> (last_limited_at, cooldown_until, reason_code) using time.monotonic().
_PROVIDER_COOLDOWNS: dict[tuple[str, str], tuple[float, float, str]] = {}


def _default_rpm_cooldown_seconds() -> float:
    try:
        from config import get_settings
        raw = get_settings().get("LLM_RATE_LIMIT_COOLDOWN_SECONDS")
        if raw is not None and raw != "":
            val = float(raw)
            if val > 0:
                return min(val, MAX_COOLDOWN_S)
    except Exception:
        pass
    return DEFAULT_RPM_COOLDOWN_S


def _cooldown_key(provider: str | None, model: str | None) -> tuple[str, str] | None:
    if not provider and not model:
        return None
    return (provider or "", model or "")


def clear_provider_cooldowns() -> None:
    """Clear all recorded provider rate-limit cooldowns (primarily for tests)."""
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS.clear()


def get_provider_cooldown_remaining(provider: str | None, model: str | None) -> float:
    """Return remaining cooldown seconds for (provider, model), or 0.0 if ready."""
    key = _cooldown_key(provider, model)
    if key is None:
        return 0.0
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        entry = _PROVIDER_COOLDOWNS.get(key)
        if entry is None:
            return 0.0
        _, cooldown_until, _ = entry
        remaining = cooldown_until - now
        if remaining <= 0:
            _PROVIDER_COOLDOWNS.pop(key, None)
            return 0.0
        return remaining


def _get_cooldown_until(provider: str | None, model: str | None, now: float) -> float | None:
    key = _cooldown_key(provider, model)
    if key is None:
        return None
    with _COOLDOWN_LOCK:
        entry = _PROVIDER_COOLDOWNS.get(key)
        if entry is None:
            return None
        _, cooldown_until, _ = entry
        if cooldown_until <= now:
            _PROVIDER_COOLDOWNS.pop(key, None)
            return None
        return cooldown_until


def _record_rate_limit_cooldown(
    provider: str | None,
    model: str | None,
    exc: Exception,
    default_rpm_cooldown_s: float | None = None,
) -> float | None:
    key = _cooldown_key(provider, model)
    if key is None:
        return None
    info = classify_llm_error(exc)
    if info.kind != "rate_limit":
        return None

    reason_code, _ = _describe_switch_reason(exc)
    if info.retry_after_explicit and info.retry_after_s is not None and info.retry_after_s > 0:
        cooldown_s = min(max(info.retry_after_s, MIN_COOLDOWN_S), MAX_COOLDOWN_S)
    elif reason_code in ("rpm", "tpm"):
        cooldown_s = default_rpm_cooldown_s if default_rpm_cooldown_s is not None else _default_rpm_cooldown_seconds()
    else:
        cooldown_s = DEFAULT_RATE_LIMIT_COOLDOWN_S

    now = time.monotonic()
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS[key] = (now, now + cooldown_s, reason_code)

    logger.warning(
        "provider %s/%s rate-limited (%s); skipping for %.1fs until cooldown expires",
        provider or "unknown",
        model or "default",
        reason_code,
        cooldown_s,
    )
    return cooldown_s


def _describe_switch_reason(exc: Exception) -> tuple[str, str]:
    msg = str(exc).lower()
    info = classify_llm_error(exc)
    if (
        "requests per minute" in msg
        or "request_quota_exceeded" in msg
        or "rpm" in msg
        or "too many requests sent" in msg
    ):
        return "rpm", "RPM limit exceeded"
    if (
        "tokens per minute" in msg
        or "token_quota_exceeded" in msg
        or "too_many_tokens" in msg
        or "too many tokens" in msg
        or "tpm" in msg
    ):
        return "tpm", "TPM limit exceeded"
    if info.kind == "rate_limit":
        return "rate_limit", "rate limit exceeded"
    if info.kind == "timeout":
        return "timeout", "request timed out"
    if info.kind == "connection":
        return "connection", "connection error"
    if info.kind == "auth":
        return "auth", "authentication error"
    return info.kind, f"provider error ({type(exc).__name__})"


async def _emit_switch_event(
    from_provider: str | None,
    from_model: str | None,
    to_provider: str | None,
    to_model: str | None,
    exc: Exception,
) -> None:
    reason_code, human_reason = _describe_switch_reason(exc)
    await emit_llm_event({
        "type": "status",
        "message": "Trying with a better model...",
        "data": {
            "event_kind": "model_switch",
            "from_provider": from_provider,
            "from_model": from_model,
            "to_provider": to_provider,
            "to_model": to_model,
            "reason": reason_code,
            "reason_detail": human_reason,
        },
    })


class FallbackChatCompletionClient(ChatCompletionClient):
    def __init__(
        self,
        primary: ChatCompletionClient,
        fallback: ChatCompletionClient,
        primary_provider: str | None = None,
        primary_model: str | None = None,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
        extra_fallbacks: list[tuple[ChatCompletionClient, str | None, str | None]] | None = None,
        rate_limit_cooldown_s: float | None = None,
    ):
        self._primary = primary
        self._fallback = fallback
        self._active = primary
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._fallback_provider = fallback_provider
        self._fallback_model = fallback_model
        self._extra_fallbacks = list(extra_fallbacks or [])
        self._rate_limit_cooldown_s = rate_limit_cooldown_s
        self.active_provider = primary_provider
        self.active_model = primary_model
        self.fallback_used = False

        initial = self._ordered_candidates()[0]
        if initial[0] is not self._primary:
            self._mark_active(initial[0], initial[1], initial[2], True)

    def _mark_active(
        self,
        client: ChatCompletionClient,
        provider: str | None,
        model: str | None,
        fallback_used: bool,
    ) -> None:
        self._active = client
        self.active_provider = provider
        self.active_model = model
        self.fallback_used = fallback_used

    def _fallback_chain(self) -> list[tuple[ChatCompletionClient, str | None, str | None]]:
        return [(self._fallback, self._fallback_provider, self._fallback_model), *self._extra_fallbacks]

    def _ordered_candidates(self) -> list[tuple[ChatCompletionClient, str | None, str | None]]:
        all_candidates = [
            (self._primary, self._primary_provider, self._primary_model),
            *self._fallback_chain(),
        ]
        now = time.monotonic()
        ready: list[tuple[ChatCompletionClient, str | None, str | None]] = []
        cooling: list[tuple[float, tuple[ChatCompletionClient, str | None, str | None]]] = []
        for candidate in all_candidates:
            _, prov, mod = candidate
            cooldown_until = _get_cooldown_until(prov, mod, now)
            if cooldown_until is None:
                ready.append(candidate)
            else:
                cooling.append((cooldown_until, candidate))
        if ready:
            return ready
        cooling.sort(key=lambda item: item[0])
        return [candidate for _, candidate in cooling]

    async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                      extra_create_args={}, cancellation_token=None) -> CreateResult:
        candidates = self._ordered_candidates()
        last_exc: Exception | None = None
        prev_prov: str | None = None
        prev_model: str | None = None

        for idx, (client, prov, model) in enumerate(candidates):
            if idx > 0 and last_exc is not None:
                await _emit_switch_event(prev_prov, prev_model, prov, model, last_exc)
            try:
                result = await client.create(
                    messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                    extra_create_args=extra_create_args, cancellation_token=cancellation_token,
                )
                self._mark_active(client, prov, model, client is not self._primary)
                return result
            except Exception as exc:
                last_exc = exc
                prev_prov = prov
                prev_model = model
                _record_rate_limit_cooldown(prov, mod_name := model, exc, self._rate_limit_cooldown_s)
                label = "primary" if client is self._primary else "fallback"
                logger.warning("%s model client (%s) failed (%s)", label, prov or mod_name or label, exc)
        assert last_exc is not None
        raise last_exc

    async def create_stream(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                             extra_create_args={}, cancellation_token=None):
        candidates = self._ordered_candidates()
        last_exc: Exception | None = None
        prev_prov: str | None = None
        prev_model: str | None = None

        for idx, (client, prov, model) in enumerate(candidates):
            if idx > 0 and last_exc is not None:
                await _emit_switch_event(prev_prov, prev_model, prov, model, last_exc)
            try:
                self._mark_active(client, prov, model, client is not self._primary)
                async for chunk in client.create_stream(
                    messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                    extra_create_args=extra_create_args, cancellation_token=cancellation_token,
                ):
                    yield chunk
                return
            except Exception as exc:
                last_exc = exc
                prev_prov = prov
                prev_model = model
                _record_rate_limit_cooldown(prov, model, exc, self._rate_limit_cooldown_s)
                label = "primary" if client is self._primary else "fallback"
                logger.warning("%s model client (%s) failed mid-stream (%s)", label, prov or model or label, exc)
        assert last_exc is not None
        raise last_exc

    async def close(self) -> None:
        await self._primary.close()
        await self._fallback.close()
        for fb_client, _, _ in self._extra_fallbacks:
            await fb_client.close()

    def actual_usage(self) -> RequestUsage:
        return self._active.actual_usage()

    def total_usage(self) -> RequestUsage:
        return self._active.total_usage()

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._active.count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._active.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._active.capabilities

    @property
    def model_info(self) -> ModelInfo:
        return self._active.model_info
