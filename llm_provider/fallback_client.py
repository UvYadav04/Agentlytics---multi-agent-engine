import logging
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


def _format_model_label(provider: str | None, model: str | None) -> str:
    prov = (provider or "unknown").strip()
    mod = (model or "").strip()
    if not mod or mod == prov:
        return prov
    return f"{prov}/{mod}"


async def _emit_switch_event(
    from_provider: str | None,
    from_model: str | None,
    to_provider: str | None,
    to_model: str | None,
    exc: Exception,
) -> None:
    reason_code, human_reason = _describe_switch_reason(exc)
    from_label = _format_model_label(from_provider, from_model)
    to_label = _format_model_label(to_provider, to_model)
    await emit_llm_event({
        "type": "status",
        "message": f"Switching model from {from_label} to {to_label} due to {human_reason}",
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
    ):
        self._primary = primary
        self._fallback = fallback
        self._active = primary
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._fallback_provider = fallback_provider
        self._fallback_model = fallback_model
        self._extra_fallbacks = list(extra_fallbacks or [])
        self.active_provider = primary_provider
        self.active_model = primary_model
        self.fallback_used = False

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

    async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                      extra_create_args={}, cancellation_token=None) -> CreateResult:
        try:
            result = await self._primary.create(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            )
            self._mark_active(self._primary, self._primary_provider, self._primary_model, False)
            return result
        except Exception as primary_exc:
            last_exc: Exception = primary_exc
            prev_prov = self._primary_provider
            prev_model = self._primary_model
            logger.warning("primary model client (%s) failed (%s), falling back", self._primary_provider or "primary", primary_exc)
            for fb_client, fb_prov, fb_model in self._fallback_chain():
                await _emit_switch_event(prev_prov, prev_model, fb_prov, fb_model, last_exc)
                try:
                    result = await fb_client.create(
                        messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                        extra_create_args=extra_create_args, cancellation_token=cancellation_token,
                    )
                    self._mark_active(fb_client, fb_prov, fb_model, True)
                    return result
                except Exception as fb_exc:
                    last_exc = fb_exc
                    prev_prov = fb_prov
                    prev_model = fb_model
                    logger.warning("fallback model client (%s) failed (%s)", fb_prov or "fallback", fb_exc)
            raise last_exc

    async def create_stream(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                             extra_create_args={}, cancellation_token=None):
        try:
            async for chunk in self._primary.create_stream(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            ):
                self._mark_active(self._primary, self._primary_provider, self._primary_model, False)
                yield chunk
            return
        except Exception as primary_exc:
            last_exc: Exception = primary_exc
            prev_prov = self._primary_provider
            prev_model = self._primary_model
            logger.warning("primary model client (%s) failed mid-stream (%s), falling back", self._primary_provider or "primary", primary_exc)
            for fb_client, fb_prov, fb_model in self._fallback_chain():
                await _emit_switch_event(prev_prov, prev_model, fb_prov, fb_model, last_exc)
                try:
                    self._mark_active(fb_client, fb_prov, fb_model, True)
                    async for chunk in fb_client.create_stream(
                        messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                        extra_create_args=extra_create_args, cancellation_token=cancellation_token,
                    ):
                        yield chunk
                    return
                except Exception as fb_exc:
                    last_exc = fb_exc
                    prev_prov = fb_prov
                    prev_model = fb_model
                    logger.warning("fallback model client (%s) failed mid-stream (%s)", fb_prov or "fallback", fb_exc)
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
