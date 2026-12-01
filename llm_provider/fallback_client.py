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

logger = logging.getLogger("llm_provider.fallback")


class FallbackChatCompletionClient(ChatCompletionClient):
    def __init__(
        self,
        primary: ChatCompletionClient,
        fallback: ChatCompletionClient,
        primary_provider: str | None = None,
        primary_model: str | None = None,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
    ):
        self._primary = primary
        self._fallback = fallback
        self._active = primary
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._fallback_provider = fallback_provider
        self._fallback_model = fallback_model
        self.active_provider = primary_provider
        self.active_model = primary_model
        self.fallback_used = False

    def _mark_primary(self) -> None:
        self._active = self._primary
        self.active_provider = self._primary_provider
        self.active_model = self._primary_model
        self.fallback_used = False

    def _mark_fallback(self) -> None:
        self._active = self._fallback
        self.active_provider = self._fallback_provider
        self.active_model = self._fallback_model
        self.fallback_used = True

    async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                      extra_create_args={}, cancellation_token=None) -> CreateResult:
        try:
            result = await self._primary.create(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            )
            self._mark_primary()
            return result
        except Exception as exc:
            logger.warning("primary model client failed (%s), falling back", exc)
            result = await self._fallback.create(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            )
            self._mark_fallback()
            return result

    async def create_stream(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                             extra_create_args={}, cancellation_token=None):
        try:
            async for chunk in self._primary.create_stream(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            ):
                self._mark_primary()
                yield chunk
        except Exception as exc:
            logger.warning("primary model client failed mid-stream (%s), falling back", exc)
            self._mark_fallback()
            async for chunk in self._fallback.create_stream(
                messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                extra_create_args=extra_create_args, cancellation_token=cancellation_token,
            ):
                yield chunk

    async def close(self) -> None:
        await self._primary.close()
        await self._fallback.close()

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
