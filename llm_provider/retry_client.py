import asyncio
import logging
import random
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
from llm_provider.harmony import recover_harmony_tool_calls

logger = logging.getLogger("llm_provider.retry")

MAX_RETRY_DELAY_S = 2.0


class RetryingChatCompletionClient(ChatCompletionClient):
    def __init__(
        self,
        inner: ChatCompletionClient,
        max_attempts: int = 2,
        base_delay_s: float = 0.5,
        max_retry_delay_s: float = MAX_RETRY_DELAY_S,
        close_inner: bool = True,
        retry_on_timeout: bool = True,
    ):
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._max_retry_delay_s = max_retry_delay_s
        self._close_inner = close_inner
        self._retry_on_timeout = retry_on_timeout

    async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                      extra_create_args={}, cancellation_token=None) -> CreateResult:
        last_exc = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                result = await self._inner.create(
                    messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
                    extra_create_args=extra_create_args, cancellation_token=cancellation_token,
                )
                return recover_harmony_tool_calls(result, tools)
            except Exception as exc:
                last_exc = exc
                info = classify_llm_error(exc)
                if info.kind == "timeout" and not self._retry_on_timeout:
                    logger.warning("llm call timed out, skipping retry to fail over immediately: %s", exc)
                    raise
                if not info.retryable or attempt == self._max_attempts:
                    if info.retryable:
                        logger.warning(
                            "llm call failed (%s), giving up after %d attempt(s): %s",
                            info.kind, attempt, exc,
                        )
                    raise
                if info.retry_after_s and info.retry_after_s > 0:
                    if info.retry_after_s > self._max_retry_delay_s:
                        logger.warning(
                            "llm call rate-limited with long retry-after (%.1fs > %.1fs max), skipping sleep to trigger fallback: %s",
                            info.retry_after_s, self._max_retry_delay_s, exc,
                        )
                        raise
                    delay = min(info.retry_after_s + random.uniform(0.05, 0.25), self._max_retry_delay_s)
                else:
                    delay = min(self._base_delay_s * (2 ** (attempt - 1)) + random.uniform(0, 0.25), self._max_retry_delay_s)
                logger.warning(
                    "llm call failed (%s) on attempt %d/%d, retrying in %.2fs: %s",
                    info.kind, attempt, self._max_attempts, delay, exc,
                )
                await asyncio.sleep(delay)
        raise last_exc

    async def create_stream(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                             extra_create_args={}, cancellation_token=None):
        async for chunk in self._inner.create_stream(
            messages, tools=tools, tool_choice=tool_choice, json_output=json_output,
            extra_create_args=extra_create_args, cancellation_token=cancellation_token,
        ):
            yield chunk

    async def close(self) -> None:
        if self._close_inner:
            await self._inner.close()

    def actual_usage(self) -> RequestUsage:
        return self._inner.actual_usage()

    def total_usage(self) -> RequestUsage:
        return self._inner.total_usage()

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._inner.capabilities

    @property
    def model_info(self) -> ModelInfo:
        return self._inner.model_info
