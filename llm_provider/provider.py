import asyncio
from weakref import WeakKeyDictionary

from llm_provider import registry
from llm_provider.fallback_client import FallbackChatCompletionClient
from llm_provider.langfuse_wrapper import LangfuseTracedChatCompletionClient
from llm_provider.retry_client import RetryingChatCompletionClient
from config import get_settings

# Cache base HTTP/SDK clients per running event loop so keep-alive pools are reused across requests.
_LOOP_CLIENT_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_NO_LOOP_CLIENT_CACHE: dict[tuple[str, str], object] = {}


def clear_client_cache() -> None:
    """Clear cached base LLM clients (primarily for tests)."""
    _LOOP_CLIENT_CACHE.clear()
    _NO_LOOP_CLIENT_CACHE.clear()


def _get_cached_base_client(provider_name: str, model: str = None):
    key = (provider_name, model or "")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is None:
        client = _NO_LOOP_CLIENT_CACHE.get(key)
        if client is None:
            client = registry.get_builder(provider_name)(model)
            _NO_LOOP_CLIENT_CACHE[key] = client
        return client

    bucket = _LOOP_CLIENT_CACHE.get(loop)
    if bucket is None:
        bucket = {}
        _LOOP_CLIENT_CACHE[loop] = bucket
    client = bucket.get(key)
    if client is None:
        client = registry.get_builder(provider_name)(model)
        bucket[key] = client
    return client


class LLMProvider:
    def __init__(self, provider_name: str = None, fallback_provider: str = None):
        settings = get_settings()
        self.provider_name = provider_name or settings.get("DEFAULT_LLM_PROVIDER", "groq")
        fallback = fallback_provider or settings.get("FALLBACK_LLM_PROVIDER")
        if fallback and fallback == self.provider_name:
            fallback = "deepinfra" if self.provider_name != "deepinfra" else "groq"
        self.fallback_provider = fallback

    def get_client(self, model: str = None):
        settings = get_settings()

        if not self.fallback_provider or self.fallback_provider == self.provider_name:
            client = _get_cached_base_client(self.provider_name, model)
            return self._wrap_trace(RetryingChatCompletionClient(client), self.provider_name, model)

        fallback_model = settings.get(f"{self.fallback_provider.upper()}_MODEL")

        try:
            primary = _get_cached_base_client(self.provider_name, model)
        except Exception:
            fallback_client = _get_cached_base_client(self.fallback_provider, fallback_model)
            return self._wrap_trace(
                RetryingChatCompletionClient(fallback_client), self.fallback_provider, fallback_model,
            )

        fallback_client = _get_cached_base_client(self.fallback_provider, fallback_model)
        # Retry each provider briefly inside FallbackChatCompletionClient so rate limits/timeouts fail over fast.
        wrapped = FallbackChatCompletionClient(
            RetryingChatCompletionClient(primary),
            RetryingChatCompletionClient(fallback_client),
        )
        return self._wrap_trace(wrapped, self.provider_name, model)

    @staticmethod
    def _wrap_trace(client, provider_name: str, model: str):
        langfuse_client = LangfuseTracedChatCompletionClient(client, provider_name, model)
        try:
            from monitoring.wrappers.llm import MonitoringTracedChatCompletionClient
            return MonitoringTracedChatCompletionClient(langfuse_client, provider_name, model)
        except Exception:
            return langfuse_client
