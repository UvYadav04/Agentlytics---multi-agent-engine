import asyncio
from weakref import WeakKeyDictionary

from llm_provider import registry
from llm_provider.fallback_client import FallbackChatCompletionClient
from llm_provider.langfuse_wrapper import LangfuseTracedChatCompletionClient
from llm_provider.retry_client import RetryingChatCompletionClient
from config import get_settings

# Cache base HTTP/SDK clients per running event loop so keep-alive pools are reused across requests.
_LOOP_CLIENT_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def clear_client_cache() -> None:
    """Clear cached base LLM clients (primarily for tests)."""
    _LOOP_CLIENT_CACHE.clear()


def _is_client_closed(client) -> bool:
    sdk_client = getattr(client, "_client", None)
    is_closed_fn = getattr(sdk_client, "is_closed", None)
    if callable(is_closed_fn):
        try:
            return bool(is_closed_fn())
        except Exception:
            return False
    return False


def _get_cached_base_client(provider_name: str, model: str = None) -> tuple[object, bool]:
    """Return (client, is_pooled). Only pools when inside a running asyncio event loop."""
    key = (provider_name, model or "")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return registry.get_builder(provider_name)(model), False

    bucket = _LOOP_CLIENT_CACHE.get(loop)
    if bucket is None:
        bucket = {}
        _LOOP_CLIENT_CACHE[loop] = bucket
    client = bucket.get(key)
    if client is None or _is_client_closed(client):
        client = registry.get_builder(provider_name)(model)
        bucket[key] = client
    return client, True


def _resolve_client_model_name(client: object, explicit_model: str | None) -> str | None:
    if explicit_model:
        return explicit_model
    create_args = getattr(client, "_create_args", None)
    if isinstance(create_args, dict) and create_args.get("model"):
        return str(create_args["model"])
    return getattr(client, "model", None)


class LLMProvider:
    def __init__(self, provider_name: str = None, fallback_provider: str = None):
        settings = get_settings()
        raw_provider = provider_name or settings.get("DEFAULT_LLM_PROVIDER", "groq") or "groq"
        self.provider_name = str(raw_provider).strip().lower()
        raw_fallback = fallback_provider or settings.get("FALLBACK_LLM_PROVIDER")
        fallback = str(raw_fallback).strip().lower() if raw_fallback else None
        if fallback and fallback == self.provider_name:
            fallback = "deepinfra" if self.provider_name != "deepinfra" else "groq"
        self.fallback_provider = fallback

    def get_client(self, model: str = None):
        settings = get_settings()
        clean_model = model.strip() if isinstance(model, str) else model

        if not self.fallback_provider or self.fallback_provider == self.provider_name:
            client, is_pooled = _get_cached_base_client(self.provider_name, clean_model)
            resolved_model = _resolve_client_model_name(client, clean_model)
            return self._wrap_trace(
                RetryingChatCompletionClient(client, close_inner=not is_pooled),
                self.provider_name,
                resolved_model,
            )

        raw_fb_model = settings.get(f"{self.fallback_provider.upper()}_MODEL")
        fallback_model = str(raw_fb_model).strip() if raw_fb_model else None

        try:
            primary, primary_pooled = _get_cached_base_client(self.provider_name, clean_model)
        except Exception:
            fallback_client, fb_pooled = _get_cached_base_client(self.fallback_provider, fallback_model)
            resolved_fb_model = _resolve_client_model_name(fallback_client, fallback_model)
            return self._wrap_trace(
                RetryingChatCompletionClient(fallback_client, close_inner=not fb_pooled),
                self.fallback_provider,
                resolved_fb_model,
            )

        fallback_client, fb_pooled = _get_cached_base_client(self.fallback_provider, fallback_model)
        resolved_primary_model = _resolve_client_model_name(primary, clean_model)
        resolved_fb_model = _resolve_client_model_name(fallback_client, fallback_model)
        # Skip retrying timeouts on primary so stalled calls fail over to fallback immediately.
        wrapped = FallbackChatCompletionClient(
            RetryingChatCompletionClient(primary, close_inner=not primary_pooled, retry_on_timeout=False),
            RetryingChatCompletionClient(fallback_client, close_inner=not fb_pooled),
            primary_provider=self.provider_name,
            primary_model=resolved_primary_model,
            fallback_provider=self.fallback_provider,
            fallback_model=resolved_fb_model,
        )
        return self._wrap_trace(wrapped, self.provider_name, resolved_primary_model)

    @staticmethod
    def _wrap_trace(client, provider_name: str, model: str):
        langfuse_client = LangfuseTracedChatCompletionClient(client, provider_name, model)
        try:
            from monitoring.wrappers.llm import MonitoringTracedChatCompletionClient
            return MonitoringTracedChatCompletionClient(langfuse_client, provider_name, model)
        except Exception:
            return langfuse_client
