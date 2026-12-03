import asyncio
from weakref import WeakKeyDictionary

from llm_provider import registry
from llm_provider.fallback_client import FallbackChatCompletionClient, clear_provider_cooldowns
from llm_provider.langfuse_wrapper import LangfuseTracedChatCompletionClient
from llm_provider.retry_client import RetryingChatCompletionClient
from config import get_settings

# Cache base HTTP/SDK clients per running event loop so keep-alive pools are reused across requests.
_LOOP_CLIENT_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def clear_client_cache() -> None:
    """Clear cached base LLM clients and provider cooldowns (primarily for tests)."""
    _LOOP_CLIENT_CACHE.clear()
    clear_provider_cooldowns()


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


_PROVIDER_API_KEY_MAP = {
    "cerebras": "CEREBRAS_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "azure": "AZURE_OPENAI_API_KEY",
}


def _has_vertex_credentials(settings) -> bool:
    return any(
        bool((settings.get(k) or "").strip())
        for k in ("GOOGLE_APPLICATION_CREDENTIALS", "VERTEX_CREDENTIALS_PATH", "VERTEX_PROJECT_ID")
    )


def _has_credentials(settings, provider_name: str) -> bool:
    if provider_name == "vertex":
        has_any = (
            any(bool((settings.get(k) or "").strip()) for k in _PROVIDER_API_KEY_MAP.values())
            or _has_vertex_credentials(settings)
        )
        return _has_vertex_credentials(settings) if has_any else True
    key_name = _PROVIDER_API_KEY_MAP.get(provider_name)
    if not key_name:
        return True
    # Preserve test mocks where settings only define provider/model without API keys.
    has_any_key_configured = (
        any(bool((settings.get(k) or "").strip()) for k in _PROVIDER_API_KEY_MAP.values())
        or _has_vertex_credentials(settings)
    )
    if not has_any_key_configured:
        return True
    return bool((settings.get(key_name) or "").strip())


class LLMProvider:
    def __init__(self, provider_name: str = None, fallback_provider: str = None):
        settings = get_settings()
        raw_provider = provider_name or settings.get("DEFAULT_LLM_PROVIDER", "groq") or "groq"
        self.provider_name = str(raw_provider).strip().lower()

        chain: list[str] = []
        raw_multi = settings.get("FALLBACK_LLM_PROVIDERS")
        if raw_multi:
            for item in str(raw_multi).split(","):
                p = item.strip().lower()
                if p and p != self.provider_name and p not in chain and _has_credentials(settings, p):
                    chain.append(p)

        raw_fallback = fallback_provider or settings.get("FALLBACK_LLM_PROVIDER")
        fallback = str(raw_fallback).strip().lower() if raw_fallback else None
        if fallback and fallback == self.provider_name:
            fallback = "deepinfra" if self.provider_name != "deepinfra" else "groq"
        if fallback and fallback != self.provider_name and fallback not in chain:
            # Explicit fallback_provider argument takes priority at front of chain if credentials exist
            if fallback_provider:
                chain.insert(0, fallback)
            elif _has_credentials(settings, fallback):
                chain.append(fallback)

        self.fallback_providers = chain
        self.fallback_provider = chain[0] if chain else None

    def _build_retrying_fallback(self, settings, fb_provider: str):
        raw_fb_model = settings.get(f"{fb_provider.upper()}_MODEL")
        fallback_model = str(raw_fb_model).strip() if raw_fb_model else None
        fallback_client, fb_pooled = _get_cached_base_client(fb_provider, fallback_model)
        resolved_fb_model = _resolve_client_model_name(fallback_client, fallback_model)
        # Skip long waits on fallback too when another fallback follows it.
        has_next = fb_provider != self.fallback_providers[-1]
        wrapped_fb = RetryingChatCompletionClient(
            fallback_client,
            close_inner=not fb_pooled,
            retry_on_timeout=not has_next,
        )
        return wrapped_fb, fb_provider, resolved_fb_model

    def get_client(self, model: str = None):
        settings = get_settings()
        clean_model = model.strip() if isinstance(model, str) else model

        if not self.fallback_providers:
            client, is_pooled = _get_cached_base_client(self.provider_name, clean_model)
            resolved_model = _resolve_client_model_name(client, clean_model)
            return self._wrap_trace(
                RetryingChatCompletionClient(client, close_inner=not is_pooled),
                self.provider_name,
                resolved_model,
            )

        built_fallbacks: list[tuple[object, str, str | None]] = []
        for fb_prov in self.fallback_providers:
            try:
                built_fallbacks.append(self._build_retrying_fallback(settings, fb_prov))
            except Exception:
                continue

        if not built_fallbacks:
            client, is_pooled = _get_cached_base_client(self.provider_name, clean_model)
            resolved_model = _resolve_client_model_name(client, clean_model)
            return self._wrap_trace(
                RetryingChatCompletionClient(client, close_inner=not is_pooled),
                self.provider_name,
                resolved_model,
            )

        first_fb, first_fb_prov, first_fb_model = built_fallbacks[0]
        extra_fbs = built_fallbacks[1:]

        try:
            primary, primary_pooled = _get_cached_base_client(self.provider_name, clean_model)
        except Exception:
            if not extra_fbs:
                return self._wrap_trace(first_fb, first_fb_prov, first_fb_model)
            second_fb, second_fb_prov, second_fb_model = extra_fbs[0]
            wrapped_fb = FallbackChatCompletionClient(
                first_fb,
                second_fb,
                primary_provider=first_fb_prov,
                primary_model=first_fb_model,
                fallback_provider=second_fb_prov,
                fallback_model=second_fb_model,
                extra_fallbacks=extra_fbs[1:],
            )
            return self._wrap_trace(wrapped_fb, first_fb_prov, first_fb_model)

        resolved_primary_model = _resolve_client_model_name(primary, clean_model)
        # Skip retrying timeouts on primary so stalled calls fail over to fallback immediately.
        wrapped = FallbackChatCompletionClient(
            RetryingChatCompletionClient(primary, close_inner=not primary_pooled, retry_on_timeout=False),
            first_fb,
            primary_provider=self.provider_name,
            primary_model=resolved_primary_model,
            fallback_provider=first_fb_prov,
            fallback_model=first_fb_model,
            extra_fallbacks=extra_fbs,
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
