from autogen_ext.models.openai import OpenAIChatCompletionClient

from config import get_settings

MODEL_INFO = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": True,
}

DEFAULT_OPENROUTER_MODEL = "openai/gpt-oss-120b"


def build_client(model: str = None):
    settings = get_settings()
    configured_model = (settings.get("OPENROUTER_MODEL") or "").strip() or None
    raw_model = (model or "").strip() or configured_model or DEFAULT_OPENROUTER_MODEL
    if raw_model.lower() == "gpt-oss-120b":
        target_model = "openai/gpt-oss-120b"
    # OpenRouter requires provider-prefixed model slugs (e.g. meta-llama/..., openai/...)
    elif "/" not in raw_model:
        target_model = configured_model or DEFAULT_OPENROUTER_MODEL
    else:
        target_model = raw_model

    headers = {
        "HTTP-Referer": "https://agentlytics.ai",
        "X-Title": "DataAnalyzer",
    }

    timeout_s = float(settings.get("LLM_TIMEOUT_SECONDS", 20.0) or 20.0)

    return OpenAIChatCompletionClient(
        model=target_model,
        api_key=(settings.get("OPENROUTER_API_KEY") or "").strip() or None,
        base_url="https://openrouter.ai/api/v1",
        model_info=MODEL_INFO,
        parallel_tool_calls=False,
        default_headers=headers,
        timeout=timeout_s,
        max_retries=0,
    )
