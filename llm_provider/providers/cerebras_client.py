from autogen_ext.models.openai import OpenAIChatCompletionClient

from config import get_settings

MODEL_INFO = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": True,
}

DEFAULT_CEREBRAS_MODEL = "gpt-oss-120b"


def build_client(model: str = None):
    settings = get_settings()
    configured_model = (getattr(settings, "CEREBRAS_MODEL", None) or "").strip() or None
    raw_model = (model or "").strip() or configured_model or DEFAULT_CEREBRAS_MODEL
    target_model = raw_model
    # Guard against inheriting foreign provider models
    if target_model.startswith("openai/"):
        target_model = target_model[len("openai/"):]
    if ":free" in target_model or "nemotron" in target_model.lower() or "/" in target_model:
        target_model = configured_model or DEFAULT_CEREBRAS_MODEL

    timeout_s = float(settings.get("LLM_TIMEOUT_SECONDS", 20.0) or 20.0)
    api_key = (settings.get("CEREBRAS_API_KEY") or "").strip() or None

    kwargs = {
        "model": target_model,
        "api_key": api_key,
        "base_url": "https://api.cerebras.ai/v1",
        "model_info": MODEL_INFO,
        "parallel_tool_calls": False,
        "timeout": timeout_s,
        "max_retries": 0,
    }
    reasoning_effort = (settings.get("CEREBRAS_REASONING_EFFORT") or "").strip()
    if not reasoning_effort and "gpt-oss" in target_model.lower():
        reasoning_effort = "low"
    if reasoning_effort and reasoning_effort.lower() != "default":
        kwargs["reasoning_effort"] = reasoning_effort

    return OpenAIChatCompletionClient(**kwargs)
