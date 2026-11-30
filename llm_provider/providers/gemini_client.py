from autogen_ext.models.openai import OpenAIChatCompletionClient

from config import get_settings

MODEL_INFO = {
    "vision": True,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": True,
}


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 20.0
DEFAULT_GEMINI_REASONING_EFFORT = "minimal"


def build_client(model: str = None):
    settings = get_settings()
    api_key = (settings.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    configured_model = settings.get("GEMINI_MODEL")
    target_model = model or configured_model or DEFAULT_GEMINI_MODEL
    if target_model.startswith("google/"):
        target_model = target_model[len("google/"):]
    # Guard against inheriting foreign provider model IDs (e.g. openai/gpt-oss-120b, Qwen/..., :free)
    if "/" in target_model or ":free" in target_model:
        target_model = configured_model or DEFAULT_GEMINI_MODEL

    timeout_s = float(settings.get("GEMINI_TIMEOUT_SECONDS", settings.get("LLM_TIMEOUT_SECONDS", DEFAULT_GEMINI_TIMEOUT_SECONDS)) or DEFAULT_GEMINI_TIMEOUT_SECONDS)
    reasoning_effort = settings.get("GEMINI_REASONING_EFFORT", DEFAULT_GEMINI_REASONING_EFFORT)

    kwargs = {
        "model": target_model,
        "api_key": api_key,
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model_info": MODEL_INFO,
        "parallel_tool_calls": False,
        "timeout": timeout_s,
        "max_retries": 0,
    }
    if reasoning_effort and str(reasoning_effort).lower() != "default":
        kwargs["reasoning_effort"] = reasoning_effort

    return OpenAIChatCompletionClient(**kwargs)
