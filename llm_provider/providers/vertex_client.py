import asyncio
import os
from pathlib import Path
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
from autogen_ext.models.openai import OpenAIChatCompletionClient
from google.auth import default as google_auth_default
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account

from config import get_settings

MODEL_INFO = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": True,
}

DEFAULT_VERTEX_LOCATION = "global"
DEFAULT_VERTEX_MODEL = "openai/gpt-oss-120b-maas"
_CLOUD_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


def _resolve_credentials_path(raw_path: str | None) -> str | None:
    path_str = (raw_path or "").strip()
    if not path_str:
        return None
    candidate = Path(path_str)
    if candidate.is_file():
        return str(candidate)
    if not candidate.is_absolute():
        engine_dir = Path(__file__).resolve().parents[2]
        for base in (engine_dir.parent, engine_dir):
            resolved = base / candidate
            if resolved.is_file():
                return str(resolved)
    return path_str


def _load_credentials(settings):
    creds_path = _resolve_credentials_path(
        settings.get("GOOGLE_APPLICATION_CREDENTIALS")
        or settings.get("VERTEX_CREDENTIALS_PATH")
        or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    )
    if creds_path:
        creds = service_account.Credentials.from_service_account_file(
            creds_path,
            scopes=list(_CLOUD_SCOPES),
        )
        return creds, getattr(creds, "project_id", None)
    creds, project_id = google_auth_default(scopes=list(_CLOUD_SCOPES))
    return creds, project_id


def _build_base_url(project_id: str, location: str) -> str:
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project_id}/locations/{location}/endpoints/openapi"


def _normalize_vertex_model(model: str | None, configured_model: str | None) -> str:
    raw = (model or "").strip() or (configured_model or "").strip() or DEFAULT_VERTEX_MODEL
    lowered = raw.lower()
    if lowered in ("gpt-oss-120b", "openai/gpt-oss-120b"):
        return "openai/gpt-oss-120b-maas"
    if lowered in ("gpt-oss-20b", "openai/gpt-oss-20b"):
        return "openai/gpt-oss-20b-maas"
    if "/" not in raw:
        return (configured_model or "").strip() or DEFAULT_VERTEX_MODEL
    return raw


class _RefreshingVertexChatCompletionClient(ChatCompletionClient):
    """Wraps OpenAIChatCompletionClient and refreshes Vertex OAuth tokens before expiration."""

    def __init__(self, inner: OpenAIChatCompletionClient, credentials):
        self._inner = inner
        self._credentials = credentials
        self._refresh_lock = asyncio.Lock()

    async def _ensure_valid_token(self) -> None:
        if self._credentials.valid and getattr(self._credentials, "token", None):
            return
        async with self._refresh_lock:
            if not self._credentials.valid or not getattr(self._credentials, "token", None):
                await asyncio.to_thread(self._credentials.refresh, GoogleAuthRequest())
            sdk_client = getattr(self._inner, "_client", None)
            if sdk_client is not None and getattr(self._credentials, "token", None):
                sdk_client.api_key = self._credentials.token

    async def create(
        self,
        messages,
        *,
        tools=[],
        tool_choice="auto",
        json_output=None,
        extra_create_args={},
        cancellation_token=None,
    ) -> CreateResult:
        await self._ensure_valid_token()
        return await self._inner.create(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        )

    async def create_stream(
        self,
        messages,
        *,
        tools=[],
        tool_choice="auto",
        json_output=None,
        extra_create_args={},
        cancellation_token=None,
    ):
        await self._ensure_valid_token()
        async for chunk in self._inner.create_stream(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        ):
            yield chunk

    async def close(self) -> None:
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

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def build_client(model: str = None):
    settings = get_settings()
    creds, detected_project = _load_credentials(settings)

    project_id = (
        (settings.get("VERTEX_PROJECT_ID") or "").strip()
        or (settings.get("GOOGLE_CLOUD_PROJECT") or "").strip()
        or (settings.get("GCP_PROJECT_ID") or "").strip()
        or (detected_project or "").strip()
    )
    if not project_id:
        raise ValueError("VERTEX_PROJECT_ID (or service account project_id) is required for vertex provider")

    location = (settings.get("VERTEX_LOCATION") or "").strip() or DEFAULT_VERTEX_LOCATION
    configured_model = (settings.get("VERTEX_MODEL") or "").strip() or None
    target_model = _normalize_vertex_model(model, configured_model)

    if not creds.valid or not getattr(creds, "token", None):
        creds.refresh(GoogleAuthRequest())

    timeout_s = float(
        settings.get("VERTEX_TIMEOUT_SECONDS", settings.get("LLM_TIMEOUT_SECONDS", 25.0)) or 25.0
    )

    kwargs = {
        "model": target_model,
        "api_key": creds.token,
        "base_url": _build_base_url(project_id, location),
        "model_info": MODEL_INFO,
        "parallel_tool_calls": False,
        "timeout": timeout_s,
        "max_retries": 0,
    }
    reasoning_effort = (settings.get("VERTEX_REASONING_EFFORT") or "").strip()
    if not reasoning_effort and "gpt-oss" in target_model.lower():
        reasoning_effort = "low"
    if reasoning_effort and reasoning_effort.lower() != "default":
        kwargs["reasoning_effort"] = reasoning_effort

    inner = OpenAIChatCompletionClient(**kwargs)
    return _RefreshingVertexChatCompletionClient(inner, creds)
