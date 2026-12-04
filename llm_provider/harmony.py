import json
import logging
import re
import uuid
from typing import Any, Sequence

from autogen_core import FunctionCall
from autogen_core.models import CreateResult

logger = logging.getLogger("llm_provider.harmony")

_HARMONY_MARKERS = ("<|channel|>", "<|call|>", "<|message|>", "<|start|>assistant")

_HARMONY_TOOL_CALL_RE = re.compile(
    r"(?:<\|start\|>\s*assistant\s*)?"
    r"<\|channel\|>\s*(?:commentary|analysis)\s+"
    r"to=(?:functions\.)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\b(?:(?!<\|(?:channel|start|call|end|return)\|).)*?"
    r"<\|message\|>\s*(?P<args>.*?)(?=<\|call\|>|<\|end\|>|<\|return\|>|<\|start\|>|$)",
    re.DOTALL,
)

_HARMONY_SCAFFOLD_RE = re.compile(
    r"<\|start\|>\s*assistant\s*<\|channel\|>"
    r"|<\|channel\|>\s*(?:analysis|commentary|final)\b(?:[^<\n]|<\|constrain\|>)*<\|message\|>"
    r"|<\|channel\|>\s*(?:analysis|commentary)\s+to="
    r"|<\|message\|>.*<\|(?:call|return|end)\|>",
    re.DOTALL,
)

_HARMONY_ANALYSIS_RE = re.compile(
    r"(?:<\|start\|>\s*assistant\s*)?"
    r"<\|channel\|>\s*analysis\s*<\|message\|>\s*(?P<thought>.*?)(?=<\|end\|>|<\|start\|>|<\|channel\|>|$)",
    re.DOTALL,
)

_HARMONY_FINAL_RE = re.compile(
    r"(?:<\|start\|>\s*assistant\s*)?"
    r"<\|channel\|>\s*final\s*<\|message\|>\s*(?P<text>.*?)(?=<\|return\|>|<\|end\|>|<\|start\|>|$)",
    re.DOTALL,
)


class HarmonyToolCallLeakError(RuntimeError):
    """Raised when an LLM leaks raw unparseable Harmony control tokens instead of structured tool_calls."""


def contains_harmony_tokens(text: object) -> bool:
    if not isinstance(text, str) or "<|" not in text:
        return False
    return any(marker in text for marker in _HARMONY_MARKERS)


def _extract_tool_names(tools: Sequence[Any]) -> set[str]:
    names: set[str] = set()
    for tool in tools or ():
        name = getattr(tool, "name", None)
        if not name and isinstance(tool, dict):
            name = tool.get("name") or (tool.get("function") or {}).get("name")
        elif not name and hasattr(tool, "schema"):
            schema = getattr(tool, "schema", None)
            if isinstance(schema, dict):
                name = schema.get("name")
        if name:
            names.add(str(name))
    return names


def _parse_json_object(raw_args: str) -> dict[str, Any] | None:
    stripped = (raw_args or "").strip()
    if not stripped:
        return {}
    try:
        parsed, _ = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def recover_harmony_tool_calls(result: CreateResult, tools: Sequence[Any] = ()) -> CreateResult:
    """Convert leaked OpenAI Harmony tool-call text into structured AutoGen FunctionCall objects."""
    if not isinstance(result.content, str) or not contains_harmony_tokens(result.content):
        return result

    text = result.content
    thought = result.thought
    if not thought:
        analysis_matches = [m.group("thought").strip() for m in _HARMONY_ANALYSIS_RE.finditer(text)]
        analysis_matches = [t for t in analysis_matches if t]
        if analysis_matches:
            thought = "\n".join(analysis_matches)

    allowed_names = _extract_tool_names(tools)
    tool_matches = list(_HARMONY_TOOL_CALL_RE.finditer(text))
    if tool_matches:
        calls: list[FunctionCall] = []
        for match in tool_matches:
            name = match.group("name").strip()
            if allowed_names and name not in allowed_names:
                logger.warning("Ignoring leaked Harmony call to unknown tool %r (allowed=%s)", name, sorted(allowed_names))
                continue
            parsed = _parse_json_object(match.group("args"))
            if parsed is None:
                calls = []
                break
            calls.append(
                FunctionCall(
                    id=f"harmony_{uuid.uuid4().hex[:12]}",
                    name=name,
                    arguments=json.dumps(parsed, ensure_ascii=False),
                )
            )

        if calls:
            logger.warning(
                "Recovered %d leaked Harmony tool call(s) into structured FunctionCall(s): %s",
                len(calls),
                [c.name for c in calls],
            )
            return CreateResult(
                finish_reason="function_calls",
                content=calls,
                usage=result.usage,
                cached=result.cached,
                logprobs=result.logprobs,
                thought=thought,
            )

        raise HarmonyToolCallLeakError(
            "Model leaked raw Harmony tool-call tokens with malformed or unknown tool payload."
        )

    final_matches = [m.group("text").strip() for m in _HARMONY_FINAL_RE.finditer(text)]
    final_text = "\n\n".join(t for t in final_matches if t)
    if final_text and not contains_harmony_tokens(final_text):
        logger.warning("Stripped leaked Harmony final-channel wrapper tokens from text response.")
        return CreateResult(
            finish_reason=result.finish_reason,
            content=final_text,
            usage=result.usage,
            cached=result.cached,
            logprobs=result.logprobs,
            thought=thought,
        )

    if _HARMONY_SCAFFOLD_RE.search(text):
        raise HarmonyToolCallLeakError("Model leaked raw Harmony control tokens in response content.")

    return result
