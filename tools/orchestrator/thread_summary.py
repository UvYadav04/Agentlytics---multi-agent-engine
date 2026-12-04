from agents.orchestrator.config import get_model_config
from llm_provider import LLMProvider, get_settings
from tools.llm_call import ask_llm_async

_SUMMARY_MARKER = "TURN_SUMMARY:"
_ARTIFACTS_MARKER = "ARTIFACTS:"
_PREFERENCES_MARKER = "NEW_PREFERENCES:"

DEFAULT_TOKEN_BUDGET = 3500
PRUNE_THRESHOLD_RATIO = 0.85
_MAX_RESPONSE_CHARS_FOR_SUMMARY = 4000

COMPRESSION_PROMPT = """Compress the following conversation turns into a compact plain-language
summary a data-analysis agent can use as background context. Fold the previous summary and the
older turns below into one updated summary, a few sentences at most. Preserve concrete facts
(file names, columns, numbers, artifact IDs, decisions) and drop pleasantries.

Previous summary:
{previous_summary}

Older turns to fold in:
{fold_turns}

Reply with the updated summary text only, nothing else."""

TURN_ANALYSIS_PROMPT = """Summarize this single completed data-analysis turn as compactly as possible.

Turn:
User: {query}
Assistant: {response}
{artifacts_section}

Reply in this exact format with all headers present:

{summary_marker}
1-2 short lines (max ~200 chars) stating what happened and the key computed findings, numbers, entities, or columns returned. Do NOT write "User requested..." or "the assistant generated code..." filler; keep exact numbers/names.

{artifacts_marker}
{artifacts_instruction}

{preferences_marker}
Durable general user preferences clearly stated in this turn (one per line, e.g. "round amounts to 2 decimals"), NOT one-off query choices. Almost always write None."""


def _format_fold_turns(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        summary = t.get("summary") or t.get("response", "")
        lines.append(f"User: {t.get('query', '')}\nSummary: {summary}")
    return "\n\n".join(lines)


def _format_artifacts_section(created_artifacts: list[dict] | None) -> tuple[str, str]:
    if not created_artifacts:
        return "Created artifacts this turn: none", "Write None."
    lines = ["Created artifacts this turn:"]
    for a in created_artifacts:
        lines.append(f"- {a.get('id', '')} ({a.get('kind', 'artifact')}, title={a.get('title', 'Untitled')!r})")
    instruction = (
        "For EACH created artifact above, write exactly one line: `<artifact_id> | <short 1-line description of what/why it was created>`."
    )
    return "\n".join(lines), instruction


def _parse_response(
    raw: str,
    fallback_summary: str,
    created_artifacts: list[dict] | None = None,
) -> tuple[str, dict[str, str], list[str]]:
    turn_summary = fallback_summary
    artifact_summaries: dict[str, str] = {}
    preferences: list[str] = []

    text = raw or ""
    if _SUMMARY_MARKER in text:
        after_summary = text.split(_SUMMARY_MARKER, 1)[1]
    else:
        after_summary = text

    if _ARTIFACTS_MARKER in after_summary:
        summary_part, _, rest = after_summary.partition(_ARTIFACTS_MARKER)
    elif _PREFERENCES_MARKER in after_summary:
        summary_part, _, rest = after_summary.partition(_PREFERENCES_MARKER)
    else:
        summary_part, rest = after_summary, ""

    cleaned_summary = summary_part.strip()
    if cleaned_summary:
        turn_summary = cleaned_summary

    if _PREFERENCES_MARKER in rest:
        artifacts_part, _, prefs_part = rest.partition(_PREFERENCES_MARKER)
    else:
        artifacts_part, prefs_part = rest, ""

    valid_ids = {str(a.get("id", "")) for a in (created_artifacts or []) if a.get("id")}
    for line in artifacts_part.strip().splitlines():
        line = line.strip().lstrip("-*").strip()
        if not line or line.lower() == "none" or "|" not in line:
            continue
        aid, _, desc = line.partition("|")
        aid = aid.strip()
        desc = desc.strip()
        if aid and desc and (not valid_ids or aid in valid_ids):
            artifact_summaries[aid] = desc

    for line in prefs_part.strip().splitlines():
        line = line.strip().lstrip("-*").strip()
        if line and line.lower() != "none":
            preferences.append(line)

    return turn_summary, artifact_summaries, preferences


async def analyze_turn(
    query: str,
    response: str,
    created_artifacts: list[dict] | None = None,
) -> tuple[str, dict[str, str], list[str]]:
    """Summarize one completed turn + any created artifacts + durable preferences."""
    model_config = get_model_config()
    fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
    client = LLMProvider(model_config["provider"], fallback_provider=fallback_provider).get_client(model_config["model"])

    capped_response = (response or "").strip()
    if len(capped_response) > _MAX_RESPONSE_CHARS_FOR_SUMMARY:
        capped_response = capped_response[:_MAX_RESPONSE_CHARS_FOR_SUMMARY].rstrip() + "..."

    artifacts_section, artifacts_instruction = _format_artifacts_section(created_artifacts)
    prompt = TURN_ANALYSIS_PROMPT.format(
        query=query,
        response=capped_response,
        artifacts_section=artifacts_section,
        artifacts_instruction=artifacts_instruction,
        summary_marker=_SUMMARY_MARKER,
        artifacts_marker=_ARTIFACTS_MARKER,
        preferences_marker=_PREFERENCES_MARKER,
    )
    fallback_summary = (capped_response[:240] + "...") if len(capped_response) > 240 else capped_response
    raw = (await ask_llm_async(client, prompt)).strip()
    return _parse_response(raw, fallback_summary, created_artifacts=created_artifacts)


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def estimate_thread_context_tokens(summary: str, recent_turns: list[dict], query: str = "") -> int:
    total = (estimate_tokens(summary) if summary else 0) + estimate_tokens(query)
    for turn in recent_turns or []:
        total += estimate_tokens(turn.get("query", ""))
        total += estimate_tokens(turn.get("summary") or turn.get("response") or "")
        for art in turn.get("artifacts_created") or []:
            if isinstance(art, dict):
                total += estimate_tokens(f"{art.get('id', '')} {art.get('summary', '')}")
            else:
                total += estimate_tokens(str(art))
    return total


def token_budget() -> int:
    raw = get_settings().get("MEMORY_TOKEN_BUDGET")
    try:
        return int(raw) if raw else DEFAULT_TOKEN_BUDGET
    except (TypeError, ValueError):
        return DEFAULT_TOKEN_BUDGET


def should_prune(summary: str, recent_turns: list[dict], query: str = "") -> bool:
    budget = token_budget()
    used = estimate_thread_context_tokens(summary, recent_turns, query)
    return len(recent_turns or []) > 1 and used >= budget * PRUNE_THRESHOLD_RATIO


async def compress_context(previous_summary: str, recent_turns: list[dict]) -> tuple[str, list[dict]]:
    if len(recent_turns or []) <= 1:
        return previous_summary, recent_turns

    turns_to_fold = recent_turns[:-1]
    kept_turns = recent_turns[-1:]

    model_config = get_model_config()
    fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
    client = LLMProvider(model_config["provider"], fallback_provider=fallback_provider).get_client(model_config["model"])

    prompt = COMPRESSION_PROMPT.format(
        previous_summary=previous_summary or "(none yet)",
        fold_turns=_format_fold_turns(turns_to_fold),
    )
    try:
        raw = (await ask_llm_async(client, prompt)).strip()
    except Exception:
        return previous_summary, kept_turns
    return raw or previous_summary, kept_turns
