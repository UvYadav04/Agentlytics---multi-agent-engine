_LEGACY_RESPONSE_MAX_CHARS = 400


def _compact_text(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head - 5
    return f"{text[:head].rstrip()} ... {text[-tail:].lstrip()}"


def _format_artifact(art) -> str:
    if isinstance(art, dict):
        aid = art.get("id") or art.get("ref") or ""
        kind = art.get("kind") or "artifact"
        desc = art.get("summary") or art.get("title") or ""
        if aid and desc:
            return f"{aid} ({kind}): {desc}"
        return f"{aid} ({kind})".strip()
    return str(art)


def _extract_turns(thread_context: dict | None, agent: str = "orchestrator") -> list[dict]:
    if not thread_context:
        return []
    raw = thread_context.get("recent_turns")
    if isinstance(raw, dict):
        return list(raw.get(agent) or [])
    if isinstance(raw, list):
        return list(raw) if agent == "orchestrator" else [t for t in raw if t.get("agent") == agent]
    return []


def thread_context_brief(thread_context: dict | None, agent: str = "orchestrator") -> str:
    if not thread_context:
        return ""

    lines = []

    summary = thread_context.get("summary")
    if summary and agent == "orchestrator":
        lines.append(f"Earlier summary: {summary}")

    recent_turns = _extract_turns(thread_context, agent=agent)
    has_per_turn_attribution = False
    if recent_turns:
        header = "Prior queries in this chat:" if agent == "orchestrator" else f"Prior {agent} queries in this chat:"
        lines.append(header)
        for idx, turn in enumerate(recent_turns, start=1):
            turn_summary = (turn.get("summary") or "").strip()
            if not turn_summary:
                turn_summary = _compact_text(turn.get("response", ""), _LEGACY_RESPONSE_MAX_CHARS)
            entry = f"- Query {idx}: {turn.get('query', '')} -> {turn_summary}"
            files_used = turn.get("files_used") or []
            artifacts_created = turn.get("artifacts_created") or []
            if files_used:
                has_per_turn_attribution = True
                entry += f" | files: {', '.join(str(f) for f in files_used)}"
            if artifacts_created:
                has_per_turn_attribution = True
                entry += f" | artifacts: {'; '.join(_format_artifact(a) for a in artifacts_created)}"
            lines.append(entry)

    if agent == "orchestrator" and not has_per_turn_attribution:
        files_used = thread_context.get("files_used") or []
        if files_used:
            lines.append(f"Queried file_ids: {files_used}")
        files_created = thread_context.get("files_created") or []
        if files_created:
            lines.append(f"Produced artifacts: {files_created}")

    return "\n".join(lines)
