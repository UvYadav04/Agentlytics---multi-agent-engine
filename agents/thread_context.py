import json
import re

_LEGACY_RESPONSE_MAX_CHARS = 240
_TURN_SUMMARY_MAX_CHARS = 240
_MAX_EXECUTED_QUERY_CHARS = 240
_SYNTHETIC_TABLE_SUFFIX_RE = re.compile(r"^([0-9a-f]{8,})_table_\d+$")


def collapse_file_refs(file_ids: list | None) -> list[str]:
    """Collapse synthetic child sheet IDs (`<parent_id>_table_N`) to unique parent file_ids."""
    collapsed: list[str] = []
    seen: set[str] = set()
    for raw in file_ids or []:
        fid = str(raw or "").strip()
        if not fid:
            continue
        match = _SYNTHETIC_TABLE_SUFFIX_RE.match(fid)
        canonical = match.group(1) if match else fid
        if canonical not in seen:
            seen.add(canonical)
            collapsed.append(canonical)
    return collapsed


def format_database_executed(query_results: list[dict] | None) -> str:
    """Format executed DB queries into a compact `query -> aggregated result` string."""
    if not query_results:
        return ""
    successful = [q for q in query_results if isinstance(q, dict) and q.get("success")]
    chosen = successful[-1] if successful else (query_results[-1] if isinstance(query_results[-1], dict) else None)
    if not chosen:
        return ""
    raw_q = chosen.get("query")
    if isinstance(raw_q, dict):
        if "statement" in raw_q and len(raw_q) == 1:
            q_str = str(raw_q["statement"])
        elif "sql" in raw_q and len(raw_q) == 1:
            q_str = str(raw_q["sql"])
        else:
            q_str = json.dumps(raw_q, separators=(",", ":"), default=str)
    else:
        q_str = str(raw_q or "")
    q_str = " ".join(q_str.split())
    if len(q_str) > _MAX_EXECUTED_QUERY_CHARS:
        q_str = q_str[:_MAX_EXECUTED_QUERY_CHARS - 3].rstrip() + "..."
    if chosen.get("success"):
        row_count = chosen.get("row_count", 0)
        cols = chosen.get("columns") or []
        col_part = f" (cols: {', '.join(str(c) for c in cols[:8])})" if cols else ""
        return f"{q_str} -> {row_count} rows{col_part}"
    return f"{q_str} -> failed"


def format_json_executed(query_results: list[dict] | None) -> str:
    """Format executed JSON DuckDB queries into a compact summary string."""
    if not query_results:
        return ""
    successful = [q for q in query_results if isinstance(q, dict) and q.get("success")]
    chosen = successful[-1] if successful else (query_results[-1] if isinstance(query_results[-1], dict) else None)
    if not chosen:
        return ""
    q_str = " ".join(str(chosen.get("sql") or "").split())
    if len(q_str) > _MAX_EXECUTED_QUERY_CHARS:
        q_str = q_str[:_MAX_EXECUTED_QUERY_CHARS - 3].rstrip() + "..."
    if chosen.get("success"):
        row_count = chosen.get("row_count", 0)
        cols = chosen.get("columns") or []
        col_part = f" (cols: {', '.join(str(c) for c in cols[:8])})" if cols else ""
        return f"{q_str} -> {row_count} rows{col_part}"
    return f"{q_str} -> failed"


def database_findings_artifacts(findings) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()
    for chart in getattr(findings, "charts", None) or []:
        cid = chart.get("chart_id") or chart.get("location") or chart.get("title")
        if cid and cid not in seen:
            seen.add(cid)
            items.append({"id": cid, "kind": "chart", "title": chart.get("title") or ""})
    for dash in getattr(findings, "dashboards", None) or []:
        if isinstance(dash, dict):
            did = dash.get("dashboard_id") or dash.get("title")
            if did and did not in seen:
                seen.add(did)
                items.append({"id": did, "kind": "dashboard", "title": dash.get("title") or "Live dashboard"})
    return items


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
            if not turn_summary:
                turn_summary = _compact_text(turn.get("query", ""), _TURN_SUMMARY_MAX_CHARS)
            else:
                turn_summary = _compact_text(turn_summary, _TURN_SUMMARY_MAX_CHARS)
            entry = f"- Query {idx}: {turn_summary}"
            executed = (turn.get("executed") or "").strip()
            if executed:
                entry += f" | executed: {executed}"
            files_used = collapse_file_refs(turn.get("files_used") or [])
            artifacts_created = turn.get("artifacts_created") or []
            if files_used:
                has_per_turn_attribution = True
                entry += f" | files: {', '.join(files_used)}"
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
