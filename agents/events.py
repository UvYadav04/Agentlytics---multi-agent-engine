import json
from typing import Any, Callable, Optional

_AGENT_TOOLS = {
    "invoke_tabular_agent",
    "invoke_json_agent",
    "invoke_document_agent",
    "invoke_document_processor",
    "invoke_database_agent",
}
_WRITER_TOOLS = {"generate_report"}
_MAX_CACHED_CALL_LABELS = 128


def _clip(text: Any, max_len: int = 48) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _parse_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _parse_list_arg(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            return []
    return []


def _extract_file_ids(args: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for item in _parse_list_arg(args.get("assigned_files")):
        if isinstance(item, dict):
            fid = item.get("file_id") or item.get("id") or item.get("fileId")
            if fid:
                ids.append(str(fid))
        elif isinstance(item, str) and item.strip():
            ids.append(item.strip())
    for item in _parse_list_arg(args.get("file_ids")):
        if isinstance(item, str) and item.strip():
            ids.append(item.strip())
    if isinstance(args.get("file_id"), str) and args["file_id"].strip():
        ids.append(args["file_id"].strip())
    return list(dict.fromkeys(ids))


def _resolve_filenames(args: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    files_map = ctx.get("files") or {}
    names: list[str] = []
    for fid in _extract_file_ids(args):
        name = files_map.get(fid)
        if name and name not in names:
            names.append(str(name))
    return names


def _format_names(names: list[str], max_items: int = 2) -> str:
    if not names:
        return ""
    clipped = [_clip(n, 36) for n in names]
    if len(clipped) <= max_items:
        return ", ".join(clipped)
    return f"{', '.join(clipped[:max_items])} and {len(clipped) - max_items} more"


def _resolve_connection_name(args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    cid = args.get("connection_id")
    if not isinstance(cid, str) or not cid.strip():
        return None
    conns = ctx.get("connections") or {}
    name = conns.get(cid.strip())
    return _clip(name, 36) if name else None


def _format_chart_action(specs: list[Any], *, single_verb: str = "Creating chart", multi_verb: str = "Creating") -> Optional[str]:
    if not specs:
        return None
    if len(specs) == 1 and isinstance(specs[0], dict) and specs[0].get("title"):
        return f"{single_verb}: {_clip(specs[0]['title'], 40)}"
    if len(specs) == 1:
        return single_verb
    return f"{multi_verb} {len(specs)} charts"


def _fmt_file_action(verb: str, args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    names = _resolve_filenames(args, ctx)
    return f"{verb} {_format_names(names)}" if names else None


def _fmt_query_action(prefix: str, args: dict[str, Any], key: str = "query") -> Optional[str]:
    val = args.get(key)
    if isinstance(val, str) and val.strip():
        return f'{prefix} "{_clip(val, 40)}"'
    return None


def _fmt_run_python(args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    viz = _parse_list_arg(args.get("visualizations"))
    if viz:
        return _format_chart_action(viz)
    dash_title = args.get("dashboard_title")
    if isinstance(dash_title, str) and dash_title.strip():
        return f"Building dashboard: {_clip(dash_title, 40)}"
    names = _resolve_filenames(args, ctx)
    if not names:
        all_files = list((ctx.get("files") or {}).values())
        if all_files:
            names = [str(n) for n in all_files]
    return f"Analyzing {_format_names(names)}" if names else None


def _fmt_compare_documents(args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    names = _resolve_filenames(args, ctx)
    query = args.get("query")
    has_q = isinstance(query, str) and query.strip()
    if names and has_q:
        return f'Comparing {_format_names(names)} on "{_clip(query, 32)}"'
    if has_q:
        return f'Comparing documents on "{_clip(query, 36)}"'
    if names:
        return f"Comparing {_format_names(names)}"
    return None


def _fmt_search_within_file(args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    names = _resolve_filenames(args, ctx)
    query = args.get("query")
    has_q = isinstance(query, str) and query.strip()
    target = _format_names(names) if names else "document"
    if has_q:
        return f'Searching {target} for "{_clip(query, 34)}"'
    return f"Searching {target}" if names else None


def _fmt_title_action(prefix: str, args: dict[str, Any], *keys: str) -> Optional[str]:
    for k in keys:
        val = args.get(k)
        if isinstance(val, str) and val.strip():
            return f"{prefix}: {_clip(val, 40)}"
    return None


def _fmt_db_action(prefix: str, args: dict[str, Any], ctx: dict[str, Any]) -> Optional[str]:
    conn = _resolve_connection_name(args, ctx)
    return f"{prefix} {conn}" if conn else None


_ARG_FORMATTERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], Optional[str]]] = {
    "invoke_tabular_agent": lambda a, c: _fmt_file_action("Analyzing", a, c),
    "invoke_json_agent": lambda a, c: _fmt_file_action("Analyzing", a, c),
    "invoke_document_agent": lambda a, c: _fmt_file_action("Searching", a, c),
    "invoke_document_processor": lambda a, c: _fmt_file_action("Reading", a, c),
    "invoke_database_agent": lambda a, c: _fmt_db_action("Querying", a, c),
    "search_files": lambda a, _c: _fmt_query_action("Searching files for", a),
    "get_file_details": lambda a, c: _fmt_file_action("Inspecting", a, c),
    "generate_csv": lambda a, c: _fmt_title_action("Exporting CSV", a, "name") or _fmt_file_action("Exporting CSV for", a, c),
    "generate_report": lambda a, _c: _fmt_title_action("Writing report", a, "title", "name"),
    "generate_dashboard": lambda a, _c: _fmt_title_action("Building dashboard", a, "title", "name"),
    "run_python": _fmt_run_python,
    "create_visualizations": lambda a, _c: _format_chart_action(_parse_list_arg(a.get("specs") or a.get("visualizations"))),
    "create_visualization": lambda a, _c: _fmt_title_action("Creating chart", a, "title"),
    "propose_visualization": lambda a, _c: _fmt_title_action("Configuring chart", a, "title"),
    "build_live_dashboard": lambda a, c: _fmt_title_action("Building dashboard", a, "title") or _fmt_db_action("Building dashboard from", a, c),
    "search_documents": lambda a, _c: _fmt_query_action("Searching documents for", a),
    "search_within_file": _fmt_search_within_file,
    "compare_documents": _fmt_compare_documents,
    "search_tables": lambda a, _c: _fmt_query_action("Searching tables for", a),
    "get_file_overview": lambda a, c: _fmt_file_action("Inspecting", a, c),
    "list_file_sections": lambda a, c: _fmt_file_action("Listing sections in", a, c),
    "list_tables": lambda a, c: _fmt_file_action("Listing tables in", a, c),
    "search_for_contradictions": lambda a, _c: _fmt_query_action("Checking contradictions for", a, key="claim"),
    "verify_chunk_supports_claim": lambda a, _c: _fmt_query_action("Verifying:", a, key="claim"),
    "execute_query": lambda a, c: _fmt_db_action("Querying", a, c),
    "inspect_schema": lambda a, c: _fmt_db_action("Inspecting schema for", a, c),
    "inspect_json_schema": lambda a, c: _fmt_file_action("Inspecting schema for", a, c),
    "query_json": lambda a, _c: _fmt_query_action("Querying JSON:", a, key="sql"),
}


def _result_status_message(names: list[str], any_error: bool) -> Optional[str]:
    if any_error:
        return "Recovering from an error..."
    if any(n in _AGENT_TOOLS for n in names):
        return "Synthesizing findings..."
    if any(n in _WRITER_TOOLS for n in names):
        return "Finalizing report..."
    return None


def make_tool_event_translator(
    friendly_names: dict[str, str],
    *,
    include_result_status: bool = False,
    context_provider: Optional[Callable[[], dict[str, Any]]] = None,
):
    call_labels: dict[str, str] = {}

    def _base_label(name: str) -> str:
        return friendly_names.get(name, name)

    def _remember_label(key: str, label: str) -> None:
        if len(call_labels) >= _MAX_CACHED_CALL_LABELS:
            call_labels.pop(next(iter(call_labels)), None)
        call_labels[key] = label

    def _format_call_label(call) -> str:
        name = getattr(call, "name", "")
        formatter = _ARG_FORMATTERS.get(name)
        if formatter is not None:
            ctx = context_provider() if context_provider is not None else {}
            args = _parse_args(getattr(call, "arguments", None))
            custom = formatter(args, ctx)
            if custom:
                return custom
        return _base_label(name)

    def translate(event) -> list[dict]:
        event_type = type(event).__name__

        if event_type == "ToolCallRequestEvent":
            labels: list[str] = []
            calls_data: list[dict] = []
            for call in event.content:
                label = _format_call_label(call)
                labels.append(label)
                call_id = getattr(call, "id", None)
                if call_id:
                    _remember_label(f"id:{call_id}", label)
                _remember_label(f"name:{call.name}", label)
                calls_data.append({"name": call.name, "arguments": getattr(call, "arguments", None)})
            return [{"type": "tool_call", "message": "; ".join(labels), "calls": calls_data}]

        if event_type == "ToolCallExecutionEvent":
            names = [res.name for res in event.content]
            any_error = any(getattr(res, "is_error", False) for res in event.content)
            labels: list[str] = []
            results_data: list[dict] = []
            for res in event.content:
                call_id = getattr(res, "call_id", None)
                label = (
                    call_labels.pop(f"id:{call_id}", None)
                    if call_id else None
                ) or call_labels.pop(f"name:{res.name}", None) or _base_label(res.name)
                labels.append(label)
                results_data.append({
                    "name": res.name,
                    "content": getattr(res, "content", None),
                    "is_error": getattr(res, "is_error", False),
                })

            events = [{"type": "tool_error" if any_error else "tool_result", "message": "; ".join(labels), "results": results_data}]
            if include_result_status:
                status_msg = _result_status_message(names, any_error)
                if status_msg:
                    events.append({"type": "status", "message": status_msg})
            return events

        return []

    return translate
