import re

from tools.orchestrator.file_catalog import is_tabular_output_ref

CORE_TOOLS = [
    "list_files",
    "search_files",
    "get_file_details",
    "list_tables",
    "list_file_formats",
    # "generate_hypotheses",
    "invoke_tabular_agent",
    "invoke_database_agent",
    "invoke_document_agent",
    "invoke_document_processor",
    "generate_csv",
    "generate_report",
    "ask_user",
]

CAPABILITY_TOOLS: dict[str, dict] = {}

_CSV_REQUEST_RE = re.compile(
    r"\b(?:csv|export|download(?:able)?|spreadsheet|excel|xlsx)\b",
    re.IGNORECASE,
)
_REPORT_REQUEST_RE = re.compile(
    r"\b(?:report|document|briefing|memo|write[- ]?up|executive\s+summary)\b",
    re.IGNORECASE,
)


def select_orchestrator_tools(
    catalog,
    database_connections: list | None = None,
    objective: str = "",
    max_files_in_brief: int = 15,
) -> list[str]:
    """Select only the Orchestrator tools relevant to the workspace and objective."""
    entries = catalog.browsable() if catalog is not None else []
    has_tabular = any(
        is_tabular_output_ref(getattr(e, "output_ref", ""))
        or getattr(e, "file_type", None) in ("csv", "parquet", "table")
        for e in entries
    )
    has_documents = any(getattr(e, "file_type", None) in ("pdf", "txt") for e in entries)
    has_databases = bool(database_connections)

    selected: list[str] = []
    if len(entries) > max_files_in_brief:
        selected.extend(["list_files", "search_files", "get_file_details", "list_tables", "list_file_formats"])

    if has_tabular:
        selected.append("invoke_tabular_agent")
    if has_databases:
        selected.append("invoke_database_agent")
    if has_documents:
        selected.extend(["invoke_document_agent", "invoke_document_processor"])

    if has_tabular and _CSV_REQUEST_RE.search(objective or ""):
        selected.append("generate_csv")
    if (entries or has_databases) and _REPORT_REQUEST_RE.search(objective or ""):
        selected.append("generate_report")

    selected.append("ask_user")
    return selected


def all_tool_names() -> list[str]:
    return list(CORE_TOOLS)


def tools_for_capabilities(capability_names) -> list[str]:
    return []


def capability_catalog_text() -> str:
    return ""
