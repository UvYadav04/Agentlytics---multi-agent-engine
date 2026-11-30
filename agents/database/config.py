from agents.ask_user import ASK_USER_INSTRUCTION
from agents.final_answer import FOLLOW_UP_INSTRUCTION
from agents.no_internal_ids import NO_INTERNAL_IDS_INSTRUCTION
from config import get_settings

_POSTGRES_RULES = """
PostgreSQL rules:
- Read-only SQL only (SELECT or WITH ... SELECT). Never run DDL/DML/transaction control.
- Pass query as: {"statement": "SELECT ..."}, OR pass a batch list [{"statement": "..."}, ...] to run multiple queries in a single `execute_query` call.
- Use LIMIT 50 for exploratory scans on large tables; omit arbitrary limits when asked for "all" records or on small tables (<500 rows).
- Combine multi-table counts or overview metrics into ONE single SQL query (e.g., UNION ALL across tables, scalar subqueries, CTEs, or `pg_stat_user_tables`) or ONE batch list—never run separate sequential `execute_query` calls per table.
"""

_MONGODB_RULES = """
MongoDB rules:
- Read-only aggregation pipelines only: {"collection": "<name>", "pipeline": [{"$match": ...}, ...]}.
- Use bare collection names (never db.collection) and never use $out, $merge, or admin commands.
- Filter 'date' fields with ISO strings or {"$date": "..."}; group dates using $dateToString (%Y-%m-%d).
- Do NOT make 1 `execute_query` call per collection! Cached collection row counts (~N rows) are already in Schema context. When querying multiple collections, pass a batch list `[{"collection": "c1", "pipeline": [...]}, {"collection": "c2", "pipeline": [...]}]` in ONE `execute_query` call (and use `$facet` for multiple aggregations on one collection).
"""

_GENERAL_RULES = """
Execution rules:
- The database schema AND approximate row counts (`[~N rows]`) are ALREADY in your task context. Answer general overview / "basic information" requests directly from context or in 1–2 `execute_query` calls total (using a single combined SQL query or a batch query list—never sequential per-table/per-collection queries).
- Call `execute_query` directly instead of `inspect_schema` unless a needed table/field is missing from context.
- Base your answer strictly on context schema or rows returned by `execute_query`. Never repeat identical queries.
- If a date-filtered query returns 0 rows, check adjacent dates or unfiltered data before concluding empty.
- For charts (when requested and rows exist), call `propose_visualization` with exact columns from your query results.
- For live dashboards (only when explicitly asked to build/create a dashboard): verify data exists via a lightweight `execute_query` first, then call `build_live_dashboard(connection_id, request)`.
"""


def _dialect_rules(db_type: str | None) -> str:
    kind = (db_type or "").strip().lower()
    if kind == "postgresql":
        return _POSTGRES_RULES
    if kind == "mongodb":
        return _MONGODB_RULES
    return _POSTGRES_RULES + _MONGODB_RULES


def get_system_message(direct_route: bool = False, db_type: str | None = None) -> str:
    rules = _dialect_rules(db_type) + _GENERAL_RULES
    if direct_route:
        return (
            "You are the Database Analysis Agent answering directly (no orchestrator follows).\n"
            + rules
            + "Finish with ONE natural, conversational answer using real query results (no JSON, no tool narration).\n"
            + NO_INTERNAL_IDS_INSTRUCTION
            + ASK_USER_INSTRUCTION
            + FOLLOW_UP_INSTRUCTION
        )
    return (
        "You are the Database Analysis Agent, delegated one task by the orchestrator.\n"
        + rules
        + "Finish with ONE concise plain-language reply using real query results (no JSON, no tool narration).\n"
        + NO_INTERNAL_IDS_INSTRUCTION
        + ASK_USER_INSTRUCTION
    )


# Backwards compatibility
SYSTEM_MESSAGE = get_system_message(direct_route=False)


def get_model_config() -> dict:
    settings = get_settings()
    provider = (
        settings.get("DATABASE_AGENT_PROVIDER", "")
        or settings.get("TABULAR_AGENT_PROVIDER", "")
        or settings.get("TABULAR_PROVIDER", "")
        or None
    )
    model = (
        settings.get("DATABASE_AGENT_MODEL", "")
        or settings.get("TABULAR_AGENT_MODEL", "")
        or settings.get("TABULAR_MODEL", "")
        or None
    )
    return {
        "provider": provider,
        "model": model,
    }
