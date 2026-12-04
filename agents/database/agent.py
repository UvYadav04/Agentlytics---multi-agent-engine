import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional

from autogen_agentchat.agents import AssistantAgent
from autogen_core import CancellationToken

from agents.database.config import get_model_config, get_system_message
from agents.events import make_tool_event_translator
from agents.final_answer import split_follow_up_questions
from agents.logger import get_agent_logger, log_event
from agents.thread_context import thread_context_brief
from agents.timing import ToolCallTimer
from llm_provider import LLMProvider, get_settings
from llm_provider.events import bind_event_callback
from tools.database.connection_manager import ConnectionManager
from tools.database.database_tools import DatabaseTools, match_connection_entry
from tools.orchestrator.models import DatabaseFindings, InvestigationCancelled

try:
    from monitoring.wrappers.agents import trace_agent
except Exception:
    def trace_agent(*args, **kwargs):
        return lambda fn: fn


_VIZ_REQUEST_RE = re.compile(
    r"\b(?:chart|plot|graph|visuali[sz]e|visuali[sz]ation|diagram|histogram|pie|heatmap|scatter|timeline|bar\s+chart|line\s+chart|dashboard)\b",
    re.IGNORECASE,
)
_DASHBOARD_REQUEST_RE = re.compile(r"\bdashboard\b", re.IGNORECASE)


_TYPE_ALIASES = (
    ("timestamp", "date"),
    ("datetime", "date"),
    ("date", "date"),
    ("character varying", "str"),
    ("varchar", "str"),
    ("text", "str"),
    ("string", "str"),
    ("uuid", "str"),
    ("bigint", "int"),
    ("smallint", "int"),
    ("integer", "int"),
    ("int", "int"),
    ("double", "float"),
    ("numeric", "float"),
    ("decimal", "float"),
    ("float", "float"),
    ("real", "float"),
    ("number", "float"),
    ("boolean", "bool"),
    ("bool", "bool"),
    ("json", "json"),
    ("object", "json"),
    ("array", "arr"),
)


def _short_type(raw_type: Any) -> str:
    t = str(raw_type or "str").strip().lower()
    for prefix, short in _TYPE_ALIASES:
        if t.startswith(prefix) or prefix in t:
            return short
    return t[:10]


def format_compact_schema(schema: dict | None, row_counts: dict | None = None) -> str:
    """Format {table: {col: type}} as compact `table(col:type,...)` or `table[~N rows](col:type,...)` lines."""
    if not schema:
        return ""
    counts = row_counts or {}
    lines = []
    for table_name, fields in schema.items():
        rc = counts.get(table_name)
        count_tag = f"[~{rc} rows]" if rc is not None else ""
        if isinstance(fields, dict) and fields:
            cols = ",".join(f"{col}:{_short_type(ftype)}" for col, ftype in fields.items())
            lines.append(f"{table_name}{count_tag}({cols})")
        else:
            lines.append(f"{table_name}{count_tag}()")
    return "\n".join(lines)


class DatabaseAgent:
    def __init__(
        self,
        connection_manager: ConnectionManager,
        available_connections: Optional[list[dict]] = None,
        visualization_service=None,
        dashboard_service=None,
        workspace_id: str = "default",
        reports_dir: str = "data/reports",
        direct_route: bool = False,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs,
    ):
        self.logger = get_agent_logger("database_agent")
        self.connection_manager = connection_manager
        self.direct_route = direct_route
        self.tools = DatabaseTools(
            connection_manager=connection_manager,
            available_connections=available_connections or [],
            visualization_service=visualization_service,
            dashboard_service=dashboard_service,
            workspace_id=workspace_id,
            reports_dir=reports_dir,
        )

        model_config = get_model_config()
        target_provider = provider or model_config.get("provider")
        target_model = model or model_config.get("model")
        configured_fallback = get_settings().get("FALLBACK_LLM_PROVIDER")
        fallback_provider = configured_fallback or None
        self.model_client = LLMProvider(
            target_provider, fallback_provider=fallback_provider,
        ).get_client(target_model)

        self.agent = self._build_agent()
        self._translate_event = make_tool_event_translator(
            self._FRIENDLY_TOOL_NAMES,
            context_provider=self._event_context,
        )

    def _event_context(self) -> dict:
        conns = {
            c["connection_id"]: c.get("name") or c.get("database") or c["connection_id"]
            for c in (getattr(self.tools, "available_connections", None) or [])
            if isinstance(c, dict) and c.get("connection_id")
        }
        return {"connections": conns}

    def _select_tools(self, connection_id: Optional[str] = None, objective: str = "") -> list:
        selected = []
        if not connection_id:
            selected.append(self.tools.list_available_connections)
        selected.extend([self.tools.inspect_schema, self.tools.execute_query])
        if _VIZ_REQUEST_RE.search(objective or ""):
            selected.extend([self.tools.propose_visualization, self.tools.create_visualization])
        if _DASHBOARD_REQUEST_RE.search(objective or ""):
            selected.append(self.tools.build_live_dashboard)
        selected.append(self.tools.ask_user)
        return selected

    def _build_agent(
        self,
        connection_id: Optional[str] = None,
        objective: str = "",
        db_type: Optional[str] = None,
    ) -> AssistantAgent:
        return AssistantAgent(
            name="database_agent",
            model_client=self.model_client,
            tools=self._select_tools(connection_id=connection_id, objective=objective),
            system_message=get_system_message(self.direct_route, db_type=db_type),
            reflect_on_tool_use=False,
            max_tool_iterations=6,
        )

    @trace_agent(name="database_agent_run", component="agent.database")
    async def run(
        self,
        objective: str,
        connection_id: Optional[str] = None,
        constraints: Optional[dict] = None,
        on_event=None,
        thread_context: Optional[dict] = None,
        cancel_check=None,
        ask_user=None,
    ) -> DatabaseFindings:
        self.tools.charts_proposed = []
        self.tools.dashboards_created = []
        self.tools.query_history = []
        self.tools.execute_query_count = 0
        self.tools.consecutive_connection_errors = 0
        self.tools.on_event = on_event
        self.tools.ask_user_callback = ask_user

        constraints = constraints or {}
        conn_info = match_connection_entry(self.tools.available_connections, connection_id)
        if connection_id and self.tools.available_connections and conn_info is None:
            available_ids = [c.get("connection_id") for c in self.tools.available_connections]
            raise ValueError(
                f"connection_id '{connection_id}' not found. Exact connection_id required; "
                f"available: {available_ids}"
            )
        if conn_info is not None:
            connection_id = conn_info.get("connection_id") or connection_id

        target_db_type = conn_info.get("db_type") if conn_info else None
        if not target_db_type and len(self.tools.available_connections) == 1:
            target_db_type = self.tools.available_connections[0].get("db_type")

        self.agent = self._build_agent(
            connection_id=connection_id, objective=objective, db_type=target_db_type,
        )

        now_utc = datetime.now(timezone.utc)
        task_lines = [
            f"Date: {now_utc.strftime('%Y-%m-%d')} UTC",
            f"Objective: {objective}",
        ]
        if connection_id:
            task_lines.append(f"Target connection_id: {connection_id}")
            if conn_info:
                task_lines.append(f"Database: {conn_info.get('name')} ({conn_info.get('db_type')})")
                schema = conn_info.get("schema")
                if schema:
                    task_lines.append(f"Schema:\n{format_compact_schema(schema, conn_info.get('row_counts'))}")
                elif conn_info.get("objects"):
                    task_lines.append(f"Tables/collections: {', '.join(conn_info['objects'][:30])}")
        else:
            connections = self.tools.list_available_connections()
            compact_conns = [
                {
                    "connection_id": c.get("connection_id"),
                    "name": c.get("name"),
                    "db_type": c.get("db_type"),
                    "database": c.get("database"),
                }
                for c in connections
            ]
            task_lines.append(f"Connections: {json.dumps(compact_conns, separators=(',', ':'))}")
            for c in connections:
                c_schema = c.get("schema")
                if c_schema:
                    task_lines.append(
                        f"Schema[{c.get('connection_id')}]:\n{format_compact_schema(c_schema, c.get('row_counts'))}"
                    )

        if constraints:
            task_lines.append(f"Constraints: {constraints}")
        brief = thread_context_brief(thread_context, agent="database")
        if brief:
            task_lines.append(brief)

        task = "\n".join(task_lines)
        self.logger.info("objective sent to database agent: %s", task)

        run_start = time.perf_counter()
        tool_timer = ToolCallTimer(self.logger)
        transcript = []
        final_text = ""
        stream = self.agent.run_stream(task=task)

        with bind_event_callback(on_event):
            try:
                async for event in stream:
                    if not hasattr(event, "messages"):
                        log_event(self.logger, event)
                        tool_timer.record(event)
                        line = self._transcript_line(event)
                        if line:
                            transcript.append(line)
                        if type(event).__name__ == "TextMessage" and event.source == self.agent.name:
                            final_text = event.content
                        if on_event is not None:
                            for translated in self._translate_event(event):
                                await on_event(translated)

                    if cancel_check is not None and await cancel_check():
                        await stream.aclose()
                        if on_event is not None:
                            await on_event({"type": "cancelled", "message": "Investigation cancelled."})
                        raise InvestigationCancelled()
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass

        self.logger.info("database agent run took %.3fs", time.perf_counter() - run_start)

        summary, follow_up_questions = split_follow_up_questions(final_text)
        if not summary and self.tools.query_history:
            ok_runs = [q for q in self.tools.query_history if q.get("success")]
            summary = f"Executed {len(ok_runs)} database query(s) returning {sum(int(q.get('row_count') or 0) for q in ok_runs)} row(s)."
        if not self.direct_route:
            follow_up_questions = []
        db_type = conn_info.get("db_type", "unknown") if conn_info else "unknown"
        if not connection_id and self.tools.query_history:
            connection_id = self.tools.query_history[-1].get("connection_id", "")
            db_type = self.tools.query_history[-1].get("db_type", db_type)

        return DatabaseFindings(
            summary=summary,
            connection_id=connection_id or "",
            database_type=db_type,
            query_results=list(self.tools.query_history),
            charts=list(self.tools.charts_proposed),
            follow_up_questions=follow_up_questions,
            dashboards=list(self.tools.dashboards_created),
        )

    @staticmethod
    def _transcript_line(event) -> str:
        event_type = type(event).__name__
        if event_type == "ToolCallRequestEvent":
            return "\n".join(f"CALL {call.name}({call.arguments})" for call in event.content)
        if event_type == "ToolCallExecutionEvent":
            return "\n".join(f"RESULT {res.name} -> {res.content}" for res in event.content)
        return ""

    _FRIENDLY_TOOL_NAMES = {
        "list_available_connections": "Listing database connections",
        "inspect_schema": "Inspecting database schema",
        "execute_query": "Executing database query",
        "propose_visualization": "Configuring visualization",
        "create_visualization": "Generating visualization",
        "build_live_dashboard": "Building a live dashboard",
        "ask_user": "Asking you a question",
    }

    _translate_event = staticmethod(make_tool_event_translator(_FRIENDLY_TOOL_NAMES))

