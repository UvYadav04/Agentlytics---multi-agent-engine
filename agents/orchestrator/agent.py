import functools
import inspect
import time
import uuid
from datetime import datetime, timezone

from autogen_agentchat.agents import AssistantAgent
from autogen_core.model_context import UnboundedChatCompletionContext

from agents.events import make_tool_event_translator
from agents.final_answer import split_follow_up_questions
from agents.logger import get_agent_logger, log_event
from agents.orchestrator.capabilities import CORE_TOOLS, select_orchestrator_tools
from agents.orchestrator.config import SYSTEM_MESSAGE, get_model_config, get_system_message
from agents.thread_context import thread_context_brief
from agents.timing import ToolCallTimer
from llm_provider import LLMProvider, get_settings
from llm_provider.events import bind_event_callback
from shared.observability import get_meter, get_tracer
from tools.orchestrator.models import (
    FinalResultCollector, InvestigationCancelled, InvestigationState, OrchestratorResult,
)
from tools.orchestrator.orchestrator_tools import OrchestratorTools

try:
    from monitoring.wrappers.agents import trace_agent
    from monitoring.wrappers.base import trace_span
    from monitoring.sanitizer import safe_serialize
except Exception:
    from contextlib import nullcontext
    def trace_agent(*args, **kwargs):
        return lambda fn: fn
    def trace_span(*args, **kwargs):
        return nullcontext()
    def safe_serialize(x):
        return x

_AGENT_NAME = "orchestrator_agent"

_MAX_TOOL_ITERATIONS = 6

_tracer = get_tracer("analyzerEngine.orchestrator")
_meter = get_meter("analyzerEngine.orchestrator")
_tool_duration = _meter.create_histogram(
    "orchestrator.tool.duration_ms", unit="ms", description="Orchestrator tool call wall time, keyed by tool name",
)

_ERROR_STATUS = None


def _record_tool_result(m_span, result) -> str:
    if isinstance(result, dict) and (result.get("success") is False or result.get("error")):
        if m_span and hasattr(m_span, "set_output"):
            m_span.status = "error"
            m_span.error = {
                "type": "ToolExecutionError",
                "message": str(result.get("error") or "Tool execution failed"),
            }
        return "error"
    if hasattr(result, "error") and getattr(result, "error", None):
        if m_span and hasattr(m_span, "set_output"):
            m_span.status = "error"
            m_span.error = {
                "type": "AgentExecutionError",
                "message": str(getattr(result, "error")),
            }
        return "error"
    if m_span and hasattr(m_span, "set_output"):
        m_span.set_output("result", safe_serialize(result))
    return "ok"


def _record_tool_exception(m_span, span, exc: Exception) -> None:
    span.record_exception(exc)
    if _ERROR_STATUS is not None:
        span.set_status(_ERROR_STATUS)
    if m_span and hasattr(m_span, "set_output"):
        import traceback
        m_span.set_output("error", str(exc))
        m_span.status = "error"
        m_span.error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }


def _wrap_traced_tool(func):
    tool_name = getattr(func, "__name__", "tool")

    if inspect.iscoroutinefunction(func):
        @functools.wraps(func)
        async def wrapper(**kwargs):
            t0 = time.monotonic()
            outcome = "ok"
            with trace_span(
                name=tool_name,
                component=f"orchestrator.tool.{tool_name}",
                step_type="tool",
                inputs=safe_serialize(kwargs),
            ) as m_span:
                with _tracer.start_as_current_span(f"tool.{tool_name}") as span:
                    try:
                        result = await func(**kwargs)
                        outcome = _record_tool_result(m_span, result)
                        return result
                    except Exception as exc:
                        outcome = "error"
                        _record_tool_exception(m_span, span, exc)
                        raise
                    finally:
                        _tool_duration.record((time.monotonic() - t0) * 1000, {"tool": tool_name, "outcome": outcome})
    else:
        @functools.wraps(func)
        def wrapper(**kwargs):
            t0 = time.monotonic()
            outcome = "ok"
            with trace_span(
                name=tool_name,
                component=f"orchestrator.tool.{tool_name}",
                step_type="tool",
                inputs=safe_serialize(kwargs),
            ) as m_span:
                with _tracer.start_as_current_span(f"tool.{tool_name}") as span:
                    try:
                        result = func(**kwargs)
                        outcome = _record_tool_result(m_span, result)
                        return result
                    except Exception as exc:
                        outcome = "error"
                        _record_tool_exception(m_span, span, exc)
                        raise
                    finally:
                        _tool_duration.record((time.monotonic() - t0) * 1000, {"tool": tool_name, "outcome": outcome})

    return wrapper


class OrchestratorAgent:
    def __init__(
        self, catalog, vector_store=None, reranker=None, memory=None, storage=None,
        reports_dir: str = "data/reports", chat_id: str = "default", sandbox_manager=None,
        result_collector: FinalResultCollector = None, chart_capacity_checker=None, database_access=None,
        visualization_service=None, dashboard_service=None, table_service=None, file_service=None,
        **kwargs,
    ):
        self.logger = get_agent_logger("orchestrator_agent")
        model_config = get_model_config()
        fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
        client = LLMProvider(model_config["provider"], fallback_provider=fallback_provider).get_client(model_config["model"])

        self.tools = OrchestratorTools(
            catalog, state=None, vector_store=vector_store, reranker=reranker, memory=memory, storage=storage,
            reports_dir=reports_dir, chat_id=chat_id, sandbox_manager=sandbox_manager,
            result_collector=result_collector or FinalResultCollector(),
            chart_capacity_checker=chart_capacity_checker,
            visualization_service=visualization_service,
            dashboard_service=dashboard_service,
            table_service=table_service,
            file_service=file_service,
        )
        self.tools.database_access = database_access
        self.model_client = client

        self._wrapped_tools = {
            name: _wrap_traced_tool(getattr(self.tools, name))
            for name in CORE_TOOLS
        }
        self._translate_event = make_tool_event_translator(
            self._FRIENDLY_TOOL_NAMES,
            include_result_status=True,
            context_provider=self._event_context,
        )

    def _event_context(self) -> dict:
        catalog = getattr(self.tools, "catalog", None)
        entries = getattr(catalog, "entries", None) or []
        files = {e.file_id: e.filename for e in entries if getattr(e, "file_id", None) and getattr(e, "filename", None)}
        conns = {
            c["connection_id"]: c.get("name") or c.get("database") or c["connection_id"]
            for c in (getattr(self.tools, "database_connections", None) or [])
            if isinstance(c, dict) and c.get("connection_id")
        }
        return {"files": files, "connections": conns}

    @staticmethod
    def _format_uploaded(uploaded_at) -> str:
        if uploaded_at is None:
            return ""
        if isinstance(uploaded_at, datetime):
            return uploaded_at.date().isoformat()
        raw = str(uploaded_at).strip()
        return raw[:10] if len(raw) >= 10 else raw

    @trace_agent(name="orchestrator_agent_run", component="agent.orchestrator")
    async def run(
        self,
        objective: str,
        workspace_id: str = "default",
        constraints: dict = None,
        thread_context: dict = None,
        on_event=None,
        cancel_check=None,
        ask_user=None,
        database_connections: list = None,
        mentioned_file_ids: list = None,
        on_agent_complete=None,
    ) -> OrchestratorResult:
        constraints = constraints or {}
        self.tools.workspace_id = workspace_id
        self.tools.state = InvestigationState(
            session_id=uuid.uuid4().hex[:12],
            objective=objective,
            constraints=constraints,
        )
        self.tools.on_event = on_event
        self.tools.cancel_check = cancel_check
        self.tools.ask_user_callback = ask_user
        self.tools.database_connections = database_connections or []
        self.tools.thread_context = thread_context
        self.tools.on_agent_complete = on_agent_complete

        tool_names = select_orchestrator_tools(
            self.tools.catalog,
            database_connections=database_connections,
            objective=objective,
        )

        task_parts = [f"Objective: {objective}"]
        if mentioned_file_ids:
            task_parts.append(f"Mentioned files: {mentioned_file_ids}")
        if "list_files" in tool_names:
            task_parts.append(f"Workspace: {workspace_id}")
        if constraints:
            task_parts.append(f"Constraints: {constraints}")
        thread_brief = thread_context_brief(thread_context)
        if thread_brief:
            task_parts.append(thread_brief)
        task_parts.append(self._context_brief())
        task = "\n\n".join(task_parts)
        self.logger.info("objective sent to agent: %s", task)

        run_start = time.perf_counter()
        tool_timer = ToolCallTimer(self.logger)
        final_text = ""

        self.logger.info(
            "orchestrator run: exposing %d tools (%s)",
            len(tool_names), ", ".join(tool_names),
        )

        agent = AssistantAgent(
            name=_AGENT_NAME,
            model_client=self.model_client,
            tools=[self._wrapped_tools[name] for name in tool_names],
            model_context=UnboundedChatCompletionContext(),
            system_message=get_system_message(tool_names),
            reflect_on_tool_use=False,
            max_tool_iterations=_MAX_TOOL_ITERATIONS,
        )

        with _tracer.start_as_current_span(
            "orchestrator.planner_loop", attributes={"objective.chars": len(objective)},
        ) as planner_span, bind_event_callback(on_event):
            try:
                stream = agent.run_stream(task=task)
                try:
                    async for event in stream:
                        if not hasattr(event, "messages"):
                            log_event(self.logger, event)
                            tool_timer.record(event)
                            if type(event).__name__ == "TextMessage" and getattr(event, "source", None) == _AGENT_NAME:
                                final_text = event.content
                            if on_event is not None:
                                for translated in self._translate_event(event):
                                    await on_event(translated)

                        if cancel_check is not None and await cancel_check():
                            await stream.aclose()
                            if on_event is not None:
                                await on_event({"type": "cancelled", "message": "Investigation cancelled."})
                            raise InvestigationCancelled(self.tools.state)
                finally:
                    aclose = getattr(stream, "aclose", None)
                    if aclose is not None:
                        try:
                            await aclose()
                        except Exception:
                            pass
            except Exception as exc:
                if not isinstance(exc, InvestigationCancelled):
                    planner_span.record_exception(exc)
                    if _ERROR_STATUS is not None:
                        planner_span.set_status(_ERROR_STATUS)
                raise

        self.logger.info("orchestrator agent run took %.3fs", time.perf_counter() - run_start)
        collector = self.tools.result_collector
        answer, follow_up_questions = split_follow_up_questions(final_text)
        return OrchestratorResult(
            final_answer=answer,
            chart_paths=collector.chart_paths,
            artifacts=collector.artifacts,
            files_used=collector.files_used,
            open_questions=self.tools.state.open_questions,
            follow_up_questions=follow_up_questions,
        )

    def _context_brief(self, max_files: int = 15, max_columns: int = 12) -> str:
        now = datetime.now(timezone.utc)
        lines = [f"Today: {now.date().isoformat()} ({now.strftime('%A')}), UTC."]

        user_info = [
            str(fact).strip()
            for fact in (self.tools.memory.recall_all() or [])
            if str(fact).strip() and str(fact).strip().lower() not in {"none", "none.", "n/a", "na", "null", "-"}
        ]
        if user_info:
            lines.append("User preferences:")
            lines.extend(f"- {fact}" for fact in user_info[-15:])

        entries = self.tools.catalog.browsable()
        if entries:
            parent_ids = {e.file_id for e in entries if e.file_type != "table"}
            tables_by_parent: dict[str, list] = {}
            top_level: list = []
            for e in entries:
                pid = self.tools.catalog.source_parent_id(e) if hasattr(self.tools.catalog, "source_parent_id") else None
                if pid and pid in parent_ids:
                    tables_by_parent.setdefault(pid, []).append(e)
                else:
                    top_level.append(e)

            shown = top_level[:max_files]
            lines.append(f"Workspace files ({len(top_level)} total):")
            for e in shown:
                child_tables = tables_by_parent.get(e.file_id, [])
                parts = [f"id={e.file_id}", f"type={e.file_type}"]
                uploaded = self._format_uploaded(getattr(e, "uploaded_at", None))
                if uploaded:
                    parts.append(f"uploaded={uploaded}")
                if e.file_type in ("pdf", "txt"):
                    if e.page_count is not None:
                        parts.append(f"pages={e.page_count}")
                    if child_tables:
                        parts.append(f"tables={len(child_tables)}")
                        total_table_rows = sum(t.row_count for t in child_tables if t.row_count is not None)
                        if total_table_rows:
                            parts.append(f"rows={total_table_rows}")
                else:
                    if child_tables:
                        parts.append(f"tables={len(child_tables)}")
                    total_rows = e.row_count
                    if total_rows is None and child_tables:
                        total_rows = sum(t.row_count for t in child_tables if t.row_count is not None) or None
                    if total_rows is not None:
                        parts.append(f"rows={total_rows}")

                detail = f"- {e.filename} [{', '.join(parts)}]"

                merged_cols: list[str] = []
                if e.columns and e.file_type not in ("pdf", "txt"):
                    merged_cols = list(e.columns)
                elif child_tables:
                    seen_cols: set[str] = set()
                    for t in child_tables:
                        for c in t.columns or ():
                            if c not in seen_cols:
                                seen_cols.add(c)
                                merged_cols.append(c)

                if merged_cols:
                    cols = merged_cols[:max_columns]
                    col_str = ", ".join(cols)
                    if len(merged_cols) > max_columns:
                        col_str += f", ... (+{len(merged_cols) - max_columns} more)"
                    detail += f" cols: {col_str}"
                lines.append(detail)
            if len(top_level) > max_files:
                lines.append(
                    f"... (+{len(top_level) - max_files} more; call list_files/search_files if needed)"
                )

        connections = self.tools.database_connections or []
        if connections:
            lines.append("DB connections (use invoke_database_agent for all DB queries & live dashboards):")
            for c in connections:
                objects = c.get("objects") or []
                shown = ", ".join(objects[:10])
                if len(objects) > 10:
                    shown += f", ... (+{len(objects) - 10} more)"
                lines.append(
                    f"- {c['name']} [connection_id={c['connection_id']}, type={c['db_type']}, "
                    f"database={c.get('database') or 'multiple'}] tables: {shown or 'unknown'}"
                )

        return "\n".join(lines)

    _FRIENDLY_TOOL_NAMES = {
        "list_files": "Listing files",
        "search_files": "Searching files",
        "get_file_details": "Getting file metadata",
        "list_tables": "Listing tables",
        "list_file_formats": "Checking file types",
        # "generate_hypotheses": "Generating hypotheses",
        "invoke_tabular_agent": "Analyzing tabular data",
        "invoke_json_agent": "Analyzing JSON data",
        "invoke_database_agent": "Querying database",
        "invoke_document_agent": "Searching documents",
        "invoke_document_processor": "Reading full document",
        "generate_csv": "Exporting a CSV",
        "generate_report": "Writing a report",
        "generate_dashboard": "Building a real-time dashboard",
        "ask_user": "Asking you a question",
    }

    _translate_event = staticmethod(
        make_tool_event_translator(_FRIENDLY_TOOL_NAMES, include_result_status=True)
    )
