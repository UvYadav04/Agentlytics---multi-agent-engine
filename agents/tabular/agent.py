import json
import os
import re
import time
from datetime import datetime, timezone

from autogen_agentchat.agents import AssistantAgent
from autogen_core import CancellationToken

from agents.events import make_tool_event_translator
from agents.final_answer import split_follow_up_questions
from agents.logger import get_agent_logger, log_event
from agents.tabular.config import get_model_config, get_system_message
from agents.thread_context import thread_context_brief
from agents.timing import ToolCallTimer
from llm_provider import LLMProvider, get_settings
from llm_provider.events import bind_event_callback
from sandbox.path_resolver import InvalidArtifactIdError, get_parquet_path
from tools.orchestrator.models import InvestigationCancelled, TabularFindings
from tools.tabular.tabular_tools import TabularTools

try:
    from monitoring.wrappers.agents import trace_agent
except Exception:
    def trace_agent(*args, **kwargs):
        return lambda fn: fn


_VIZ_REQUEST_RE = re.compile(
    r"\b(?:chart|plot|graph|visuali[sz]e|visuali[sz]ation|diagram|histogram|pie|heatmap|scatter|box\s*plot|timeline|distribution|bar|line|dashboard)\b",
    re.IGNORECASE,
)
_DASHBOARD_REQUEST_RE = re.compile(r"\bdashboard\b", re.IGNORECASE)


_PROMPT_SAMPLE_CELL_MAX_CHARS = 36


def _compact_prompt_sample_rows(rows: list, max_rows: int) -> list[dict]:
    """Trim sample rows for the LLM prompt so multi-table workbooks stay concise."""
    out = []
    for row in (rows or [])[:max_rows]:
        if not isinstance(row, dict):
            continue
        compacted = {}
        for k, v in row.items():
            if isinstance(v, str) and len(v) > _PROMPT_SAMPLE_CELL_MAX_CHARS:
                compacted[k] = v[: _PROMPT_SAMPLE_CELL_MAX_CHARS - 3].rstrip() + "..."
            else:
                compacted[k] = v
        out.append(compacted)
    return out


def _format_assigned_files_brief(allowed_files: list[dict]) -> list[dict]:
    """Deduplicate identical schemas/sample rows and redundant table_name for prompt compactness."""
    seen_schemas: dict[tuple, str] = {}
    multi_file = len(allowed_files) > 2
    brief: list[dict] = []
    for entry in allowed_files:
        fid = entry.get("file_id", "")
        tname = entry.get("table_name")
        cols = entry.get("columns") or {}
        schema_key = tuple(cols.items()) if isinstance(cols, dict) else ()

        item: dict = {"file_id": fid}
        if tname and tname != fid:
            item["table_name"] = tname
        if entry.get("filename") is not None:
            item["filename"] = entry["filename"]
        if entry.get("row_count") is not None:
            item["row_count"] = entry["row_count"]

        if schema_key and schema_key in seen_schemas:
            item["same_columns_as"] = seen_schemas[schema_key]
        else:
            if schema_key:
                seen_schemas[schema_key] = fid
            item["columns"] = cols
            max_samples = 1 if multi_file else 2
            item["sample_rows"] = _compact_prompt_sample_rows(entry.get("sample_rows") or [], max_samples)
        brief.append(item)
    return brief


class TabularAgent:
    def __init__(
        self, assigned_files: list, storage=None, workspace_id: str = "default",
        chat_id: str = "default", sandbox_manager=None, direct_route: bool = False,
        reports_dir: str = "data/reports", chart_capacity_checker=None,
        visualization_service=None, table_service=None, file_service=None,
        dashboard_service=None,
        **kwargs,
    ):
        self.logger = get_agent_logger("tabular_agent")
        self.direct_route = direct_route

        self.tools = TabularTools(
            assigned_files, storage=storage, workspace_id=workspace_id,
            chat_id=chat_id, sandbox_manager=sandbox_manager,
            reports_dir=reports_dir, chart_capacity_checker=chart_capacity_checker,
            visualization_service=visualization_service, table_service=table_service,
            file_service=file_service,
            dashboard_service=dashboard_service,
        )
        model_config = get_model_config()
        fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
        self.model_client = LLMProvider(
            model_config["provider"], fallback_provider=fallback_provider,
        ).get_client(model_config["model"])

        self.agent = self._build_agent()
        self.last_transform_script: str | None = None
        self.last_transform_file_ids: list = []
        self._translate_event = make_tool_event_translator(
            self._FRIENDLY_TOOL_NAMES,
            context_provider=self._event_context,
        )

    def _event_context(self) -> dict:
        assigned = getattr(self.tools, "assigned_files", None) or {}
        files = {
            fid: ref.filename
            for fid, ref in assigned.items()
            if getattr(ref, "filename", None)
        }
        return {"files": files}

    def _select_tools(self, objective: str = "") -> list:
        selected = [self.tools.run_python]
        if _VIZ_REQUEST_RE.search(objective or ""):
            selected.append(self.tools.create_visualizations)
        if _DASHBOARD_REQUEST_RE.search(objective or ""):
            selected.append(self.tools.build_live_dashboard)
        selected.append(self.tools.ask_user)
        return selected

    def _build_agent(self, objective: str = "") -> AssistantAgent:
        return AssistantAgent(
            name="tabular_agent",
            model_client=self.model_client,
            tools=self._select_tools(objective=objective),
            system_message=get_system_message(self.direct_route),
            reflect_on_tool_use=False,
            max_tool_iterations=6,
        )

    @trace_agent(name="tabular_agent_run", component="agent.tabular")
    async def run(
        self, objective: str, constraints: dict = None, on_event=None, thread_context: dict = None,
        cancel_check=None, ask_user=None,
    ) -> TabularFindings:
        self.last_transform_script = None
        self.last_transform_file_ids = []
        self.tools.saved_artifacts = {}
        self.tools.charts_created = []
        self.tools.dashboard_bundles_created = []
        self.tools.ask_user_callback = ask_user
        self.tools.run_python_count = 0
        self.tools.last_run_python_error = None
        self.tools.last_run_python_stdout = None

        self.agent = self._build_agent(objective=objective)

        constraints = constraints or {}
        allowed_files = _format_assigned_files_brief(self.tools.list_allowed_files())
        today_utc = datetime.now(timezone.utc).date().isoformat()
        task_parts = [
            f"Today: {today_utc} (UTC)",
            f"Objective: {objective}",
            f"Assigned files: {json.dumps(allowed_files, separators=(',', ':'))}",
        ]
        if constraints:
            task_parts.append(f"Constraints: {constraints}")
        brief = thread_context_brief(thread_context, agent="tabular")
        if brief:
            task_parts.append(brief)
        task = "\n".join(task_parts)
        self.logger.info("objective sent to agent: %s", task)

        run_start = time.perf_counter()
        tool_timer = ToolCallTimer(self.logger)
        transcript = []
        final_text = ""
        stream = self.agent.run_stream(task=task)
        with bind_event_callback(on_event):
            try:
                async for event in stream:
                    if not hasattr(event, "messages"):
                        if type(event).__name__ == "ToolCallRequestEvent":
                            if any(getattr(c, "name", None) == "run_python" for c in getattr(event, "content", [])) and self.tools.run_python_count >= self.tools.max_run_python_calls + 1:
                                self.logger.warning(
                                    "tabular agent attempted run_python well beyond limit (%d/%d), stopping stream",
                                    self.tools.run_python_count, self.tools.max_run_python_calls,
                                )
                                await stream.aclose()
                                break

                        log_event(self.logger, event)
                        tool_timer.record(event)
                        self._capture_run_python_call(event)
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

        self.logger.info("tabular agent run took %.3fs", time.perf_counter() - run_start)
        real_refs = self._real_refs(self._extract_refs(transcript, "file_id"))
        chart_locations = [entry["location"] for entry in self.tools.charts_created]
        summary, follow_up_questions = split_follow_up_questions(final_text)
        if not summary and self.tools.charts_created:
            chart_titles = [c.get("title") for c in self.tools.charts_created if c.get("title")]
            summary = f"Generated {len(self.tools.charts_created)} chart(s): {', '.join(chart_titles)}."
        elif not summary and self.tools.saved_artifacts:
            stdout_note = f"\n\nComputed output:\n{self.tools.last_run_python_stdout[:3000]}" if self.tools.last_run_python_stdout else ""
            summary = f"Computed and saved data table(s): {', '.join(self.tools.saved_artifacts.keys())}.{stdout_note}"
        elif not summary and self.tools.last_run_python_stdout:
            summary = f"Computed output from tabular script:\n{self.tools.last_run_python_stdout[:4000]}"
        files_used = list(self.last_transform_file_ids or self.tools.last_transform_file_ids or [])
        return TabularFindings(
            summary=summary,
            artifact_refs=real_refs + chart_locations,
            artifact_metadata=self._artifact_metadata(real_refs),
            charts=list(self.tools.charts_created),
            follow_up_questions=follow_up_questions,
            dashboard_bundles=list(self.tools.dashboard_bundles_created),
            files_used=files_used,
        )

    def _artifact_metadata(self, real_refs: list) -> dict:
        metadata = {}
        for file_id in real_refs:
            entry = self.tools.saved_artifacts.get(file_id)
            if entry is None:
                continue
            metadata[file_id] = {
                "row_count": entry.get("row_count"),
                "columns": entry.get("columns"),
                "dtypes": entry.get("dtypes"),
                "column_kinds": entry.get("column_kinds"),
                "preview": entry.get("preview"),
            }
        return metadata

    def _real_refs(self, candidates: list) -> list:
        return [ref for ref in candidates if self._artifact_exists(ref)]

    def _artifact_exists(self, file_id: str) -> bool:
        root_dir = getattr(self.tools, "root_dir", None)
        if not root_dir:
            return False
        try:
            path = get_parquet_path(root_dir, self.tools.workspace_id, file_id)
        except InvalidArtifactIdError:
            return False
        return os.path.isfile(path)

    def _capture_run_python_call(self, event) -> None:
        if type(event).__name__ != "ToolCallRequestEvent":
            return
        for call in event.content:
            if call.name != "run_python":
                continue
            try:
                args = json.loads(call.arguments)
            except (json.JSONDecodeError, TypeError):
                continue
            code = args.get("code")
            if code:
                self.last_transform_script = code
                raw_fids = args.get("file_ids") or []
                if isinstance(raw_fids, str):
                    try:
                        parsed_fids = json.loads(raw_fids)
                        raw_fids = parsed_fids if isinstance(parsed_fids, list) else [raw_fids]
                    except Exception:
                        raw_fids = [raw_fids]
                self.last_transform_file_ids = raw_fids

    @staticmethod
    def _transcript_line(event) -> str:
        event_type = type(event).__name__
        if event_type == "ToolCallRequestEvent":
            return "\n".join(f"CALL {call.name}({call.arguments})" for call in event.content)
        if event_type == "ToolCallExecutionEvent":
            return "\n".join(f"RESULT {res.name} -> {res.content}" for res in event.content)
        return ""

    _FRIENDLY_TOOL_NAMES = {
        "list_allowed_files": "Listing files",
        "run_python": "Analyzing data",
        "propose_visualization": "Configuring visualization",
        "create_visualizations": "Generating visualizations",
        "build_live_dashboard": "Building a live dashboard",
        "ask_user": "Asking you a question",
    }

    _translate_event = staticmethod(make_tool_event_translator(_FRIENDLY_TOOL_NAMES))

    @staticmethod
    def _extract_refs(transcript: list, key: str) -> list:
        text = "\n".join(transcript)
        pattern = rf"['\"]{re.escape(key)}['\"]\s*:\s*['\"]([^'\"]+)['\"]"
        refs = []
        for match in re.findall(pattern, text):
            if match and match not in refs:
                refs.append(match)
        return refs
