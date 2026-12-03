import re
import time
from datetime import datetime, timezone
from typing import Optional

from autogen_agentchat.agents import AssistantAgent

from agents.events import make_tool_event_translator
from agents.final_answer import split_follow_up_questions
from agents.json.config import get_model_config, get_system_message
from agents.logger import get_agent_logger, log_event
from agents.thread_context import thread_context_brief
from agents.timing import ToolCallTimer
from llm_provider import LLMProvider, get_settings
from llm_provider.events import bind_event_callback
from tools.json.json_tools import JsonTools
from tools.orchestrator.models import InvestigationCancelled, JsonFindings

try:
    from monitoring.wrappers.agents import trace_agent
except Exception:
    def trace_agent(*args, **kwargs):
        return lambda fn: fn

_VIZ_REQUEST_RE = re.compile(
    r"\b(?:chart|plot|graph|visuali[sz]e|visuali[sz]ation|diagram|histogram|pie|heatmap|scatter|box\s*plot|timeline|bar\s+chart|line\s+chart)\b",
    re.IGNORECASE,
)


class JsonAgent:
    """Specialized agent for querying nested and large JSON files via jsonflux + gpt-oss-120b."""

    def __init__(
        self,
        assigned_files: list,
        storage=None,
        workspace_id: str = "default",
        chat_id: str = "default",
        direct_route: bool = False,
        reports_dir: str = "data/reports",
        visualization_service=None,
        table_service=None,
        file_service=None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs,
    ):
        self.logger = get_agent_logger("json_agent")
        self.direct_route = direct_route
        self.tools = JsonTools(
            assigned_files=assigned_files,
            storage=storage,
            workspace_id=workspace_id,
            chat_id=chat_id,
            reports_dir=reports_dir,
            visualization_service=visualization_service,
            table_service=table_service,
            file_service=file_service,
        )

        model_config = get_model_config()
        target_provider = provider or model_config["provider"]
        target_model = model or model_config["model"]
        fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
        self.model_client = LLMProvider(
            target_provider,
            fallback_provider=fallback_provider,
        ).get_client(target_model)

        self.agent = self._build_agent()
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
        selected = [self.tools.query_json, self.tools.inspect_json_schema]
        if _VIZ_REQUEST_RE.search(objective or ""):
            selected.extend([self.tools.propose_visualization, self.tools.create_visualization])
        selected.append(self.tools.ask_user)
        return selected

    def _build_agent(self, objective: str = "") -> AssistantAgent:
        return AssistantAgent(
            name="json_agent",
            model_client=self.model_client,
            tools=self._select_tools(objective=objective),
            system_message=get_system_message(self.direct_route),
            reflect_on_tool_use=False,
            max_tool_iterations=6,
        )

    @trace_agent(name="json_agent_run", component="agent.json")
    async def run(
        self,
        objective: str,
        constraints: Optional[dict] = None,
        on_event=None,
        thread_context: Optional[dict] = None,
        cancel_check=None,
        ask_user=None,
    ) -> JsonFindings:
        self.tools.query_history = []
        self.tools.last_query_rows = []
        self.tools.last_query_columns = []
        self.tools.saved_artifacts = {}
        self.tools.charts_proposed = []
        self.tools.query_count = 0
        self.tools.on_event = on_event
        self.tools.ask_user_callback = ask_user

        self.agent = self._build_agent(objective=objective)
        constraints = constraints or {}

        schema_context = self.tools.get_schema_context()
        today_utc = datetime.now(timezone.utc).date().isoformat()
        task_parts = [
            f"Today: {today_utc} (UTC)",
            f"Objective: {objective}",
            schema_context,
        ]
        if constraints:
            task_parts.append(f"Constraints: {constraints}")
        brief = thread_context_brief(thread_context, agent="json")
        if brief:
            task_parts.append(brief)
        task = "\n\n".join(task_parts)
        self.logger.info("objective sent to json agent: %s", objective)

        run_start = time.perf_counter()
        tool_timer = ToolCallTimer(self.logger)
        final_text = ""

        try:
            stream = self.agent.run_stream(task=task)
            with bind_event_callback(on_event):
                try:
                    async for event in stream:
                        if not hasattr(event, "messages"):
                            log_event(self.logger, event)
                            tool_timer.record(event)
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
        finally:
            self.tools.close()

        self.logger.info("json agent run took %.3fs", time.perf_counter() - run_start)

        summary, follow_up_questions = split_follow_up_questions(final_text)
        if not summary and self.tools.query_history:
            ok_runs = [q for q in self.tools.query_history if q.get("success")]
            summary = (
                f"Executed {len(ok_runs)} JSON query(s) returning "
                f"{sum(int(q.get('row_count') or 0) for q in ok_runs)} row(s)."
            )
        if not self.direct_route:
            follow_up_questions = []

        artifact_refs = list(self.tools.saved_artifacts.keys())
        chart_locations = [c["location"] for c in self.tools.charts_proposed if c.get("location")]
        files_used = list(self.tools.assigned_files.keys())

        return JsonFindings(
            summary=summary,
            files_used=files_used,
            query_results=list(self.tools.query_history),
            artifact_refs=artifact_refs + chart_locations,
            artifact_metadata=dict(self.tools.saved_artifacts),
            charts=list(self.tools.charts_proposed),
            follow_up_questions=follow_up_questions,
        )

    _FRIENDLY_TOOL_NAMES = {
        "inspect_json_schema": "Inspecting JSON schema",
        "query_json": "Querying JSON data",
        "propose_visualization": "Configuring visualization",
        "create_visualization": "Generating visualization",
        "ask_user": "Asking you a question",
    }

    _translate_event = staticmethod(make_tool_event_translator(_FRIENDLY_TOOL_NAMES))
