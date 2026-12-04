import re
import time
from datetime import datetime, timezone

from autogen_agentchat.agents import AssistantAgent
from autogen_core import CancellationToken

from agents.document.config import get_model_config, get_system_message
from agents.events import make_tool_event_translator
from agents.final_answer import split_follow_up_questions
from agents.logger import get_agent_logger, log_event
from agents.thread_context import thread_context_brief
from agents.timing import ToolCallTimer
from llm_provider import LLMProvider, get_settings
from llm_provider.events import bind_event_callback
from tools.document.document_tools import DocumentTools
from tools.orchestrator.models import DocumentFindings, InvestigationCancelled
from vectordb.chroma_store import ChromaVectorStore
from vectordb.reranker import CrossEncoderReranker, DeepInfraReranker

try:
    from monitoring.wrappers.agents import trace_agent
except Exception:
    def trace_agent(*args, **kwargs):
        return lambda fn: fn


_TABLE_REQUEST_RE = re.compile(
    r"\b(?:table|tables|row|rows|column|columns|chart|figure|tabular|spreadsheet)\b",
    re.IGNORECASE,
)
_VERIFY_REQUEST_RE = re.compile(
    r"\b(?:verify|contradict|contradiction|inconsisten|fact[- ]?check|double[- ]?check)\b",
    re.IGNORECASE,
)


class DocumentAgent:
    def __init__(self, assigned_files: list, vector_store=None, reranker=None, direct_route: bool = False, file_service=None, **kwargs):
        self.logger = get_agent_logger("document_agent")
        self.direct_route = direct_route
        model_config = get_model_config()
        fallback_provider = get_settings().get("FALLBACK_LLM_PROVIDER") or None
        provider = LLMProvider(model_config["provider"], fallback_provider=fallback_provider)
        self.model_client = provider.get_client(model_config["model"])

        vector_store = vector_store or ChromaVectorStore()
        if reranker is None:
            settings = get_settings()
            if settings.get("DEEPINFRA_API_KEY"):
                try:
                    reranker = DeepInfraReranker()
                except Exception:
                    reranker = CrossEncoderReranker()
            else:
                reranker = CrossEncoderReranker()

        self.tools = DocumentTools(assigned_files, vector_store, reranker=reranker, llm_provider=provider, file_service=file_service)
        self.agent = self._build_agent()
        self._translate_event = make_tool_event_translator(
            self._FRIENDLY_TOOL_NAMES,
            context_provider=self._event_context,
        )

    def _event_context(self) -> dict:
        files: dict[str, str] = {}
        file_service = getattr(self.tools, "file_service", None)
        if file_service is not None:
            for fid in getattr(self.tools, "assigned_file_ids", None) or []:
                try:
                    entry = file_service.get_by_id(fid)
                except Exception:
                    entry = None
                if entry is not None and getattr(entry, "filename", None):
                    files[fid] = entry.filename
        return {"files": files}

    @staticmethod
    def _has_tables_in_brief(metadata_brief: str | None) -> bool:
        if not metadata_brief:
            return True
        for match in re.findall(r"table_count:\s*(\d+)", metadata_brief):
            if int(match) > 0:
                return True
        return False

    def _select_tools(
        self,
        objective: str = "",
        constraints: dict | None = None,
        metadata_brief: str | None = None,
    ) -> list:
        selected = [
            self.tools.search_documents,
            self.tools.get_chunk,
            self.tools.get_surrounding_chunks,
        ]
        if len(self.tools.assigned_file_ids) > 1:
            selected.extend([self.tools.search_within_file, self.tools.compare_documents])
        if not metadata_brief:
            selected.extend([self.tools.get_file_overview, self.tools.list_file_sections, self.tools.list_tables])
        if _TABLE_REQUEST_RE.search(objective or "") or self._has_tables_in_brief(metadata_brief):
            selected.extend([self.tools.search_tables, self.tools.get_table])
        regeneration = str((constraints or {}).get("regeneration") or "").lower()
        if _VERIFY_REQUEST_RE.search(objective or "") or "think harder" in regeneration:
            selected.extend([self.tools.verify_chunk_supports_claim, self.tools.search_for_contradictions])
        selected.append(self.tools.ask_user)
        return selected

    def _build_agent(
        self,
        objective: str = "",
        constraints: dict | None = None,
        metadata_brief: str | None = None,
    ) -> AssistantAgent:
        return AssistantAgent(
            name="document_agent",
            model_client=self.model_client,
            tools=self._select_tools(objective=objective, constraints=constraints, metadata_brief=metadata_brief),
            system_message=get_system_message(self.direct_route),
            reflect_on_tool_use=False,
            max_tool_iterations=4,
        )

    @trace_agent(name="document_agent_run", component="agent.document")
    async def run(
        self, objective: str, constraints: dict = None, on_event=None, metadata_brief: str = None,
        thread_context: dict = None, cancel_check=None, ask_user=None,
    ) -> DocumentFindings:

        self.tools.reset_run_cache()
        self.tools.ask_user_callback = ask_user

        constraints = constraints or {}
        self.agent = self._build_agent(
            objective=objective, constraints=constraints, metadata_brief=metadata_brief,
        )

        today_utc = datetime.now(timezone.utc).date().isoformat()
        task_parts = [
            f"Today: {today_utc} (UTC)",
            f"Objective: {objective}",
            f"Assigned file_ids: {self.tools.assigned_file_ids}",
        ]
        if constraints:
            task_parts.append(f"Constraints: {constraints}")
        brief = thread_context_brief(thread_context, agent="document")
        if brief:
            task_parts.append(brief)
        meta_sec = self._metadata_section(metadata_brief)
        if meta_sec:
            task_parts.append(meta_sec)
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

        self.logger.info("final reply: %s", final_text)
        self.logger.info("document agent run took %.3fs", time.perf_counter() - run_start)
        table_refs = self._extract_refs(transcript, "table_ref")
        chunk_refs = self._extract_refs(transcript, "chunk_id")
        summary, follow_up_questions = split_follow_up_questions(final_text)
        return DocumentFindings(
            summary=summary,
            artifact_refs=table_refs,
            source_refs=[ref for ref in chunk_refs if ref in summary],
            follow_up_questions=follow_up_questions,
            files_used=list(self.tools.used_file_ids),
        )

    @staticmethod
    def _metadata_section(metadata_brief: str | None) -> str:
        if not metadata_brief:
            return ""
        return (
            "Document metadata (already retrieved deterministically - do NOT call "
            "get_file_overview or list_file_sections/list_tables again just to re-learn this, "
            "use your first real tool call for the actual objective instead):\n"
            f"{metadata_brief}"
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
        "get_file_overview": "Reviewing file details",
        "expand_query": "Refining the search",
        "search_documents": "Searching documents",
        "search_within_file": "Searching within a file",
        "get_chunk": "Reading document content",
        "get_surrounding_chunks": "Reading surrounding context",
        "list_file_sections": "Listing document sections",
        "compare_documents": "Comparing documents",
        "search_for_contradictions": "Checking for contradictions",
        "verify_chunk_supports_claim": "Verifying a finding",
        "list_tables": "Listing tables",
        "search_tables": "Searching tables",
        "get_table": "Getting table metadata",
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
