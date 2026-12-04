from datetime import datetime, timezone
import re
from typing import Optional

from rapidfuzz import fuzz

from agents.database import DatabaseAgent
from agents.document import DocumentAgent
from agents.json import JsonAgent
from agents.tabular import TabularAgent
from agents.thread_context import (
    collapse_file_refs,
    database_findings_artifacts,
    format_database_executed,
    format_json_executed,
)
from shared.services import DashboardService, FileSystemService, TableArtifactService, VisualizationService
from tools.ask_user import AskUserMixin
from tools.coercion import CoercedFileIdList, ExactFileId, OptionalExactConnectionId
from tools.database.connection_manager import ConnectionManager
from tools.database.database_tools import match_connection_entry
from sandbox.path_resolver import InvalidArtifactIdError, get_parquet_path, validate_segment
# from tools.hypothesis.hypothesis_tools import HypothesisTools
# from tools.hypothesis.models import HypothesisResult
from tools.document.document_processor import DocumentProcessor
from tools.document.metadata import build_document_metadata_brief
from tools.json.models import FileRef as JsonFileRef
from tools.orchestrator.file_catalog import is_tabular_output_ref
from tools.orchestrator.memory import LongTermMemory
from tools.orchestrator.models import DatabaseFindings, FileRef, FinalResultCollector, InvestigationEvent
from tools.reporting.models import ChartSpec
from tools.reporting.reporting_tools import ReportingTools
from tools.tabular.models import FileRef as TabularFileRef
from vectordb.chroma_store import ChromaVectorStore
from vectordb.reranker import DeepInfraReranker


_VIZ_OBJECTIVE_RE = re.compile(
    r"\b(?:chart|plot|graph|visuali[sz]e|visuali[sz]ation|diagram|histogram|pie|heatmap|scatter|box\s*plot|timeline|bar\s+chart|line\s+chart)\b",
    re.IGNORECASE,
)


def _normalize_assigned_files(assigned_files: list) -> list:
    normalized = []
    for f in assigned_files:
        if isinstance(f, FileRef):
            normalized.append(f)
        elif isinstance(f, dict):
            normalized.append(FileRef(file_id=str(f.get('file_id', ''))))
        else:
            normalized.append(FileRef(file_id=str(f)))
    return normalized

def _looks_like_file_id(ref: str) -> bool:
    try:
        validate_segment(ref, "artifact_ref")
        return True
    except InvalidArtifactIdError:
        return False


class OrchestratorTools(AskUserMixin):
    def __init__(
        self, catalog, state, vector_store=None, reranker=None, memory=None, storage=None,
        reports_dir: str = "data/reports", chat_id: str = "default", sandbox_manager=None,
        result_collector: FinalResultCollector = None, chart_capacity_checker=None,
        visualization_service: Optional[VisualizationService] = None,
        dashboard_service: Optional[DashboardService] = None,
        table_service: Optional[TableArtifactService] = None,
        file_service: Optional[FileSystemService] = None,
        **kwargs,
    ):
        self.catalog = catalog
        self.state = state
        self.result_collector = result_collector or FinalResultCollector()
        self.storage = storage
        self.workspace_id = "default"
        self.chat_id = chat_id
        self.sandbox_manager = sandbox_manager
        self.chart_capacity_checker = chart_capacity_checker
        self._vector_store = vector_store
        self._reranker = reranker
        self.memory = memory or LongTermMemory()
        # self.hypothesis_tools = HypothesisTools()
        self.reporting = ReportingTools(storage, output_dir=reports_dir) if storage else None
        self.reports_dir = reports_dir
        self.on_event = None
        self.cancel_check = None
        self.ask_user_source = "orchestrator"
        self.thread_context = None
        self.on_agent_complete = None
        self._last_transform_script: Optional[str] = None
        self._last_tabular_file_ids: list = []
        self.database_access = None
        self.database_connections: list = []
        self._connection_manager: Optional[ConnectionManager] = None
        root_parquet = getattr(storage, "root_dir", "data/parquet")
        self.visualization_service = visualization_service or VisualizationService(output_dir=reports_dir)
        self.dashboard_service = dashboard_service or DashboardService(output_dir=reports_dir)
        self.table_service = table_service or TableArtifactService(root_dir=root_parquet)
        self.file_service = file_service or FileSystemService(catalog=catalog, storage_root=root_parquet)

    def list_files(self, workspace_id: str, filters: Optional[dict] = None, max_results: int = 20) -> list:
        """
        List queryable workspace files.

        Supported filters: name_contains, file_type, uploaded_after, uploaded_before,
        min_rows, max_rows, tags.

        Combine filters into one call. Resolve relative dates with get_current_date.
        Excel worksheets and extracted PDF tables appear as table entries (file_type="table").
        """
        filters = filters or {}
        results = [e for e in self.catalog.browsable() if self._matches(e, filters)]
        return results[:max_results]

    def _matches(self, entry, filters: dict) -> bool:
        if "name_contains" in filters and filters["name_contains"].lower() not in entry.filename.lower():
            return False
        if "file_type" in filters and entry.file_type not in filters["file_type"]:
            return False
        if "uploaded_after" in filters and entry.uploaded_at < datetime.fromisoformat(filters["uploaded_after"]):
            return False
        if "uploaded_before" in filters and entry.uploaded_at > datetime.fromisoformat(filters["uploaded_before"]):
            return False
        if "min_rows" in filters and (entry.row_count or 0) < filters["min_rows"]:
            return False
        if "max_rows" in filters and (entry.row_count or 0) > filters["max_rows"]:
            return False
        if "tags" in filters:
            entry_tags = entry.tags or []
            if not any(tag in entry_tags for tag in filters["tags"]):
                return False
        return True

    def search_files(self, workspace_id: str, query: str, max_results: int = 10) -> list:
        """Fuzzy search over filenames, for when the user's phrasing doesn't literally match a
        filename (e.g. "the churn numbers" vs "customer_retention_q3.csv"). Use this before
        list_files when you don't already know the exact file_id or filename. Same visibility
        rules as list_files - see its docstring for what's excluded and why."""
        scored = [
            (fuzz.partial_ratio(query.lower(), e.filename.lower()), e) for e in self.catalog.browsable()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:max_results]]

    def get_file_details(self, file_id: ExactFileId):
        """Fetch full catalog metadata for one already-known exact file_id, without re-running a
        full list query."""
        entry = self.catalog.entries.get(file_id)
        if entry is None:
            raise ValueError(f"file_id '{file_id}' not found")
        return entry

    def list_tables(self, workspace_id: str, max_results: int = 20) -> list:
        """List all queryable tables (Excel worksheets and extracted PDF tables).

        Returns each table with its own file_id for invoke_tabular_agent."""
        return self.list_files(workspace_id, filters={"file_type": ["table"]}, max_results=max_results)

    def list_file_formats(self, workspace_id: str) -> list:
        """List the distinct queryable file types in the workspace (e.g. csv, pdf,
        table). "table" covers Excel sheet tables and extracted PDF tables."""
        return sorted({e.file_type for e in self.catalog.browsable()})

    def get_current_date(self) -> dict:
        """
        Get the current UTC date.
        Call this before resolving any relative date into an absolute date. Never
        assume today's date from memory.
        """
        now = datetime.now(timezone.utc)
        return {"today": now.date().isoformat(), "weekday": now.strftime("%A")}

    def recall_user_info(self) -> list:
        """Retrieve every long-term user fact/preference saved from any past session (see
        worker_service.tasks.investigation.update_chat_memory, which extracts these
        automatically after each completed turn - there is no explicit "save" tool anymore).
        This is already precomputed into your task prompt at the start of every investigation
        (see OrchestratorAgent._context_brief) - call this again only if you need to double-check
        it mid-run."""
        return self.memory.recall_all()

    @staticmethod
    def _tabular_artifacts_meta(findings) -> list[dict]:
        items: list[dict] = []
        seen: set[str] = set()
        for chart in getattr(findings, "charts", None) or []:
            cid = chart.get("chart_id") or chart.get("location")
            if cid and cid not in seen:
                seen.add(cid)
                items.append({"id": cid, "kind": "chart", "title": chart.get("title") or ""})
        for bundle in getattr(findings, "dashboard_bundles", None) or []:
            if isinstance(bundle, dict):
                bid = bundle.get("manifest_path") or bundle.get("title")
                if bid and bid not in seen:
                    seen.add(bid)
                    items.append({"id": bid, "kind": "dashboard", "title": bundle.get("title") or "Live dashboard"})
        chart_locs = {c.get("location") for c in (getattr(findings, "charts", None) or []) if isinstance(c, dict)}
        meta_map = getattr(findings, "artifact_metadata", None) or {}
        for ref in getattr(findings, "artifact_refs", None) or []:
            if ref in chart_locs or ref in seen:
                continue
            seen.add(ref)
            meta = meta_map.get(ref) or {}
            cols = meta.get("columns") or []
            title = f"{meta.get('row_count', '?')} rows" + (f" ({', '.join(cols[:6])})" if cols else "")
            items.append({"id": ref, "kind": "table", "title": title})
        return items

    def _record_agent_turn(
        self,
        agent_name: str,
        objective: str,
        summary: str,
        files_used: list,
        created_artifacts: list[dict],
        executed: Optional[str] = None,
    ) -> None:
        if isinstance(self.thread_context, dict):
            raw_recent = self.thread_context.get("recent_turns")
            if isinstance(raw_recent, dict):
                turns_map = raw_recent
            elif isinstance(raw_recent, list):
                turns_map = {"orchestrator": list(raw_recent)}
                self.thread_context["recent_turns"] = turns_map
            else:
                turns_map = {}
                self.thread_context["recent_turns"] = turns_map

            compact_summary = (summary or "").strip()
            if len(compact_summary) > 360:
                compact_summary = compact_summary[:357].rstrip() + "..."
            in_mem_artifacts = [
                {
                    "id": a.get("id", ""),
                    "kind": a.get("kind", "artifact"),
                    "summary": a.get("summary") or a.get("title") or a.get("kind") or "artifact",
                }
                for a in (created_artifacts or [])
                if a.get("id")
            ]
            entry = {
                "query": objective,
                "summary": compact_summary,
                "files_used": list(files_used or []),
                "artifacts_created": in_mem_artifacts,
            }
            if executed:
                entry["executed"] = executed
            bucket = turns_map.setdefault(agent_name, [])
            bucket.append(entry)

        if self.on_agent_complete is not None:
            self.on_agent_complete(
                agent_name,
                objective,
                summary or "",
                list(files_used or []),
                list(created_artifacts or []),
                executed=executed,
            )

    async def invoke_tabular_agent(
        self,
        objective: str,
        assigned_files: CoercedFileIdList,
        constraints: Optional[dict] = None,
        must_export: bool = False,
    ):
        """Delegate structured data analysis to the Tabular Agent.

            Use for ALL tasks on CSV, parquet, Excel worksheet, and extracted PDF table data
            (overview/summary, filtering, aggregation, joins, calculations, or charts). Pass
            csv/parquet/table file_ids or a parent PDF/workbook file_id that lists `tables=...`
            (its extracted tables will be expanded automatically).
            Returns compact findings, not raw data or code.

            Leave `must_export=False` for analysis, calculations, and chart requests—never export
            or generate CSV files unless the user explicitly requested a CSV/file export.
            Only set `must_export=True` when the user explicitly asked to download/export a CSV.
            Note: Tabular Agent's `save()` ONLY stages an internal Parquet table (`artifact_refs`),
            NOT a user-downloadable CSV or `.xlsx` file.
            If the objective calls for a chart, Tabular Agent generates it directly via
            `run_python(visualizations=...)` / `create_visualizations` and lists it in `charts`."""
        constraints = constraints or {}
        assigned_files = _normalize_assigned_files(assigned_files)
        expanded_files: list[FileRef] = []
        seen_ids: set[str] = set()
        for f in assigned_files:
            entry = self.catalog.get_by_id(f.file_id) if hasattr(self.catalog, "get_by_id") else None
            children = (
                self.catalog.child_tables(f.file_id)
                if entry is not None and entry.file_type not in ("csv", "parquet", "table") and hasattr(self.catalog, "child_tables")
                else []
            )
            targets = [FileRef(file_id=c.file_id) for c in children] if children else [f]
            for t in targets:
                if t.file_id not in seen_ids:
                    seen_ids.add(t.file_id)
                    expanded_files.append(t)
        assigned_files = expanded_files
        self.state.selected_files.extend(f.file_id for f in assigned_files)
        tabular_files = [self._to_tabular_file_ref(f) for f in assigned_files]
        agent = TabularAgent(
            tabular_files, storage=self.storage, workspace_id=self.workspace_id,
            chat_id=self.chat_id, sandbox_manager=self.sandbox_manager,
            reports_dir=self.reports_dir, chart_capacity_checker=self.chart_capacity_checker,
            visualization_service=self.visualization_service, table_service=self.table_service,
            file_service=self.file_service,
            dashboard_service=self.dashboard_service,
        )

        effective_objective = objective
        if must_export:
            effective_objective += (
                "\n\nThis result MUST be staged as an internal Parquet table: call save(df, name) "
                "inside run_python so its real file_id is recorded in artifact_refs. Do NOT claim "
                "save() created an .xlsx, .csv, or downloadable file - the orchestrator handles "
                "user-facing CSV export separately."
            )

        result = await agent.run(
            effective_objective, constraints, on_event=self.on_event, thread_context=self.thread_context,
            cancel_check=self.cancel_check, ask_user=self.ask_user_callback,
        )

        if agent.last_transform_script:
            self._last_transform_script = agent.last_transform_script
            self._last_tabular_file_ids = agent.last_transform_file_ids

        if must_export:
            valid_refs = [ref for ref in result.artifact_refs if isinstance(ref, str) and _looks_like_file_id(ref)]
            if not valid_refs and not result.charts:
                raise RuntimeError(
                    "invoke_tabular_agent was called with must_export=True but the Tabular "
                    "Agent did not return a real file_id (it likely never called save(), or "
                    "fabricated a placeholder artifact_ref). Retry with an objective that "
                    "explicitly tells it to call save(df, name) inside run_python."
                )
            result.artifact_refs = valid_refs

        raw_files = getattr(result, "files_used", None) or [f.file_id for f in assigned_files]
        files_used = collapse_file_refs(raw_files)
        if not (_VIZ_OBJECTIVE_RE.search(objective or "") and not getattr(result, "charts", None)):
            self._record_agent_turn(
                "tabular", objective, result.summary, files_used, self._tabular_artifacts_meta(result),
            )

        self.result_collector.add_tabular_findings(
            result, "invoke_tabular_agent", files_used,
        )
        self._record_event("tabular", objective, result)
        return result

    async def invoke_json_agent(
        self,
        objective: str,
        assigned_files: CoercedFileIdList,
        constraints: Optional[dict] = None,
        must_export: bool = False,
    ):
        """Delegate JSON data analysis to the JSON Agent (powered by jsonflux + gpt-oss-120b).

        Use for ALL tasks on type=json files: schema inspection, filtering, nested dot-notation
        queries, array unnesting, aggregations, calculations, and charts. Pass all relevant
        type=json file_ids in one call.

        Set `must_export=True` ONLY when the user explicitly asked to download/export a CSV."""
        constraints = constraints or {}
        assigned_files = _normalize_assigned_files(assigned_files)
        self.state.selected_files.extend(f.file_id for f in assigned_files)
        json_files = [self._to_json_file_ref(f) for f in assigned_files]
        agent = JsonAgent(
            json_files,
            storage=self.storage,
            workspace_id=self.workspace_id,
            chat_id=self.chat_id,
            reports_dir=self.reports_dir,
            visualization_service=self.visualization_service,
            table_service=self.table_service,
            file_service=self.file_service,
        )

        effective_objective = objective
        if must_export:
            effective_objective += (
                "\n\nThis result MUST be staged as an internal Parquet table for CSV export: pass "
                "save_as='<short_name>' to query_json so its real artifact_file_id is returned."
            )

        result = await agent.run(
            effective_objective,
            constraints,
            on_event=self.on_event,
            thread_context=self.thread_context,
            cancel_check=self.cancel_check,
            ask_user=self.ask_user_callback,
        )

        files_used = [f.file_id for f in assigned_files]
        if not (_VIZ_OBJECTIVE_RE.search(objective or "") and not getattr(result, "charts", None)):
            self._record_agent_turn(
                "json",
                objective,
                result.summary,
                files_used,
                self._tabular_artifacts_meta(result),
                executed=format_json_executed(getattr(result, "query_results", None)),
            )
        self.result_collector.add_json_findings(result, "invoke_json_agent", files_used)
        self._record_event("json", objective, result)
        return result

    def _get_connection_manager(self) -> ConnectionManager:
        if self._connection_manager is None:
            self._connection_manager = ConnectionManager(self.database_access)
        return self._connection_manager

    async def invoke_database_agent(
        self,
        objective: str,
        connection_id: OptionalExactConnectionId = None,
        constraints: Optional[dict] = None,
    ) -> DatabaseFindings:
        """PRIMARY tool for all database operations: querying, fetching records, schema inspection,
        data analysis, charts, and building live/persistent dashboards on connected databases (PostgreSQL or MongoDB).

        ALWAYS use this tool whenever the user:
        - Asks to fetch, view, query, or inspect data in a database (e.g. 'fetch me my database mongodb', 'show me users from PostgreSQL', 'find orders in MongoDB').
        - Asks analytical, aggregation, or exploratory questions about connected databases.
        - Wants to understand collections, tables, schemas, counts, or metrics from their database.
        - Explicitly asks to build or create a live/persistent dashboard on a connected database (the Database Agent first verifies the data exists before building the dashboard).

        Provide the exact connection_id (from Connected databases, never the connection/database name) and your analytical objective.
        The Database Agent inspects schemas, writes and executes safe read-only queries or pipelines, and returns structured findings (and any created dashboards)."""
        constraints = constraints or {}

        if connection_id:
            matched_conn = match_connection_entry(self.database_connections, connection_id)
            if matched_conn is None and self.database_connections:
                available_ids = [c.get("connection_id") for c in self.database_connections]
                raise ValueError(
                    f"connection_id '{connection_id}' not found. Exact connection_id required "
                    f"(do not pass connection or database names); available: {available_ids}"
                )
            if matched_conn is not None:
                connection_id = matched_conn.get("connection_id")

        connection_manager = self._get_connection_manager()
        agent = DatabaseAgent(
            connection_manager=connection_manager,
            available_connections=self.database_connections,
            visualization_service=self.visualization_service,
            dashboard_service=self.dashboard_service,
            workspace_id=self.workspace_id,
        )

        result = await agent.run(
            objective=objective,
            connection_id=connection_id,
            constraints=constraints,
            on_event=self.on_event,
            thread_context=self.thread_context,
            cancel_check=self.cancel_check,
            ask_user=self.ask_user_callback,
        )

        if not (_VIZ_OBJECTIVE_RE.search(objective or "") and not getattr(result, "charts", None)):
            self._record_agent_turn(
                "database",
                objective,
                result.summary,
                [],
                database_findings_artifacts(result),
                executed=format_database_executed(getattr(result, "query_results", None)),
            )

        self.result_collector.add_database_findings(
            result, "invoke_database_agent", connection_id or "unknown",
        )
        self._record_event("database", objective, result)
        return result

    async def invoke_document_agent(self, objective: str, assigned_files: CoercedFileIdList, constraints: Optional[dict] = None):
        """Delegate a TARGETED document question to the Document Agent, scoped only to the
        given exact file_ids in assigned_files (never pass filenames). It runs its own RAG
        tool-calling loop (search, verify, table discovery) in an isolated context and returns
        one compact DocumentFindings - you never see its raw chunks. Use for a specific fact,
        quote, section-specific question, or finding which tables exist in a document.

        Do NOT use this for whole-document tasks (summarize, explain, executive summary, key
        takeaways, find anomalies/risks, extract action items, FAQ, insights) - use
        invoke_document_processor for those instead."""
        constraints = constraints or {}
        assigned_files = _normalize_assigned_files(assigned_files)
        self.state.selected_files.extend(f.file_id for f in assigned_files)
        vector_store = self._get_vector_store()
        metadata_brief = build_document_metadata_brief(
            self.catalog, vector_store, [f.file_id for f in assigned_files],
        )
        agent = DocumentAgent(assigned_files, vector_store=vector_store, reranker=self._get_reranker(), file_service=self.file_service)
        result = await agent.run(
            objective, constraints, on_event=self.on_event, metadata_brief=metadata_brief,
            thread_context=self.thread_context, cancel_check=self.cancel_check, ask_user=self.ask_user_callback,
        )
        files_used = getattr(result, "files_used", None) or [f.file_id for f in assigned_files]
        doc_artifacts = [
            {"id": ref, "kind": "table", "title": ""}
            for ref in (getattr(result, "artifact_refs", None) or [])
            if ref
        ]
        self._record_agent_turn("document", objective, result.summary, files_used, doc_artifacts)
        self.result_collector.add_document_findings(
            result, "invoke_document_agent", files_used,
        )
        self._record_event("document", objective, result)
        return result

    async def invoke_document_processor(
        self,
        objective: str,
        assigned_files: CoercedFileIdList,
        constraints: Optional[dict] = None,
    ):
        """Deterministic whole-document analysis for PDF and text files ONLY (pass exact file_ids
        in assigned_files, never filenames).

        NEVER use on CSV, Excel (.xlsx), parquet, or type=table files, and NEVER use when
        the user asks for a chart. Use instead of `invoke_document_agent` when the request
        requires reading the entire PDF/text file (summarize, explain, executive summary,
        key takeaways, anomalies/risks, action items).

        `objective` is passed directly to the analysis model, so make it clear and complete."""
        constraints = constraints or {}
        assigned_files = _normalize_assigned_files(assigned_files)
        self.state.selected_files.extend(f.file_id for f in assigned_files)
        processor = DocumentProcessor(assigned_files, vector_store=self._get_vector_store(), file_service=self.file_service)
        result = await processor.run(objective, constraints, on_event=self.on_event)
        self.result_collector.add_document_findings(
            result, "invoke_document_processor", [f.file_id for f in assigned_files],
        )
        self._record_event("document_processor", objective, result)
        return result

    # def generate_hypotheses(self, objective: str, context: dict, max_hypotheses: int = 5) -> HypothesisResult:
    #     ...
    #     return result

    def generate_csv(self, file_id: ExactFileId, name: Optional[str] = None) -> str:
        """Export an existing table artifact (from Tabular Agent's save() or a workspace table)
        as a downloadable CSV file.

        Only CSV export is supported (NOT .xlsx / Excel). Provide the exact source file_id and a
        short output name. Returns the generated CSV file path."""
        if self.reporting is None:
            raise RuntimeError("no storage configured, cannot generate files")
        resolved_id = self._resolve_file_id(file_id)
        if self.table_service and self.table_service.exists(resolved_id, self.workspace_id):
            path = self.table_service.export_csv(resolved_id, self.workspace_id, output_dir=self.reports_dir, name=name)
        elif self.reporting is not None:
            path = self.reporting.generate_csv(self.workspace_id, resolved_id, name)
        else:
            raise RuntimeError("no storage configured, cannot generate files")
        self.result_collector.add_artifact(path, kind="report", format="csv", source_tool="generate_csv")
        return path

    async def generate_report(
        self,
        title: str,
        objective: str,
        context: str,
        open_questions: Optional[list] = None,
        name: Optional[str] = None,
    ) -> str:
        """Write a polished, substantial (1.5-2 page) markdown report FILE from findings you
        already have - an LLM composes the actual report text, so you only need to give it a
        short frame; the full raw trace of everything gathered THIS investigation (every
        invoke_tabular_agent/invoke_document_agent/invoke_document_processor call and finding) is
        attached automatically on top of your `context`, so the report writer always has the
        complete underlying data, not just your summary of it. Use this whenever the user asks
        for a written report/document.

        Before calling this, check whether you already have what the report needs:
        - Did an earlier invoke_tabular_agent/invoke_document_agent/invoke_document_processor
          call THIS investigation already produce the relevant findings, or a chart for the same
          data? Reuse that result (and mention the existing chart by its plain-language title in
          `context`) instead of calling an agent again just to regather content for the report.
        - Does the task's recent conversation history/summary already contain what's needed?
          Reuse it the same way.
        Only call an agent again if something the report genuinely needs is actually missing -
        do not re-run analysis solely to produce a report about something you already found.

        Arguments:
        - title: report title.
        - objective: why this report is being written (one sentence is enough).
        - context: a short frame in your own words - what this report is about and its headline
          takeaway. You do NOT need to restate every number here: the full investigation trace
          (all findings, all figures, from every tool call made this session) is appended
          automatically, so keep this to orientation, not transcription. Still never invent
          anything - everything you add here must be true.
        - open_questions: optional list of caveats/unresolved items to note at the end.
        - name: short output folder name (falls back to a slug of title).

        Returns the generated file path - report it in your final answer and in artifact_refs."""
        if self.reporting is None:
            raise RuntimeError("no storage configured, cannot generate files")
        investigation_trace = self.state.summary() if self.state is not None else ""
        full_context = context
        if investigation_trace:
            full_context = (
                f"{context}\n\n"
                "--- Full investigation trace (everything gathered this session - use this as "
                "the primary source of detail) ---\n"
                f"{investigation_trace}"
            )
        path = await self.reporting.generate_report(title, objective, full_context, open_questions, name)
        self.result_collector.add_artifact(
            path, kind="report", format="markdown", source_tool="generate_report",
        )
        return path

    def generate_dashboard(self, title: str, sections: list[ChartSpec], name: Optional[str] = None) -> str:
        """Build a PERSISTENT, auto-refreshing dashboard - use this only when the user explicitly
        wants something that stays live/updated over time (e.g. "keep this dashboard updated",
        "a live view of X"), not for an ordinary chart in your answer. An ordinary chart request
        is already handled entirely by invoke_tabular_agent's own create_visualizations tool (see
        its docstring) with no action needed from you here - do not call generate_dashboard for
        that case.

        Requires a preceding invoke_tabular_agent call THIS investigation (it must have run
        run_python) - the dashboard is built from that call's saved data and stays refreshable
        against it later with no LLM involvement (see shared/models/dashboard.py).

        Each section is a ChartSpec containing a file_id, chart_type, and the
        required column names:
        - bar/line: label_column + value_column(s), or label_column + series_column + value_column
        - timeline: time_column + value_column(s), or time_column + series_column + value_column
        - scatter3d/surface: x_column, y_column, z_column

        Returns the generated dashboard's manifest path."""
        if self.reporting is None:
            raise RuntimeError("no storage configured, cannot generate files")

        if not self._last_transform_script:
            raise RuntimeError(
                "generate_dashboard requires a preceding invoke_tabular_agent call THIS "
                "investigation that ran run_python, so the dashboard can stay refreshable "
                "against the same script/file_ids later. Call invoke_tabular_agent first, then "
                "generate_dashboard right after."
            )

        resolved_sections = [self._resolve_chart_spec(section) for section in sections]
        manifest_path = self.reporting.generate_realtime_dashboard_bundle(
            self.workspace_id, title, resolved_sections, self._last_transform_script,
            self._last_tabular_file_ids, name,
        )
        if self.dashboard_service:
            self.dashboard_service.stage_bundle_dashboard(self.workspace_id, title, manifest_path)
        self.result_collector.add_artifact(
            manifest_path, kind="dashboard_bundle", source_tool="generate_dashboard",
        )
        return manifest_path

    def _known_artifact_refs(self) -> list:
        refs = []
        for event in self.state.completed_tasks:
            for ref in getattr(event.result, "artifact_refs", None) or []:
                if isinstance(ref, str) and ref not in refs:
                    refs.append(ref)
        return refs

    def _artifact_path(self, file_id: str) -> Optional[str]:
        if self.storage is None:
            return None
        try:
            return get_parquet_path(self.storage.root_dir, self.workspace_id, file_id)
        except (InvalidArtifactIdError, AttributeError, TypeError):
            return None

    def _resolve_file_id(self, file_id: str) -> str:
        path = self._artifact_path(file_id)
        if path is not None and self.storage.exists(path):
            return file_id

        known = self._known_artifact_refs()
        raise ValueError(
            f"file_id '{file_id}' does not exist. Use an exact file_id from: {known}."
        )

    def _resolve_chart_spec(self, raw) -> ChartSpec:
        spec = ReportingTools._to_chart_spec(raw)
        spec.file_id = self._resolve_file_id(spec.file_id)
        return spec

    def _record_event(self, event_type: str, objective: str, result) -> None:
        event = InvestigationEvent(
            event_type=event_type,
            objective=objective,
            result=result,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.state.add_event(event)

    def _to_tabular_file_ref(self, file_ref) -> TabularFileRef:
        entry = self.catalog.entries.get(file_ref.file_id)
        if entry is None:
            raise ValueError(f"file_id '{file_ref.file_id}' not found in catalog")
        if getattr(entry, "file_type", None) == "json":
            raise ValueError(
                f"file_id '{file_ref.file_id}' ('{entry.filename}') is a JSON file - "
                "call invoke_json_agent instead of invoke_tabular_agent."
            )
        if not is_tabular_output_ref(entry.output_ref):
            raise ValueError(
                f"file_id '{file_ref.file_id}' ('{entry.filename}') has no queryable tabular "
                "data of its own - it's a PDF or xlsx workbook's main entry, not an actual "
                "table. Call list_tables to find the individual table file_id(s) extracted from "
                "it, and pass those to invoke_tabular_agent instead."
            )
        return TabularFileRef(file_id=entry.file_id, filename=entry.filename)

    def _to_json_file_ref(self, file_ref) -> JsonFileRef:
        entry = self.catalog.entries.get(file_ref.file_id)
        if entry is None:
            raise ValueError(f"file_id '{file_ref.file_id}' not found in catalog")
        if getattr(entry, "file_type", None) != "json":
            raise ValueError(
                f"file_id '{file_ref.file_id}' ('{entry.filename}') has type '{entry.file_type}', not json."
            )
        return JsonFileRef(file_id=entry.file_id, filename=entry.filename)

    def _get_vector_store(self):
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore()
        return self._vector_store

    def _get_reranker(self):
        if self._reranker is None:
            self._reranker = DeepInfraReranker()
        return self._reranker
