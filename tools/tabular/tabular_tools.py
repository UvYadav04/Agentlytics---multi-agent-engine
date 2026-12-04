import asyncio
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Optional

from sandbox.path_resolver import get_parquet_path, get_table_path, new_artifact_id
from shared.services import DashboardService, FileSystemService, TableArtifactService, VisualizationService
from tools.ask_user import AskUserMixin
from tools.coercion import (
    CoercedDictList,
    ExactFileId,
    OptionalCoercedColumnList,
    OptionalCoercedFileIdList,
)
from tools.reporting.models import ChartSpec
from tools.reporting.reporting_tools import ReportingTools
from tools.tabular.duckdb_utils import connect, register_view, run_query
from tools.tabular.models import (
    ColumnProfile,
    FileMetadata,
    JoinCandidate,
    MetricSpec,
    QueryResult,
    SchemaInfo,
    ValidationReport,
)
from tools.tabular.sandbox_executor import PythonSandbox, SandboxExecutionError

try:
    from monitoring.wrappers.tools import trace_tool
except Exception:
    def trace_tool(*args, **kwargs):
        return lambda fn: fn

logger = logging.getLogger("tools.tabular")

# Bounded mtime-keyed cache for file metadata (row_count, columns, sample_rows)
_FILE_META_CACHE: OrderedDict[tuple, tuple[int, dict, list]] = OrderedDict()
_FILE_META_CACHE_MAX = 256
_SAMPLE_CELL_MAX_CHARS = 60


def _compact_sample_rows(rows: list[dict]) -> list[dict]:
    compacted = []
    for row in rows:
        out = {}
        for k, v in row.items():
            if isinstance(v, str) and len(v) > _SAMPLE_CELL_MAX_CHARS:
                out[k] = v[:_SAMPLE_CELL_MAX_CHARS - 3].rstrip() + "..."
            else:
                out[k] = v
        compacted.append(out)
    return compacted


class TabularTools(AskUserMixin):
    def __init__(
        self, assigned_files: list, storage=None, workspace_id: str = "default",
        chat_id: str = "default", sandbox_manager=None, reports_dir: str = "data/reports",
        chart_capacity_checker=None, visualization_service: Optional[VisualizationService] = None,
        table_service: Optional[TableArtifactService] = None,
        file_service: Optional[FileSystemService] = None,
        dashboard_service: Optional[DashboardService] = None,
    ):
        self.assigned_files = {f.file_id: f for f in assigned_files}
        self.ask_user_source = "tabular_agent"
        self._con = None
        self.storage = storage
        self.workspace_id = workspace_id
        self.chat_id = chat_id
        self.root_dir = getattr(storage, "root_dir", None)
        self.reporting = ReportingTools(storage, output_dir=reports_dir) if storage else None
        self.table_names = {f.file_id: get_table_path(f.file_id) for f in assigned_files}

        self._sandbox = (
            PythonSandbox(self.root_dir, session_id=self.chat_id, manager=sandbox_manager)
            if self.root_dir else None
        )
        self.saved_artifacts: dict = {}
        self.charts_created: list = []
        self.dashboard_bundles_created: list = []
        self.last_transform_script: Optional[str] = None
        self.last_transform_file_ids: list = []
        self.run_python_count: int = 0
        self.max_run_python_calls: int = 3
        self.last_run_python_error: Optional[str] = None
        self.last_run_python_stdout: Optional[str] = None
        self.visualization_service = visualization_service or VisualizationService(output_dir=reports_dir)
        self.table_service = table_service or TableArtifactService(root_dir=self.root_dir or "data/parquet")
        self.file_service = file_service
        self.dashboard_service = dashboard_service or DashboardService(output_dir=reports_dir)
        self.chart_capacity_checker = chart_capacity_checker

    @property
    def con(self):
        if self._con is None:
            self._con = connect()
            for file_id in self.assigned_files:
                self.table_names[file_id] = register_view(
                    self._con, file_id, self.workspace_id, self.root_dir
                )
        return self._con

    @con.setter
    def con(self, value):
        self._con = value

    @con.deleter
    def con(self):
        self._con = None

    def _check_assigned(self, file_id: str) -> None:
        if file_id not in self.assigned_files:
            raise ValueError(f"file_id '{file_id}' is not assigned to this agent")

    def _table(self, file_id: str) -> str:
        return self.table_names[file_id]

    @staticmethod
    def _quote_ident(name: str) -> str:
        return '"' + str(name).replace('"', '""') + '"'

    def list_allowed_files(self) -> list:
        """Return metadata (row count, typed columns, compact sample rows, table_name) for assigned files."""
        files = []
        for file_id, file_ref in self.assigned_files.items():
            table = self._table(file_id)
            cache_key = None
            if self.root_dir:
                try:
                    pq_path = get_parquet_path(self.root_dir, self.workspace_id, file_id)
                    if os.path.isfile(pq_path):
                        cache_key = (str(self.root_dir), self.workspace_id, file_id, table, os.path.getmtime(pq_path))
                except Exception:
                    cache_key = None

            cached = _FILE_META_CACHE.get(cache_key) if cache_key is not None else None
            if cached is not None:
                _FILE_META_CACHE.move_to_end(cache_key)
                row_count, columns, sample_rows = cached
            else:
                row_count = self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                try:
                    desc_rows = self.con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()
                    columns = {r[0]: r[1] for r in desc_rows}
                except Exception:
                    columns = {d[0]: "unknown" for d in self.con.execute(f"SELECT * FROM {table} LIMIT 0").description}
                sample_rows = []
                try:
                    sample_df = self.con.execute(f"SELECT * FROM {table} LIMIT 2").df()
                    raw_rows = json.loads(sample_df.to_json(orient="records", date_format="iso"))
                    sample_rows = _compact_sample_rows(raw_rows)
                except Exception:
                    pass
                if cache_key is not None:
                    _FILE_META_CACHE[cache_key] = (row_count, columns, sample_rows)
                    if len(_FILE_META_CACHE) > _FILE_META_CACHE_MAX:
                        _FILE_META_CACHE.popitem(last=False)

            files.append({
                "file_id": file_id,
                "table_name": table,
                "filename": file_ref.filename,
                "row_count": row_count,
                "columns": columns,
                "sample_rows": sample_rows,
            })
        return files

    @staticmethod
    def _safe_artifact_prefix(name: str) -> str:
        return re.sub(r"[^0-9a-zA-Z_]", "_", str(name))[:40].strip("_") or "result"

    def _resolve_inline_visualizations(self, visualizations: list[dict], saved_this_run: list[dict]) -> list[dict]:
        """Resolve `artifact_name` (or name hints) in visualization specs to saved `file_id`s."""
        candidates = saved_this_run or list(self.saved_artifacts.values())
        resolved: list[dict] = []
        for raw in visualizations:
            if not isinstance(raw, dict):
                resolved.append(raw)
                continue
            spec = dict(raw)
            explicit_id = spec.get("file_id")
            if explicit_id and explicit_id in self.saved_artifacts:
                spec.pop("artifact_name", None)
                resolved.append(spec)
                continue

            hint = spec.pop("artifact_name", None) or explicit_id
            matched_id = None
            if hint:
                if hint in self.saved_artifacts:
                    matched_id = hint
                else:
                    safe = self._safe_artifact_prefix(hint)
                    exact_re = re.compile(rf"^{re.escape(safe)}_[0-9a-f]{{8}}$")
                    for entry in reversed(candidates):
                        fid = entry.get("file_id") or ""
                        if exact_re.match(fid):
                            matched_id = fid
                            break
                    if matched_id is None:
                        prefix = f"{safe}_"
                        for entry in reversed(candidates):
                            fid = entry.get("file_id") or ""
                            if fid.startswith(prefix):
                                matched_id = fid
                                break
            elif len(candidates) == 1:
                matched_id = candidates[0].get("file_id")

            if matched_id:
                spec["file_id"] = matched_id
            elif hint and not spec.get("file_id"):
                spec["file_id"] = hint
            resolved.append(spec)
        return resolved

    @trace_tool(name="run_python_sandbox", component="tool.tabular.run_python", step_type="sandbox")
    async def run_python(
        self,
        code: str,
        file_ids: OptionalCoercedFileIdList = None,
        visualizations: Optional[CoercedDictList] = None,
        dashboard_title: Optional[str] = None,
    ) -> dict:
        """Execute a complete Python script in the sandbox, and optionally render charts/dashboards inline.

        Parameters:
        - code: Self-contained script using preloaded globals (`dfs[table_name]`, `sql(query)`,
          `describe(df)`, `preview(df)`, `save(df, name)`). Only `pd`, `np`, and `duckdb` are available.
        - file_ids: Exact `file_id`s (never filenames) to mount in `dfs`.
        - visualizations (optional): List of chart specs (`artifact_name` matching `save(df, name)`,
          `chart_type`, `title`, and column fields per system prompt) generated automatically after `code`.
        - dashboard_title (optional): ONLY set if the user explicitly asked for a live dashboard
          (leave unset for regular chart requests—setting it creates a dashboard instead of inline charts)."""
        if self._sandbox is None:
            raise RuntimeError("no storage configured for this agent, cannot run the sandbox")

        self.run_python_count += 1
        if self.run_python_count > self.max_run_python_calls:
            logger.warning(
                "run_python: call limit reached (%d/%d) for chat=%s",
                self.run_python_count, self.max_run_python_calls, self.chat_id,
            )
            saved_names = list(self.saved_artifacts.keys())
            if saved_names:
                guidance = (
                    f"Execution limit reached: You have already called run_python {self.run_python_count - 1} times. "
                    f"Artifact(s) already saved: {saved_names}. You MUST NOT call run_python again. "
                    "Call create_visualizations (if a chart was requested) or formulate your final plain-language response."
                )
            else:
                guidance = (
                    f"Execution limit reached: You have called run_python {self.run_python_count - 1} times. "
                    "You MUST NOT call run_python again. Formulate your final response with the data you already obtained or explain what could not be computed."
                )
            return {"stdout": "", "saved": [], "error": guidance}

        # Prevent exact duplicate calls that previously errored
        if self.last_transform_script and code.strip() == self.last_transform_script.strip() and self.last_run_python_error:
            return {
                "stdout": "",
                "saved": [],
                "error": (
                    "Identical script rejected: This exact code was already executed and failed. "
                    "Do not repeat identical code. Either fix the error or synthesize your findings from existing data."
                ),
            }

        if not file_ids:
            file_ids = list(self.assigned_files.keys())

        for file_id in file_ids:
            self._check_assigned(file_id)
        tables = {self._table(fid): fid for fid in file_ids}

        self.last_transform_script = code
        self.last_transform_file_ids = list(file_ids)

        logger.info(
            "run_python (call %d/%d): chat=%s workspace=%s file_ids=%s code_chars=%d inline_viz=%d",
            self.run_python_count, self.max_run_python_calls, self.chat_id, self.workspace_id,
            file_ids, len(code), len(visualizations or []),
        )
        t0 = time.perf_counter()
        try:
            result = await asyncio.to_thread(self._sandbox.run, code, tables, self.workspace_id)
        except SandboxExecutionError as exc:
            logger.warning(
                "run_python: chat=%s raised after %.1fms: %s",
                self.chat_id, (time.perf_counter() - t0) * 1000, exc,
            )
            self.last_run_python_error = str(exc)
            attempts_left = max(0, self.max_run_python_calls - self.run_python_count)
            return {
                "stdout": "",
                "saved": [],
                "error": f"SandboxExecutionError: {exc}\n[Attempts remaining: {attempts_left}. If you retry, write a complete fix.]",
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000
        if result.get("error"):
            self.last_run_python_error = result["error"]
            logger.warning(
                "run_python: chat=%s completed with error in %.1fms: %s",
                self.chat_id, elapsed_ms, result["error"],
            )
            attempts_left = max(0, self.max_run_python_calls - self.run_python_count)
            if attempts_left > 0:
                result["error"] = (
                    f"{result['error']}\n\n[System Note: {attempts_left} attempt(s) remaining for run_python. "
                    "Write a complete, self-contained fix in your next script. Do not guess columns or import unsupported packages.]"
                )
            else:
                result["error"] = (
                    f"{result['error']}\n\n[System Note: Maximum run_python attempts reached. "
                    "Do NOT call run_python again. Conclude with the findings you have or state the error.]"
                )
        else:
            self.last_run_python_error = None
            stdout_text = (result.get("stdout") or "").strip()
            if stdout_text:
                self.last_run_python_stdout = stdout_text
            logger.info(
                "run_python: chat=%s completed in %.1fms (saved=%d artifact(s))",
                self.chat_id, elapsed_ms, len(result.get("saved") or []),
            )

        saved_this_run = result.get("saved") or []
        for entry in saved_this_run:
            file_id = entry.get("file_id")
            if file_id:
                self.saved_artifacts[file_id] = entry
                if self.table_service:
                    self.table_service.register_artifact(file_id, entry, self.workspace_id)

        if not result.get("error"):
            if visualizations:
                resolved_specs = self._resolve_inline_visualizations(visualizations, saved_this_run)
                viz_result = await self.create_visualizations(resolved_specs, dashboard_title=dashboard_title)
                result["visualizations"] = viz_result
                if viz_result.get("status") == "success":
                    result["guidance"] = (
                        "Script executed and all requested visualization(s) were generated in this step. "
                        "Do NOT call run_python or create_visualizations again. "
                        "Formulate your final plain-language answer using the real computed values."
                    )
                else:
                    saved_cols = {
                        e.get("file_id"): e.get("columns")
                        for e in saved_this_run
                        if e.get("file_id")
                    }
                    result["guidance"] = (
                        f"Script executed and saved artifact(s) {saved_cols}, but visualization creation "
                        f"returned status={viz_result.get('status')!r} with errors={viz_result.get('errors')}. "
                        "Do NOT re-run run_python if the saved columns above already have what you need—call "
                        "create_visualizations once with the exact saved file_id and exact column names above "
                        "(only re-run run_python if a required column is missing from the saved artifact), "
                        "or answer if chart limit was reached."
                    )
            elif self.saved_artifacts:
                result["guidance"] = (
                    f"Internal Parquet staging table(s) saved: {list(self.saved_artifacts.keys())} "
                    "(internal staging only - NOT .xlsx/.csv and NOT user-downloadable). "
                    "If a chart was requested, call create_visualizations now with the saved file_id. "
                    "Otherwise formulate your final plain-language answer using the computed values; "
                    "do NOT call run_python again or claim you created a downloadable file."
                )
            else:
                result["guidance"] = (
                    "Script executed successfully. Output captured in stdout above. "
                    "Formulate your final plain-language answer using these real computed values. "
                    "Do NOT call run_python again unless strictly required."
                )

        return result

    _VALID_CHART_TYPES = {
        "bar", "line", "timeline", "scatter3d", "surface", "pie", "histogram", "box", "heatmap",
    }

    @trace_tool(name="create_visualizations", component="tool.tabular.create_visualizations")
    async def create_visualizations(
        self,
        visualizations: CoercedDictList,
        dashboard_title: Optional[str] = None,
    ) -> dict:
        """Fallback tool to generate charts from already-saved `file_id`s when inline `run_python`
        visualization specs failed validation (prefer passing `visualizations` inside `run_python`).

        Each spec in `visualizations` uses `file_id`, `chart_type`, `title`, and exact saved columns.
        Pass `dashboard_title` only if the user explicitly asked to build a live dashboard.
        """
        if self.reporting is None:
            return {
                "status": "error", "charts": [],
                "errors": [{"error": "no storage configured for this agent, cannot generate charts"}],
            }
        if self.chart_capacity_checker is not None and not await self.chart_capacity_checker():
            return {
                "status": "error", "charts": [],
                "errors": [{
                    "error": (
                        "Credits exhausted for this account - no more charts can be created. "
                        "Do not attempt to generate a chart; tell the user credits are exhausted."
                    ),
                }],
            }

        visualizations = self._resolve_inline_visualizations(
            visualizations or [],
            list(self.saved_artifacts.values()),
        )

        charts = []
        errors = []

        if dashboard_title:
            valid_specs = []
            for index, raw in enumerate(visualizations or []):
                requested_file_id = raw.get("file_id") if isinstance(raw, dict) else None
                try:
                    spec_kwargs, error = self._validate_chart_request(raw)
                except Exception as exc:
                    spec_kwargs, error = None, f"invalid visualization request: {exc}"

                if error:
                    errors.append({"index": index, "requested_file_id": requested_file_id, "error": error})
                    continue
                valid_specs.append(ChartSpec(**spec_kwargs))

            if not valid_specs:
                return {
                    "status": "error",
                    "charts": [],
                    "errors": errors or [{"error": "visualizations must be a non-empty list of valid chart requests"}],
                }

            transform_script = self.last_transform_script or ""
            file_ids = self.last_transform_file_ids or list(self.assigned_files.keys())
            try:
                manifest_path = self.reporting.generate_realtime_dashboard_bundle(
                    self.workspace_id,
                    dashboard_title,
                    valid_specs,
                    transform_script,
                    file_ids,
                )
                staged_d = None
                if self.dashboard_service:
                    staged_d = self.dashboard_service.stage_bundle_dashboard(
                        self.workspace_id, dashboard_title, manifest_path
                    )
                self.dashboard_bundles_created.append({
                    "title": dashboard_title,
                    "manifest_path": manifest_path,
                })
                dashboard_meta = {
                    "title": dashboard_title,
                    "chart_count": len(valid_specs),
                    "charts": [{"title": s.title, "chart_type": s.chart_type} for s in valid_specs],
                    "status": "staged",
                    "dashboard_id": staged_d.get("dashboard_id") if staged_d else None,
                }
                status = "partial_error" if errors else "success"
                return {
                    "status": status,
                    "dashboard": dashboard_meta,
                    "charts": [{"title": s.title, "chart_type": s.chart_type} for s in valid_specs],
                    "errors": errors,
                }
            except Exception as exc:
                logger.exception("failed to generate dashboard bundle in create_visualizations: %s", exc)
                return {
                    "status": "error",
                    "charts": [],
                    "errors": errors + [{"error": f"dashboard generation failed: {exc}"}],
                }

        for index, raw in enumerate(visualizations or []):
            requested_file_id = raw.get("file_id") if isinstance(raw, dict) else None
            try:
                spec_kwargs, error = self._validate_chart_request(raw)
            except Exception as exc:
                spec_kwargs, error = None, f"invalid visualization request: {exc}"

            if error:
                errors.append({"index": index, "requested_file_id": requested_file_id, "error": error})
                continue

            try:
                df = None
                if self.storage:
                    path = self._artifact_path(spec_kwargs["file_id"])
                    if path and self.storage.exists(path):
                        df = self.storage.read(path)

                created = self.visualization_service.create_visualization(
                    spec=spec_kwargs,
                    data=df,
                    workspace_id=self.workspace_id,
                    storage_root=self.root_dir,
                )
            except Exception as exc:
                logger.exception("create_visualizations failed for chart %s: %s", spec_kwargs.get("title"), exc)
                errors.append({
                    "index": index, "requested_file_id": requested_file_id,
                    "error": f"chart generation failed: {exc}",
                })
                continue

            chart_record = {**created, "location": created["location"], "chart_id": created["chart_id"]}
            self.charts_created.append(chart_record)
            charts.append(created)

        if not visualizations:
            status = "error"
            errors = errors or [{"error": "visualizations must be a non-empty list of chart requests"}]
        elif charts and not errors:
            status = "success"
        elif charts and errors:
            status = "partial_error"
        else:
            status = "error"

        return {"status": status, "charts": charts, "errors": errors}

    def _artifact_path(self, file_id: str) -> Optional[str]:
        if not self.root_dir:
            return None
        try:
            from sandbox.path_resolver import get_parquet_path, InvalidArtifactIdError
            return get_parquet_path(self.root_dir, self.workspace_id, file_id)
        except Exception:
            return None

    @trace_tool(name="propose_visualization", component="tool.tabular.propose_visualization")
    def propose_visualization(
        self,
        file_id: ExactFileId,
        chart_type: str,
        title: str,
        label_column: Optional[str] = None,
        value_columns: OptionalCoercedColumnList = None,
        time_column: Optional[str] = None,
        series_column: Optional[str] = None,
        value_column: Optional[str] = None,
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        z_column: Optional[str] = None,
        bins: Optional[int] = None,
    ) -> dict:
        """
        Validate and propose a chart specification for a saved artifact.
        Call this to verify column mappings and get a proposed chart_id before creating charts.
        """
        entry = self.saved_artifacts.get(file_id)
        cols = entry.get("columns", []) if entry else None
        return self.visualization_service.propose_visualization(
            chart_type=chart_type,
            title=title,
            label_column=label_column,
            value_columns=value_columns,
            time_column=time_column,
            series_column=series_column,
            value_column=value_column,
            x_column=x_column,
            y_column=y_column,
            z_column=z_column,
            bins=bins,
            file_id=file_id,
            available_columns=cols,
        )

    @trace_tool(name="build_live_dashboard", component="tool.tabular.build_live_dashboard")
    async def build_live_dashboard(
        self,
        title: str,
        visualizations: CoercedDictList,
    ) -> dict:
        """
        Build a persistent, auto-refreshing dashboard bundle from saved tabular file artifacts.
        """
        if visualizations:
            res = await self.create_visualizations(visualizations=visualizations, dashboard_title=title)
            return res.get("dashboard", res)
        return {"status": "error", "error": "visualizations list must be provided."}

    @staticmethod
    def _normalize_chart_columns(
        chart_type: str,
        label_column: Optional[str],
        value_columns: Optional[list],
        time_column: Optional[str],
        series_column: Optional[str],
        value_column: Optional[str],
        x_column: Optional[str],
        y_column: Optional[str],
    ) -> tuple:
        """Normalize singular/plural value columns and common axis aliases across chart types."""
        if isinstance(value_columns, str):
            value_columns = [value_columns]
        elif value_columns is not None:
            value_columns = list(value_columns)

        if chart_type == "timeline" and not time_column and label_column:
            time_column, label_column = label_column, None
        elif chart_type in ("bar", "line") and not label_column and time_column:
            label_column, time_column = time_column, None

        if chart_type in ("bar", "line", "pie"):
            if not label_column and x_column:
                label_column, x_column = x_column, None
            if not value_column and not value_columns and y_column:
                value_column, y_column = y_column, None
        elif chart_type == "timeline":
            if not time_column and x_column:
                time_column, x_column = x_column, None
            if not value_column and not value_columns and y_column:
                value_column, y_column = y_column, None

        if chart_type in ("bar", "line", "timeline"):
            if series_column:
                if not value_column and value_columns and len(value_columns) == 1:
                    value_column, value_columns = value_columns[0], None
            else:
                if not value_columns and value_column:
                    value_columns, value_column = [value_column], None
        elif chart_type in ("pie", "histogram", "box"):
            if not value_column and value_columns and len(value_columns) == 1:
                value_column, value_columns = value_columns[0], None

        return label_column, value_columns, time_column, series_column, value_column, x_column, y_column

    def _validate_chart_request(self, raw) -> tuple:
        if not isinstance(raw, dict):
            return None, f"each visualization request must be an object/dict, got {type(raw).__name__}"

        file_id = raw.get("file_id")
        chart_type = raw.get("chart_type")
        title = raw.get("title")
        label_column = raw.get("label_column")
        value_columns = raw.get("value_columns")
        time_column = raw.get("time_column")
        series_column = raw.get("series_column")
        value_column = raw.get("value_column")
        x_column = raw.get("x_column")
        y_column = raw.get("y_column")
        z_column = raw.get("z_column")
        bins = raw.get("bins")

        if not file_id:
            return None, "file_id is required"
        if not title:
            return None, "title is required"
        if chart_type not in self._VALID_CHART_TYPES:
            return None, (
                f"chart_type {chart_type!r} is not supported - choose one of "
                f"{sorted(self._VALID_CHART_TYPES)}."
            )

        (
            label_column,
            value_columns,
            time_column,
            series_column,
            value_column,
            x_column,
            y_column,
        ) = self._normalize_chart_columns(
            chart_type, label_column, value_columns, time_column, series_column, value_column, x_column, y_column,
        )

        entry = self.saved_artifacts.get(file_id)
        if entry is None:
            return None, (
                f"file_id {file_id!r} was not save()'d by any run_python call yet in this "
                f"session. Call save(df, name) inside run_python first, then pass the exact "
                f"file_id it returned. Artifacts saved so far: {sorted(self.saved_artifacts.keys())}"
            )

        columns = entry.get("columns") or []
        named_single = {
            "label_column": label_column, "time_column": time_column,
            "series_column": series_column, "value_column": value_column,
            "x_column": x_column, "y_column": y_column, "z_column": z_column,
        }
        bad = {arg: val for arg, val in named_single.items() if val and val not in columns}
        for val in value_columns or []:
            if val not in columns:
                bad[f"value_columns={val!r}"] = val
        if bad:
            return None, (
                f"column(s) not found in artifact {file_id!r}: {bad} - the REAL columns in this "
                f"artifact are exactly: {columns}. Use one of these verbatim."
            )

        missing = self._missing_chart_columns(
            chart_type, label_column, value_columns, time_column, series_column, value_column,
            x_column, y_column, z_column,
        )
        if missing:
            return None, missing

        spec_kwargs = {"file_id": file_id, "chart_type": chart_type, "title": title}
        for key, val in (
            ("label_column", label_column), ("value_columns", value_columns),
            ("time_column", time_column), ("series_column", series_column),
            ("value_column", value_column), ("x_column", x_column),
            ("y_column", y_column), ("z_column", z_column), ("bins", bins),
        ):
            if val:
                spec_kwargs[key] = val

        return spec_kwargs, None

    @staticmethod
    def _missing_chart_columns(
        chart_type, label_column, value_columns, time_column, series_column, value_column,
        x_column, y_column, z_column,
    ) -> Optional[str]:
        if chart_type in ("bar", "line"):
            wide = bool(label_column and value_columns)
            tidy = bool(label_column and series_column and value_column)
            if not (wide or tidy):
                return (
                    f"chart_type={chart_type!r} needs EITHER (label_column + value_columns) for "
                    f"a single grouping column, OR (label_column + series_column + value_column) "
                    f"for two grouping columns - got label_column={label_column!r}, "
                    f"value_columns={value_columns!r}, series_column={series_column!r}, "
                    f"value_column={value_column!r}."
                )
        elif chart_type == "timeline":
            if not time_column:
                return "chart_type='timeline' requires time_column to be set."
            wide = bool(value_columns)
            tidy = bool(series_column and value_column)
            if not (wide or tidy):
                return (
                    "chart_type='timeline' needs time_column plus EITHER value_columns (one "
                    "series per column) OR (series_column + value_column) (one series per "
                    "distinct series_column value)."
                )
        elif chart_type in ("scatter3d", "surface"):
            if not (x_column and y_column and z_column):
                return (
                    f"chart_type={chart_type!r} requires x_column, y_column, AND z_column all "
                    f"set - got x_column={x_column!r}, y_column={y_column!r}, z_column={z_column!r}."
                )
        elif chart_type == "pie":
            if not (label_column and value_column):
                return (
                    "chart_type='pie' requires label_column (the slice category) and "
                    f"value_column (a single numeric column) - got label_column={label_column!r}, "
                    f"value_column={value_column!r}."
                )
        elif chart_type == "histogram":
            if not value_column:
                return (
                    "chart_type='histogram' requires value_column (the numeric column to bin) - "
                    "optionally series_column to overlay one histogram per group."
                )
        elif chart_type == "box":
            if not value_column:
                return (
                    "chart_type='box' requires value_column (the numeric column to summarize) - "
                    "optionally label_column to draw one box per category."
                )
        elif chart_type == "heatmap":
            if not (x_column and y_column and z_column):
                return (
                    "chart_type='heatmap' requires x_column, y_column, AND z_column all set - got "
                    f"x_column={x_column!r}, y_column={y_column!r}, z_column={z_column!r}."
                )
        return None

    def inspect_schema(self, file_id: ExactFileId) -> SchemaInfo:
        self._check_assigned(file_id)
        table = self._table(file_id)

        info = self.con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()
        columns = [row[0] for row in info]
        dtypes = {row[0]: row[1] for row in info}
        nullable = {row[0]: row[2] == "YES" for row in info}

        total = self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        likely_keys = []
        for col in columns:
            if col.lower().endswith("_id") or col.lower().endswith(" id"):
                likely_keys.append(col)
                continue
            distinct = self.con.execute(
                f"SELECT COUNT(DISTINCT {self._quote_ident(col)}) FROM {table}"
            ).fetchone()[0]
            if total > 0 and distinct >= total * 0.95:
                likely_keys.append(col)

        return {
            "columns": columns,
            "dtypes": dtypes,
            "nullable": nullable,
            "sample_size": total,
            "likely_key_columns": likely_keys,
        }

    def sample_rows(self, file_id: ExactFileId, n: int = 5) -> list:
        self._check_assigned(file_id)
        n = min(n, 50)
        table = self._table(file_id)
        result = self.con.execute(f"SELECT * FROM {table} LIMIT {n}")
        columns = [d[0] for d in result.description]
        return [dict(zip(columns, row)) for row in result.fetchall()]

    def find_join_candidates(self, file_ids: list) -> list:
        for file_id in file_ids:
            self._check_assigned(file_id)

        candidates = []
        for i in range(len(file_ids)):
            for j in range(i + 1, len(file_ids)):
                file_a, file_b = file_ids[i], file_ids[j]
                table_a, table_b = self._table(file_a), self._table(file_b)
                cols_a = [d[0] for d in self.con.execute(f"SELECT * FROM {table_a} LIMIT 0").description]
                cols_b = [d[0] for d in self.con.execute(f"SELECT * FROM {table_b} LIMIT 0").description]

                for col_a in cols_a:
                    for col_b in cols_b:
                        if col_a.lower() != col_b.lower():
                            continue

                        set_a = {r[0] for r in self.con.execute(
                            f"SELECT DISTINCT {self._quote_ident(col_a)} FROM {table_a} LIMIT 1000").fetchall()}
                        set_b = {r[0] for r in self.con.execute(
                            f"SELECT DISTINCT {self._quote_ident(col_b)} FROM {table_b} LIMIT 1000").fetchall()}

                        if not set_a or not set_b:
                            continue

                        overlap = len(set_a & set_b) / len(set_a)
                        candidates.append({
                            "file_a": file_a,
                            "column_a": col_a,
                            "file_b": file_b,
                            "column_b": col_b,
                            "match_confidence": round(overlap, 2),
                        })
        return candidates

    def query_data(
        self,
        sql: str,
        file_ids: list,
        persist: bool = False,
        name: Optional[str] = None,
        preview_rows: int = 10,
        timeout_seconds: int = 15,
    ) -> QueryResult:
        for file_id in file_ids:
            self._check_assigned(file_id)
        preview_rows = max(1, min(preview_rows, 20))

        if persist:
            if self.storage is None:
                raise RuntimeError("no storage configured for this agent, cannot persist results")
            clean_sql = sql.strip()
            if clean_sql.endswith(";"):
                clean_sql = clean_sql[:-1].rstrip()

            dataframe = self.con.execute(clean_sql).df()
            file_id = new_artifact_id(name or "result")
            self.storage.write(dataframe, f"{self.workspace_id}/{file_id}.parquet")

            row_count = len(dataframe)
            preview = dataframe.head(preview_rows).to_dict(orient="records")
            return QueryResult(
                columns=[str(c) for c in dataframe.columns],
                rows=preview,
                row_count=row_count,
                truncated=row_count > len(preview),
                error=None,
                file_id=file_id,
            )

        result = run_query(self.con, sql, preview_rows, timeout_seconds)
        return QueryResult(**result, file_id=None)

    def aggregate(
        self,
        file_ids: list,
        group_by: list,
        metrics: list[MetricSpec],
        filters: Optional[dict] = None,
        name: Optional[str] = None,
    ) -> QueryResult:
        for file_id in file_ids:
            self._check_assigned(file_id)
        if self.storage is None:
            raise RuntimeError("no storage configured for this agent, cannot persist results")

        select_parts = [self._quote_ident(col) for col in group_by]
        for raw_metric in metrics:
            metric = self._to_metric(raw_metric)
            alias = metric.alias or f"{metric.op}_{metric.column}"
            select_parts.append(
                f"{metric.op.upper()}({self._quote_ident(metric.column)}) AS {self._quote_ident(alias)}"
            )

        sql = f"SELECT {', '.join(select_parts)} FROM {self._table(file_ids[0])}"

        if filters:
            conditions = [f"{self._quote_ident(col)} = '{val}'" for col, val in filters.items()]
            sql += f" WHERE {' AND '.join(conditions)}"

        if group_by:
            sql += f" GROUP BY {', '.join(self._quote_ident(col) for col in group_by)}"

        dataframe = self.con.execute(sql).df()
        file_id = new_artifact_id(name or "aggregate")
        self.storage.write(dataframe, f"{self.workspace_id}/{file_id}.parquet")

        row_count = len(dataframe)
        preview = dataframe.head(20).to_dict(orient="records")
        return QueryResult(
            columns=[str(c) for c in dataframe.columns],
            rows=preview,
            row_count=row_count,
            truncated=row_count > len(preview),
            error=None,
            file_id=file_id,
        )

    @staticmethod
    def _to_metric(metric) -> MetricSpec:
        if isinstance(metric, MetricSpec):
            return metric
        op = metric.get("op") or metric.get("type")
        return MetricSpec(column=metric["column"], op=op, alias=metric.get("alias"))

    def describe_column(self, file_id: ExactFileId, column: str) -> ColumnProfile:
        self._check_assigned(file_id)
        table = self._table(file_id)
        quoted_col = self._quote_ident(column)

        min_val, max_val, null_count, distinct_count = self.con.execute(
            f"SELECT MIN({quoted_col}), MAX({quoted_col}), "
            f"COUNT(*) FILTER (WHERE {quoted_col} IS NULL), COUNT(DISTINCT {quoted_col}) FROM {table}"
        ).fetchone()

        try:
            mean_val = self.con.execute(f"SELECT AVG({quoted_col}) FROM {table}").fetchone()[0]
        except Exception:
            mean_val = None

        top = self.con.execute(
            f"SELECT {quoted_col}, COUNT(*) AS c FROM {table} GROUP BY {quoted_col} ORDER BY c DESC LIMIT 10"
        ).fetchall()

        return ColumnProfile(
            min=min_val,
            max=max_val,
            mean=mean_val,
            null_count=null_count,
            distinct_count=distinct_count,
            top_values=[(r[0], r[1]) for r in top],
        )

    def validate_result(self, result: QueryResult, expected_shape: Optional[dict] = None) -> ValidationReport:
        warnings = []

        if result.row_count == 0:
            warnings.append("query returned 0 rows")

        if expected_shape:
            min_rows = expected_shape.get("min_rows")
            if min_rows is not None and result.row_count < min_rows:
                warnings.append(f"expected at least {min_rows} rows, got {result.row_count}")

        for row in result.rows:
            for key, value in row.items():
                if isinstance(value, (int, float)) and value < 0 and "revenue" in key.lower():
                    warnings.append(f"negative value in revenue-like column '{key}'")
                    break

        return ValidationReport(passed=len(warnings) == 0, warnings=warnings)
