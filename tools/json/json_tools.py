from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow.parquet as pq
from jsonflux import QueryEngine, ReadOnlyViolationError

from ingestion.file_types.json.utils import register_json_into_engine, safe_sql_identifier
from sandbox.path_resolver import get_json_manifest_path, get_json_path, new_artifact_id
from shared.services import TableArtifactService, VisualizationService
from tools.ask_user import AskUserMixin
from tools.coercion import OptionalExactFileId

try:
    from monitoring.wrappers.tools import trace_tool
except Exception:
    def trace_tool(*args, **kwargs):
        return lambda fn: fn

logger = logging.getLogger("tools.json")

_MAX_PREVIEW_ROWS = 200
_FENCE_RE = re.compile(r"^```(?:sql)?\s*\n(.*?)\n```$", flags=re.DOTALL | re.IGNORECASE)


def _strip_sql(raw_sql: str) -> str:
    text = (raw_sql or "").strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    return text


class JsonTools(AskUserMixin):
    """Sandboxed jsonflux QueryEngine tools for nested/large JSON files."""

    def __init__(
        self,
        assigned_files: list,
        storage=None,
        workspace_id: str = "default",
        chat_id: str = "default",
        reports_dir: str = "data/reports",
        visualization_service: Optional[VisualizationService] = None,
        table_service: Optional[TableArtifactService] = None,
        file_service=None,
        on_event=None,
        max_query_calls: int = 4,
    ):
        self.assigned_files = {f.file_id: f for f in assigned_files}
        self.ask_user_source = "json_agent"
        self.storage = storage
        self.workspace_id = workspace_id
        self.chat_id = chat_id
        self.root_dir = getattr(storage, "root_dir", None)
        self.reports_dir = reports_dir
        self.visualization_service = visualization_service or VisualizationService(output_dir=reports_dir)
        self.table_service = table_service or TableArtifactService(root_dir=self.root_dir or "data/parquet")
        self.file_service = file_service
        self.on_event = on_event

        self._engine: Optional[QueryEngine] = None
        self.table_metadata: dict[str, dict[str, Any]] = {}
        self._cached_describe_blocks: dict[str, str] = {}
        self.query_history: list[dict[str, Any]] = []
        self.last_query_rows: list[dict[str, Any]] = []
        self.last_query_columns: list[str] = []
        self.saved_artifacts: dict[str, dict[str, Any]] = {}
        self.charts_proposed: list[dict[str, Any]] = []
        self.query_count: int = 0
        self.max_query_calls: int = max_query_calls

    def _resolve_file_path(self, ref) -> str:
        explicit = getattr(ref, "file_path", None)
        if explicit and os.path.isfile(explicit):
            return explicit
        if self.root_dir:
            candidate = get_json_path(self.root_dir, self.workspace_id, ref.file_id)
            if os.path.isfile(candidate):
                return candidate
        filename = getattr(ref, "filename", "") or ""
        if filename and os.path.isfile(filename):
            return filename
        raise FileNotFoundError(
            f"JSON artifact for file_id '{ref.file_id}' not found in workspace '{self.workspace_id}'"
        )

    def _try_load_preprocessed(self, engine: QueryEngine, fid: str, ref, *, multi: bool) -> bool:
        if not self.root_dir or getattr(ref, "file_path", None):
            return False
        manifest_path = get_json_manifest_path(self.root_dir, self.workspace_id, fid)
        if not os.path.isfile(manifest_path):
            return False
        try:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        except Exception:
            return False

        tables = manifest.get("tables") or []
        if not tables or not all(t.get("parquet_path") and os.path.isfile(t["parquet_path"]) for t in tables):
            return False

        stem = Path(getattr(ref, "filename", "") or fid).stem
        prefix = f"{safe_sql_identifier(stem, fallback='data')}_" if multi else ""
        filename = getattr(ref, "filename", "") or f"{fid}.json"

        describe_text = manifest.get("describe_tables") or ""
        for meta in tables:
            orig_name = meta["table_name"]
            reg_name = safe_sql_identifier(f"{prefix}{orig_name}" if prefix else orig_name, fallback="data")
            arrow_tbl = pq.read_table(meta["parquet_path"])
            engine.conn.register(reg_name, arrow_tbl)
            self.table_metadata[reg_name] = {
                **meta,
                "table_name": reg_name,
                "file_id": fid,
                "filename": filename,
                "preprocessed": True,
            }
            if prefix and describe_text:
                describe_text = describe_text.replace(f"### `{orig_name}`", f"### `{reg_name}`")
        if describe_text:
            self._cached_describe_blocks[fid] = describe_text
        return True

    @property
    def engine(self) -> QueryEngine:
        if self._engine is None:
            engine = QueryEngine(sample_scan_limit=None)
            multi = len(self.assigned_files) > 1
            for fid, ref in self.assigned_files.items():
                if self._try_load_preprocessed(engine, fid, ref, multi=multi):
                    continue
                path = self._resolve_file_path(ref)
                stem = Path(getattr(ref, "filename", "") or fid).stem
                default_table = safe_sql_identifier(stem, fallback="data")
                prefix = default_table if multi else ""
                tables = register_json_into_engine(
                    engine,
                    path,
                    default_table=default_table,
                    table_prefix=prefix,
                )
                for meta in tables:
                    self.table_metadata[meta["table_name"]] = {
                        **meta,
                        "file_id": fid,
                        "filename": getattr(ref, "filename", "") or Path(path).name,
                        "preprocessed": False,
                    }
            self._engine = engine
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                pass
            self._engine = None

    def get_schema_context(self, file_id: Optional[str] = None) -> str:
        """Build the enhanced JSONFlux schema context: describe_tables() + authoritative DuckDB schema()."""
        if file_id and file_id not in self.assigned_files:
            raise ValueError(
                f"file_id '{file_id}' is not assigned to this agent. "
                f"Use an exact file_id from: {list(self.assigned_files.keys())}"
            )
        eng = self.engine

        selected_tables = [
            (tname, meta)
            for tname, meta in self.table_metadata.items()
            if not file_id or meta.get("file_id") == file_id
        ]
        if not selected_tables and not file_id:
            selected_tables = list(self.table_metadata.items())

        selected_fids = list(dict.fromkeys(meta.get("file_id") for _, meta in selected_tables if meta.get("file_id")))
        if selected_fids and all(fid in self._cached_describe_blocks for fid in selected_fids):
            describe_ctx = "\n\n".join(self._cached_describe_blocks[fid] for fid in selected_fids)
        else:
            describe_ctx = eng.describe_tables()

        lines = ["## Registered JSON Tables"]
        for tname, meta in selected_tables:
            jp = meta.get("json_path") or "$"
            lines.append(
                f"- `{tname}` ({meta.get('row_count', 0)} rows) from `{meta.get('filename')}` (path `{jp}`)"
            )
        lines.append("")
        lines.append(describe_ctx)
        lines.append("")
        lines.append("## Authoritative DuckDB Column Types (Full-Dataset Scan)")
        lines.append(
            "Use these exact DuckDB column names and types (sparse late fields and coerced types "
            "like `VARCHAR`/`DOUBLE` appear here even if omitted from sampled examples above):"
        )
        for tname, meta in selected_tables:
            lines.append("```text")
            schema_text = meta.get("duckdb_schema")
            if schema_text and meta.get("table_name") == tname:
                if not schema_text.startswith(f"Schema of '{tname}'"):
                    first_nl = schema_text.find("\n")
                    if first_nl != -1:
                        schema_text = f"Schema of '{tname}':" + schema_text[first_nl:]
                lines.append(schema_text)
            else:
                lines.append(eng.schema(tname))
            lines.append("```")
        return "\n".join(lines)

    @trace_tool(name="inspect_json_schema", component="tool.json.inspect_json_schema")
    def inspect_json_schema(self, file_id: OptionalExactFileId = None) -> dict[str, Any]:
        """Inspect registered JSON tables, nested structures, enums, and authoritative DuckDB types."""
        schema_context = self.get_schema_context(file_id=file_id)
        tables = [
            {
                "table_name": tname,
                "file_id": meta.get("file_id"),
                "filename": meta.get("filename"),
                "json_path": meta.get("json_path") or "$",
                "row_count": meta.get("row_count"),
                "columns": meta.get("columns"),
            }
            for tname, meta in self.table_metadata.items()
            if not file_id or meta.get("file_id") == file_id
        ]
        return {"tables": tables, "schema_context": schema_context}

    def _save_query_artifact(self, rows: list[dict[str, Any]], save_as: str) -> Optional[dict[str, Any]]:
        if self.storage is None and not self.root_dir:
            return None
        artifact_id = new_artifact_id(save_as)
        df = pd.DataFrame(rows)
        if self.storage is not None:
            self.storage.write(df, f"{self.workspace_id}/{artifact_id}.parquet")
        else:
            root = self.root_dir or "data/parquet"
            out_path = os.path.join(os.path.abspath(root), self.workspace_id, f"{artifact_id}.parquet")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            df.to_parquet(out_path, index=False)

        preview = df.head(5).to_dict(orient="records") if len(df) > 0 else []
        meta = {
            "file_id": artifact_id,
            "row_count": len(df),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "preview": preview,
        }
        self.saved_artifacts[artifact_id] = meta
        if self.table_service is not None:
            self.table_service.register_artifact(artifact_id, meta, self.workspace_id)
        return meta

    @trace_tool(name="query_json", component="tool.json.query_json")
    async def query_json(self, sql: str, save_as: Optional[str] = None) -> dict[str, Any]:
        """Execute a read-only DuckDB SQL query against the registered JSON tables via jsonflux.

        Non-empty query results are automatically staged as an internal Parquet table and return
        an `artifact_file_id`.

        Parameters:
        - sql: Raw DuckDB SQL SELECT query (supports dot notation, UNNEST, list_contains, CTEs, window functions).
        - save_as: Optional short name prefix for the staged internal Parquet artifact.
        """
        if self.query_count >= self.max_query_calls:
            return {
                "success": False,
                "error": (
                    f"Query budget reached ({self.max_query_calls} calls). "
                    "Formulate your final answer now from the results already retrieved."
                ),
            }

        self.query_count += 1
        cleaned_sql = _strip_sql(sql)
        if not cleaned_sql:
            return {"success": False, "error": "Empty SQL query provided."}

        try:
            eng = self.engine
            all_rows = eng.query(cleaned_sql)
            total_rows = len(all_rows)
            preview_rows = all_rows[:_MAX_PREVIEW_ROWS]
            columns = list(all_rows[0].keys()) if all_rows else []

            self.last_query_rows = list(preview_rows)
            self.last_query_columns = list(columns)

            artifact_meta = self._save_query_artifact(all_rows, save_as or "query_result") if all_rows else None

            self.query_history.append(
                {
                    "sql": cleaned_sql,
                    "success": True,
                    "row_count": total_rows,
                    "columns": columns[:12],
                }
            )
            if self.on_event:
                await self.on_event(
                    {
                        "type": "json_query_executed",
                        "message": f"Executed JSON query ({total_rows} rows)",
                        "success": True,
                        "row_count": total_rows,
                    }
                )

            out: dict[str, Any] = {
                "success": True,
                "columns": columns,
                "row_count": total_rows,
                "truncated": total_rows > len(preview_rows),
                "rows": preview_rows,
            }
            if artifact_meta is not None:
                out["artifact_file_id"] = artifact_meta["file_id"]
            if self.query_count == self.max_query_calls:
                out["note"] = (
                    "Final query budget used. Formulate your final answer now using these results "
                    "without calling query_json again."
                )
            return out

        except (ReadOnlyViolationError, TimeoutError, Exception) as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.query_history.append(
                {
                    "sql": cleaned_sql,
                    "success": False,
                    "row_count": 0,
                    "columns": [],
                    "error": err_msg,
                }
            )
            if self.on_event:
                await self.on_event(
                    {
                        "type": "json_query_executed",
                        "message": "JSON query failed",
                        "success": False,
                        "row_count": 0,
                    }
                )
            return {
                "success": False,
                "error": err_msg,
                "hint": (
                    "Fix the DuckDB SQL error above and call query_json again. Remember: for parent "
                    "columns + unnest(array), use `SELECT parent_col, unnest(items) AS item FROM tbl` "
                    "inside a subquery, never `JOIN LATERAL` or bare `JOIN UNNEST(...)`."
                ),
            }

    @trace_tool(name="propose_visualization", component="tool.json.propose_visualization")
    def propose_visualization(
        self,
        chart_type: str,
        title: str,
        x_axis: str,
        y_axis: str,
        category: Optional[str] = None,
    ) -> dict[str, Any]:
        """Propose and render a chart from the latest query_json result rows."""
        if not self.last_query_rows:
            return {"status": "error", "error": "No query data available to visualize. Run query_json first."}

        cols = list(self.last_query_columns or self.last_query_rows[0].keys())
        proposal = self.visualization_service.propose_visualization(
            chart_type=chart_type,
            title=title,
            x_axis=x_axis,
            y_axis=y_axis,
            category=category,
            available_columns=cols or None,
        )
        if proposal.get("status") == "error":
            return proposal

        created = self.visualization_service.create_visualization(
            spec=proposal["specification"],
            data=self.last_query_rows,
            workspace_id=self.workspace_id,
        )
        chart_record = {**created, "location": created["location"], "chart_id": created["chart_id"]}
        self.charts_proposed.append(chart_record)
        return {
            "status": "accepted",
            "chart_id": created["chart_id"],
            "specification": created["specification"],
            "message": f"Visualization '{title}' ({created['chart_type']}) created with chart_id '{created['chart_id']}'.",
        }

    @trace_tool(name="create_visualization", component="tool.json.create_visualization")
    def create_visualization(
        self,
        chart_id: Optional[str] = None,
        chart_type: Optional[str] = None,
        title: Optional[str] = None,
        x_axis: Optional[str] = None,
        y_axis: Optional[str] = None,
        category: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create and stage a visualization artifact from the latest query_json result rows."""
        if not self.last_query_rows:
            return {"status": "error", "error": "No query data available to visualize. Run query_json first."}

        spec = {}
        if chart_id:
            staged = self.visualization_service.get_by_id(chart_id)
            if staged and staged.spec:
                spec = dict(staged.spec)
            else:
                for c in self.charts_proposed:
                    if c.get("chart_id") == chart_id:
                        spec = dict(c.get("specification", c))
                        break

        created = self.visualization_service.create_visualization(
            spec=spec or None,
            data=self.last_query_rows,
            workspace_id=self.workspace_id,
            chart_id=chart_id,
            title=title,
            chart_type=chart_type,
            x_axis=x_axis,
            y_axis=y_axis,
            category=category,
        )
        chart_record = {**created, "location": created["location"], "chart_id": created["chart_id"]}
        self.charts_proposed.append(chart_record)
        return {
            "status": "created",
            "chart_id": created["chart_id"],
            "title": created["title"],
            "chart_type": created["chart_type"],
            "specification": created.get("specification"),
        }
