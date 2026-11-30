import asyncio
import json
import logging
import os
import re
import uuid
from typing import Any, Optional

from rapidfuzz import fuzz



from shared.services import DashboardService, VisualizationService
from tools.ask_user import AskUserMixin
from tools.database.connection_manager import ConnectionManager

try:
    from monitoring.wrappers.tools import trace_tool
except Exception:
    def trace_tool(*args, **kwargs):
        return lambda fn: fn

logger = logging.getLogger("tools.database.database_tools")

_MAX_BATCH_QUERIES = 10
_CONN_ID_TAG_RE = re.compile(r"connection_id\s*=\s*([^\s,\]]+)", re.IGNORECASE)


def _norm_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def match_connection_entry(available_connections: list[dict], raw_ref: Optional[str]) -> Optional[dict]:
    """Resolve a user/LLM-supplied connection_id, name, or database label to an authorized connection."""
    conns = available_connections or []
    if not conns:
        return None
    clean_id = str(raw_ref or "").strip().strip("'\"")
    if not clean_id:
        return conns[0] if len(conns) == 1 else None

    tag_match = _CONN_ID_TAG_RE.search(clean_id)
    if tag_match:
        clean_id = tag_match.group(1).strip().strip("'\"")

    # 1. Exact connection_id match
    for c in conns:
        if c.get("connection_id") == clean_id:
            return c

    # 2. Embedded full connection_id (>= 6 chars) inside a descriptive string
    for c in conns:
        cid = str(c.get("connection_id") or "")
        if len(cid) >= 6 and cid in clean_id:
            return c

    # 3. Exact case-insensitive match on connection name or database name
    lowered = clean_id.lower()
    for field in ("name", "database"):
        exact = [c for c in conns if c.get(field) and str(c[field]).strip().lower() == lowered]
        if len(exact) == 1:
            return exact[0]
        if exact:
            return exact[0]

    # 4. Normalized alphanumeric match on name or database (e.g. "agentlytics_db" vs "agentlytics")
    normed = _norm_label(clean_id)
    if normed:
        for field in ("name", "database"):
            norm_matches = [c for c in conns if c.get(field) and _norm_label(c[field]) == normed]
            if norm_matches:
                return norm_matches[0]

    # 5. Unambiguous prefix / substring match on connection_id
    if len(clean_id) >= 4:
        id_matches = [
            c for c in conns
            if (c.get("connection_id") or "").startswith(clean_id) or clean_id in (c.get("connection_id") or "")
        ]
        if len(id_matches) == 1:
            return id_matches[0]

    # 6. High-confidence fuzzy match against connection name / database
    best_conn, best_score = None, 0.0
    for c in conns:
        for field in ("name", "database"):
            val = str(c.get(field) or "")
            if not val:
                continue
            score = fuzz.ratio(lowered, val.lower())
            if score > best_score:
                best_conn, best_score = c, score
    if best_conn is not None and best_score >= 82:
        return best_conn

    # 7. Sole available connection fallback
    if len(conns) == 1:
        return conns[0]

    return None


class DatabaseTools(AskUserMixin):
    def __init__(
        self,
        connection_manager: ConnectionManager,
        available_connections: Optional[list[dict]] = None,
        on_event=None,
        visualization_service: Optional[VisualizationService] = None,
        dashboard_service: Optional[DashboardService] = None,
        workspace_id: str = "default",
        reports_dir: str = "data/reports",
    ):
        self.connection_manager = connection_manager
        self.available_connections = available_connections or []
        self.on_event = on_event
        self.charts_proposed: list[dict] = []
        self.dashboards_created: list[dict] = []
        self.query_history: list[dict] = []
        self.ask_user_source = "database_agent"
        self.visualization_service = visualization_service or VisualizationService(output_dir=reports_dir)
        self.dashboard_service = dashboard_service or DashboardService(output_dir=reports_dir)
        self.workspace_id = workspace_id
        self.reports_dir = reports_dir
        self.last_query_rows: list[dict] = []
        self.last_query_columns: list[Any] = []
        self.execute_query_count: int = 0
        self.max_execute_query_calls: int = 4
        self.consecutive_connection_errors: int = 0

    def list_available_connections(self) -> list[dict]:
        """
        List all authorized database connections available in this investigation.
        Returns safe metadata: connection_id, name, db_type, database, top tables/collections, and schema.
        Never returns connection strings or passwords.
        """
        return [
            {
                "connection_id": c["connection_id"],
                "name": c.get("name"),
                "db_type": c.get("db_type"),
                "database": c.get("database"),
                "objects": c.get("objects", [])[:40],
                "schema": c.get("schema", {}),
                "row_counts": c.get("row_counts", {}),
            }
            for c in self.available_connections
        ]

    async def _resolve_adapter(self, connection_id: str):
        clean_id = (connection_id or "").strip().strip("'\"")
        matched = match_connection_entry(self.available_connections, clean_id)
        target_id = matched.get("connection_id") if matched and matched.get("connection_id") else clean_id
        if target_id != clean_id:
            logger.info("Resolved connection reference '%s' -> '%s'", clean_id, target_id)
        try:
            return await self.connection_manager.get_adapter(target_id)
        except LookupError as exc:
            if target_id != clean_id and clean_id:
                try:
                    return await self.connection_manager.get_adapter(clean_id)
                except LookupError:
                    pass
            if self.available_connections:
                choices = ", ".join(
                    f"{c.get('name')} (database={c.get('database')}, db_type={c.get('db_type')}, connection_id={c.get('connection_id')})"
                    for c in self.available_connections[:10]
                )
                raise LookupError(f"{exc} Available connections: {choices}") from exc
            raise

    @trace_tool(name="inspect_database_schema", component="tool.database.inspect_schema", step_type="database")
    async def inspect_schema(
        self,
        connection_id: str,
        table_or_collection: Optional[str] = None,
        table: Optional[str] = None,
        collection: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Inspect schema for a connected database.

        Args:
            connection_id: The unique ID of the database connection.
            table_or_collection: (Optional) Specific table name (PostgreSQL) or collection name (MongoDB) to inspect in detail (e.g. 'investigations', 'users'). If omitted, returns an overview of all tables/collections.
            table: (Optional) Alias for table_or_collection.
            collection: (Optional) Alias for table_or_collection.
        """
        target = table_or_collection or table or collection
        try:
            _, adapter = await self._resolve_adapter(connection_id)
            return await adapter.inspect_schema(table_or_collection=target)
        except LookupError as exc:
            return {"success": False, "error": str(exc)}
        except Exception as exc:
            logger.exception("Failed to inspect schema for connection %s", connection_id)
            return {"success": False, "error": f"Failed to inspect schema: {exc}"}

    def _validate_dialect(self, db_type: Optional[str], query_obj: dict) -> Optional[dict]:
        if db_type == "postgresql":
            if "pipeline" in query_obj and "statement" not in query_obj and "sql" not in query_obj:
                return {
                    "success": False,
                    "database_type": "postgresql",
                    "error": "This is a PostgreSQL database. Please provide a SQL statement, not a MongoDB pipeline.",
                }
        elif db_type == "mongodb":
            if ("statement" in query_obj or "sql" in query_obj) and "pipeline" not in query_obj:
                return {
                    "success": False,
                    "database_type": "mongodb",
                    "error": "This is a MongoDB database. Please provide a collection and aggregation pipeline, not SQL.",
                }
        return None

    async def _run_single_query(self, adapter, db_type: Optional[str], query_obj: Any) -> dict[str, Any]:
        if not isinstance(query_obj, dict):
            return {"success": False, "database_type": db_type, "error": f"Query must be a JSON object, got {type(query_obj).__name__}."}
        dialect_err = self._validate_dialect(db_type, query_obj)
        if dialect_err is not None:
            return dialect_err
        res = await adapter.execute_query(query_obj)
        if not res.get("success"):
            err_msg = str(res.get("error", ""))
            if any(term in err_msg.lower() for term in ("connect", "connection", "nonetype", "timed out")):
                self.consecutive_connection_errors += 1
        else:
            self.consecutive_connection_errors = 0
        return res

    @trace_tool(name="execute_database_query", component="tool.database.execute_query", step_type="database")
    async def execute_query(self, connection_id: str, query: Any) -> dict[str, Any]:
        """
        Execute one query OR a batch list of read-only queries against an authorized database connection.

        - For PostgreSQL:
            Single: {"statement": "SELECT category, SUM(revenue) AS total_rev FROM sales GROUP BY category LIMIT 50"}
            Batch:  [{"statement": "SELECT ..."}, {"statement": "SELECT ..."}]

        - For MongoDB:
            Single: {"collection": "orders", "pipeline": [{"$match": {"status": "completed"}}, {"$limit": 20}]}
            Batch (run multiple collections in ONE call instead of looping 1 collection at a time):
                    [{"collection": "orders", "pipeline": [...]}, {"collection": "users", "pipeline": [...]}]
        """
        if isinstance(query, str):
            try:
                query = json.loads(query)
            except Exception:
                query = {"statement": query}

        batch_queries: Optional[list] = None
        if isinstance(query, list):
            batch_queries = query
        elif isinstance(query, dict) and isinstance(query.get("queries"), list):
            batch_queries = query["queries"]

        if batch_queries is not None:
            if not batch_queries:
                return {"success": False, "error": "Batch query list cannot be empty."}
            if len(batch_queries) > _MAX_BATCH_QUERIES:
                return {"success": False, "error": f"Too many queries in one batch ({len(batch_queries)} > {_MAX_BATCH_QUERIES})."}
        elif not isinstance(query, dict):
            return {"success": False, "error": f"Query must be a JSON object or list of objects, got {type(query).__name__}."}

        self.execute_query_count += 1
        if self.execute_query_count > self.max_execute_query_calls:
            return {
                "success": False,
                "error": f"Execution limit reached: execute_query has already been called {self.execute_query_count - 1} times. Formulate your final answer with the data obtained.",
            }

        try:
            conn_info, adapter = await self._resolve_adapter(connection_id)
        except LookupError as exc:
            return {"success": False, "error": str(exc)}

        db_type = conn_info.get("db_type")
        canonical_id = conn_info.get("id") or conn_info.get("connection_id") or connection_id

        if batch_queries is not None:
            sub_results = list(await asyncio.gather(*(self._run_single_query(adapter, db_type, q) for q in batch_queries)))
            if self.consecutive_connection_errors >= 2:
                return {
                    "success": False,
                    "database_type": db_type,
                    "error": (
                        "Database connection error: the database appears unreachable or unavailable. "
                        "Do NOT retry execute_query. Inform the user that the database connection could not be reached."
                    ),
                }

            labeled_results = []
            total_rows = 0
            any_success = False
            for idx, (sub_q, sub_res) in enumerate(zip(batch_queries, sub_results)):
                label = sub_q.get("collection") if isinstance(sub_q, dict) else None
                labeled_results.append({"label": label or f"query_{idx + 1}", **sub_res})
                if sub_res.get("success"):
                    any_success = True
                    rows = sub_res.get("rows") or []
                    total_rows += int(sub_res.get("row_count", len(rows)) or 0)
                    if rows:
                        self.last_query_rows = list(rows)
                        self.last_query_columns = list(sub_res.get("columns") or [])

            self.query_history.append({
                "connection_id": canonical_id,
                "db_type": db_type,
                "query": {"batch_count": len(batch_queries), "queries": batch_queries},
                "success": any_success,
                "row_count": total_rows,
                "columns": [str(c) for c in (self.last_query_columns or [])[:12]],
            })
            if self.on_event:
                status_msg = (
                    f"Executed {len(batch_queries)} database queries ({total_rows} rows)"
                    if any_success else "Batch database queries failed"
                )
                await self.on_event({
                    "type": "database_query_executed",
                    "message": status_msg,
                    "connection_id": canonical_id,
                    "db_type": db_type,
                    "success": any_success,
                    "row_count": total_rows,
                })
            out: dict[str, Any] = {
                "success": any_success,
                "database_type": db_type,
                "batch": True,
                "query_count": len(batch_queries),
                "results": labeled_results,
            }
            if self.execute_query_count == self.max_execute_query_calls:
                out["note"] = "Final query budget used. Formulate your final answer now using these results without calling execute_query again."
            return out

        result = await self._run_single_query(adapter, db_type, query)
        if not result.get("success") and self.consecutive_connection_errors >= 2:
            err_msg = str(result.get("error", ""))
            return {
                "success": False,
                "database_type": db_type,
                "error": (
                    f"Database connection error: {err_msg}. "
                    "The database appears unreachable or unavailable. "
                    "Do NOT retry execute_query. Inform the user that the database connection could not be reached."
                ),
            }

        if result.get("success"):
            rows = result.get("rows") or []
            if rows or not self.last_query_rows:
                self.last_query_rows = list(rows)
                self.last_query_columns = list(result.get("columns") or [])

        self.query_history.append({
            "connection_id": canonical_id,
            "db_type": db_type,
            "query": query,
            "success": result.get("success", False),
            "row_count": result.get("row_count", 0),
            "columns": [str(c) for c in (result.get("columns") or [])[:12]],
        })

        if self.on_event:
            count = result.get("row_count", 0)
            status_msg = f"Executed database query ({count} rows)" if result.get("success") else "Database query failed"
            await self.on_event({
                "type": "database_query_executed",
                "message": status_msg,
                "connection_id": canonical_id,
                "db_type": db_type,
                "success": result.get("success", False),
                "row_count": count,
            })

        if self.execute_query_count == self.max_execute_query_calls and isinstance(result, dict):
            result = {
                **result,
                "note": "Final query budget used. Formulate your final answer now using these results without calling execute_query again.",
            }

        return result

    @trace_tool(name="propose_visualization", component="tool.database.propose_visualization")
    def propose_visualization(
        self, connection_id: str, chart_type: str, title: str, x_axis: str, y_axis: str,
        category: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Propose a visualization specification based on database query data.
        Returns a validated specification and chart_id before rendering.
        - chart_type: "bar", "line", "scatter3d", "surface", "pie", "histogram", "box", "heatmap"
        - title: Plain descriptive title for the chart
        - x_axis: Column/field name representing the independent axis
        - y_axis: Column/field name representing the numerical measure
        - category: Optional series/category column name
        """
        cols = [c["name"] if isinstance(c, dict) else str(c) for c in (self.last_query_columns or [])]
        if not cols and self.last_query_rows:
            cols = list(self.last_query_rows[0].keys())

        proposal = self.visualization_service.propose_visualization(
            chart_type=chart_type,
            title=title,
            x_axis=x_axis,
            y_axis=y_axis,
            category=category,
            connection_id=connection_id,
            available_columns=cols or None,
        )
        if proposal.get("status") == "error":
            return proposal

        # Automatically render and stage if query data is ready
        if self.last_query_rows:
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
                "message": f"Visualization '{title}' ({created['chart_type']}) proposed and staged as artifact with chart_id '{created['chart_id']}'.",
            }

        self.charts_proposed.append(proposal["specification"])
        return proposal

    @trace_tool(name="create_visualization", component="tool.database.create_visualization")
    def create_visualization(
        self,
        chart_id: Optional[str] = None,
        chart_type: Optional[str] = None,
        title: Optional[str] = None,
        x_axis: Optional[str] = None,
        y_axis: Optional[str] = None,
        category: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Create, render, and stage an artifact visualization from the query results.
        Pass the proposed chart_id or specify chart_type, title, and axis mappings.
        """
        if not self.last_query_rows:
            return {"status": "error", "error": "No query data available to visualize. Execute a query first."}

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

    @trace_tool(name="build_live_dashboard", component="tool.database.build_live_dashboard")
    async def build_live_dashboard(self, connection_id: str, request: str) -> dict[str, Any]:
        """
        Build a persistent LIVE dashboard with real-time charts on one of the user's connected databases (PostgreSQL or MongoDB).
        Use ONLY when the user explicitly asks to build or create a dashboard, AND only AFTER you have
        verified with the schema and execute_query that the requested tables/columns and data actually exist.
        Pass a refined request mentioning the verified table/collection names, fields, and time window.
        """
        if self.connection_manager.database_access is None or not self.available_connections:
            return {"error": "No databases are connected to this workspace. Ask the user to connect one first."}

        try:
            conn_info, adapter = await self._resolve_adapter(connection_id)
        except LookupError as exc:
            return {"error": str(exc)}

        resolved_id = conn_info.get("id") or connection_id
        result = await self.dashboard_service.build_live_dashboard(
            connection_id=resolved_id,
            request=request,
            connection_info=conn_info,
            connection_string=adapter.connection_string,
            workspace_id=self.workspace_id,
            on_event=self.on_event,
        )
        if result.get("status") == "created":
            self.dashboards_created.append(result)
        return result
