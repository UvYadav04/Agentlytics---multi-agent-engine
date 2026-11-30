import logging
import os
import re
import uuid
from typing import Any, Optional



from shared.services import DashboardService, VisualizationService
from tools.ask_user import AskUserMixin
from tools.database.connection_manager import ConnectionManager

try:
    from monitoring.wrappers.tools import trace_tool
except Exception:
    def trace_tool(*args, **kwargs):
        return lambda fn: fn

logger = logging.getLogger("tools.database.database_tools")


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
        self.max_execute_query_calls: int = 5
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
            }
            for c in self.available_connections
        ]

    async def _resolve_adapter(self, connection_id: str):
        clean_id = (connection_id or "").strip().strip("'\"")
        try:
            return await self.connection_manager.get_adapter(clean_id)
        except LookupError:
            # 1. Check if clean_id matches connection name (case-insensitive)
            for c in self.available_connections:
                if c.get("name") and str(c.get("name")).lower() == clean_id.lower():
                    matched_id = c.get("connection_id")
                    if matched_id:
                        logger.info("Resolved connection_id '%s' by name -> '%s'", clean_id, matched_id)
                        return await self.connection_manager.get_adapter(matched_id)

            # 2. Check if clean_id is a prefix or substring of an available connection ID
            if len(clean_id) >= 6:
                for c in self.available_connections:
                    cid = c.get("connection_id") or ""
                    if cid.startswith(clean_id) or clean_id in cid:
                        logger.info("Resolved partial connection_id '%s' -> '%s'", clean_id, cid)
                        return await self.connection_manager.get_adapter(cid)

            # 3. Fallback if exactly 1 connection is available in the workspace
            if len(self.available_connections) == 1:
                fallback_id = self.available_connections[0].get("connection_id")
                if fallback_id and fallback_id != clean_id:
                    logger.warning(
                        "connection_id '%s' not found, falling back to sole available connection '%s'",
                        clean_id, fallback_id,
                    )
                    return await self.connection_manager.get_adapter(fallback_id)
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

    @trace_tool(name="execute_database_query", component="tool.database.execute_query", step_type="database")
    async def execute_query(self, connection_id: str, query: Any) -> dict[str, Any]:
        """
        Execute a read-only query directly against an authorized database connection.

        - For PostgreSQL:
            Provide a query object with SQL statement:
            {"statement": "SELECT category, SUM(revenue) AS total_rev FROM sales GROUP BY category LIMIT 50"}
            (Query must be a single read-only SELECT or WITH ... SELECT statement).

         - For MongoDB:
            Provide a query object with collection and aggregation pipeline:
            {
                "collection": "orders",
                "pipeline": [
                    {"$match": {"status": "completed"}},
                    {"$group": {"_id": "$customer_id", "total": {"$sum": "$amount"}}},
                    {"$sort": {"total": -1}},
                    {"$limit": 20}
                ]
            }
        """
        if isinstance(query, str):
            try:
                import json
                query = json.loads(query)
            except Exception:
                query = {"statement": query}

        if not isinstance(query, dict):
            return {"success": False, "error": f"Query must be a JSON object, got {type(query).__name__}."}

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

        if db_type == "postgresql":
            if "pipeline" in query and "statement" not in query and "sql" not in query:
                return {
                    "success": False,
                    "database_type": "postgresql",
                    "error": "This is a PostgreSQL database. Please provide a SQL statement, not a MongoDB pipeline.",
                }
        elif db_type == "mongodb":
            if ("statement" in query or "sql" in query) and "pipeline" not in query:
                return {
                    "success": False,
                    "database_type": "mongodb",
                    "error": "This is a MongoDB database. Please provide a collection and aggregation pipeline, not SQL.",
                }

        result = await adapter.execute_query(query)

        if not result.get("success"):
            err_msg = str(result.get("error", ""))
            if any(term in err_msg.lower() for term in ("connect", "connection", "nonetype", "timed out")):
                self.consecutive_connection_errors += 1
                if self.consecutive_connection_errors >= 2:
                    return {
                        "success": False,
                        "database_type": db_type,
                        "error": (
                            f"Database connection error: {err_msg}. "
                            "The database appears unreachable or unavailable. "
                            "Do NOT retry execute_query. Inform the user that the database connection could not be reached."
                        ),
                    }
        else:
            self.consecutive_connection_errors = 0

        if result.get("success"):
            rows = result.get("rows") or []
            if rows or not self.last_query_rows:
                self.last_query_rows = list(rows)
                self.last_query_columns = list(result.get("columns") or [])

        self.query_history.append({
            "connection_id": connection_id,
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
                "connection_id": connection_id,
                "db_type": db_type,
                "success": result.get("success", False),
                "row_count": count,
            })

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
