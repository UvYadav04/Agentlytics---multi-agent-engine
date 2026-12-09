from __future__ import annotations

import gc
import json
import os
import re
from pathlib import Path
from typing import Any

import msgspec
from jsonflux import JsonFlux, QueryEngine

_NON_IDENT_RE = re.compile(r"[^0-9a-zA-Z_]+")
_SQL_RESERVED = {
    "all", "and", "as", "asc", "between", "by", "case", "cast", "create", "cross",
    "default", "delete", "desc", "distinct", "drop", "else", "end", "exists",
    "false", "from", "full", "group", "having", "in", "inner", "insert", "into",
    "is", "join", "left", "like", "limit", "not", "null", "on", "or", "order",
    "outer", "right", "select", "set", "table", "then", "true", "union", "update",
    "values", "when", "where", "with",
}


def safe_sql_identifier(name: str, fallback: str = "data") -> str:
    cleaned = _NON_IDENT_RE.sub("_", (name or "").strip()).strip("_").lower()
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit() or cleaned in _SQL_RESERVED:
        cleaned = f"t_{cleaned}"
    return cleaned


def _iter_ndjson_records(file_path: str) -> list[Any]:
    records: list[Any] = []
    with open(file_path, "rb") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(msgspec.json.decode(stripped))
    return records


def validate_json_file(file_path: str) -> bool:
    """Validate that a file is a non-empty JSON object/array or NDJSON stream."""
    if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
        return False

    with open(file_path, "rb") as f:
        first_byte = b""
        while True:
            chunk = f.read(4096)
            if not chunk:
                break
            stripped = chunk.lstrip()
            if stripped:
                first_byte = stripped[:1]
                break
    if first_byte not in (b"{", b"["):
        return False

    raw = Path(file_path).read_bytes()
    try:
        decoded = msgspec.json.decode(raw)
        del raw
        ok = isinstance(decoded, (list, dict)) and len(decoded) > 0
        del decoded
        return ok
    except msgspec.DecodeError:
        del raw

    # NDJSON fallback: stream line-by-line without holding the whole raw buffer or decoded list.
    count = 0
    try:
        with open(file_path, "rb") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                msgspec.json.decode(stripped)
                count += 1
        return count > 1
    except msgspec.DecodeError:
        return False


def decode_json_file(file_path: str) -> tuple[Any, bool]:
    """Decode a JSON or NDJSON file via msgspec.

    Returns (decoded_obj, is_ndjson). Raises ValueError on empty or invalid JSON.
    """
    if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
        raise ValueError("JSON file is missing or empty")

    raw = Path(file_path).read_bytes()
    try:
        decoded = msgspec.json.decode(raw)
        del raw
        return decoded, False
    except msgspec.DecodeError as first_err:
        del raw
        # Fallback: stream NDJSON / JSON-lines without holding both raw bytes and records in RAM.
        try:
            records = _iter_ndjson_records(file_path)
            if len(records) > 1:
                return records, True
        except msgspec.DecodeError:
            pass
        raise ValueError(f"Invalid JSON: {first_err}") from first_err


def discover_json_tables(
    decoded: Any,
    *,
    default_table: str = "data",
    table_prefix: str = "",
) -> list[tuple[str, str | None]]:
    """Return [(table_name, json_path_or_None), ...] for registering in jsonflux.QueryEngine."""
    prefix = f"{safe_sql_identifier(table_prefix)}_" if table_prefix else ""
    used_names: set[str] = set()

    def _alloc(raw_name: str) -> str:
        base = safe_sql_identifier(f"{prefix}{raw_name}" if prefix else raw_name, fallback=default_table)
        candidate = base
        idx = 2
        while candidate in used_names:
            candidate = f"{base}_{idx}"
            idx += 1
        used_names.add(candidate)
        return candidate

    if isinstance(decoded, list):
        return [(_alloc(default_table), None)]

    if isinstance(decoded, dict):
        list_keys = [k for k, v in decoded.items() if isinstance(v, list) and len(v) > 0]
        empty_list_keys = [k for k, v in decoded.items() if isinstance(v, list) and len(v) == 0]
        dict_keys = [k for k, v in decoded.items() if isinstance(v, dict) and len(v) > 0]

        targets: list[tuple[str, str | None]] = []
        for k in list_keys:
            targets.append((_alloc(str(k)), f"$.{k}"))
        if not list_keys and empty_list_keys:
            for k in empty_list_keys:
                targets.append((_alloc(str(k)), f"$.{k}"))
        if list_keys or empty_list_keys:
            for k in dict_keys:
                targets.append((_alloc(str(k)), f"$.{k}"))
            scalar_keys = [k for k, v in decoded.items() if not isinstance(v, (list, dict))]
            if scalar_keys and not dict_keys:
                targets.append((_alloc("root_info"), None))
            return targets

        return [(_alloc(default_table), None)]

    raise ValueError(f"Top-level JSON must be an object or array, got {type(decoded).__name__}")


def _extract_columns_from_schema(duckdb_schema_text: str) -> list[str]:
    cols: list[str] = []
    for line in (duckdb_schema_text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Schema of "):
            continue
        if ":" in stripped:
            col = stripped.split(":", 1)[0].strip().strip('"')
            if col:
                cols.append(col)
    return cols


def register_json_into_engine(
    engine: QueryEngine,
    file_path: str,
    *,
    default_table: str = "data",
    table_prefix: str = "",
    decoded: Any = None,
    is_ndjson: bool | None = None,
) -> list[dict[str, Any]]:
    """Decode (if not already provided) and register all discovered tables of `file_path` into `engine`.

    Returns metadata dicts for each registered table.
    """
    if decoded is None or is_ndjson is None:
        decoded, is_ndjson = decode_json_file(file_path)
    targets = discover_json_tables(decoded, default_table=default_table, table_prefix=table_prefix)

    # QueryEngine.register accepts either a file path or in-memory Python data (for NDJSON).
    source: Any = decoded if is_ndjson else str(file_path)

    registered: list[dict[str, Any]] = []
    for table_name, json_path in targets:
        if json_path is None:
            engine.register(table_name, source)
        else:
            engine.register(table_name, source, path=json_path)

        schema_text = engine.schema(table_name)
        columns = _extract_columns_from_schema(schema_text)
        info = engine.tables.get(table_name)
        if isinstance(info, dict):
            row_count = int(info.get("row_count", 0) or 0)
        elif info is not None:
            row_count = int(getattr(info, "row_count", 0) or 0)
        else:
            row_count = 0
        registered.append(
            {
                "table_name": table_name,
                "json_path": json_path,
                "row_count": row_count,
                "columns": columns,
                "duckdb_schema": schema_text,
            }
        )
    return registered


def profile_json_file(file_path: str, default_table: str = "data") -> dict[str, Any]:
    """Validate, register, and profile a JSON file using jsonflux."""
    decoded, is_ndjson = decode_json_file(file_path)
    if isinstance(decoded, list) and len(decoded) == 0:
        raise ValueError("JSON array is empty")
    if isinstance(decoded, dict) and len(decoded) == 0:
        raise ValueError("JSON object is empty")

    top_level_type = "ndjson" if is_ndjson else ("list" if isinstance(decoded, list) else "dict")
    with QueryEngine(sample_scan_limit=None) as engine:
        tables = register_json_into_engine(
            engine, file_path, default_table=default_table, decoded=decoded, is_ndjson=is_ndjson,
        )
        if not is_ndjson:
            del decoded
            decoded = None
            gc.collect()
        describe_ctx = engine.describe_tables()

    return _build_profile_dict(
        file_path, decoded, is_ndjson, tables, describe_ctx, default_table, top_level_type=top_level_type,
    )


def _build_profile_dict(
    file_path: str,
    decoded: Any,
    is_ndjson: bool,
    tables: list[dict[str, Any]],
    describe_ctx: str,
    default_table: str = "data",
    *,
    top_level_type: str | None = None,
) -> dict[str, Any]:
    primary = max(tables, key=lambda t: t["row_count"]) if tables else {
        "table_name": default_table,
        "json_path": None,
        "row_count": 0,
        "columns": [],
        "duckdb_schema": "",
    }

    compact_schema = ""
    stats_summary: dict[str, Any] = {}
    with JsonFlux(samples=2) as flux:
        flux.analyze(decoded if is_ndjson else Path(file_path), collect_stats=True)
        compact_schema = flux.tree(format="schema")
        if len(compact_schema) > 6000:
            compact_schema = compact_schema[:5950].rstrip() + "\n... (truncated)"
        sr = flux.stats_result()
        stats_summary = {
            "total_values": getattr(sr, "total_values", None),
            "max_depth": getattr(sr, "max_depth", None),
            "unique_paths": getattr(sr, "unique_paths", None),
            "total_size_bytes": getattr(sr, "total_size_bytes", None),
        }

    resolved_top_type = top_level_type or ("ndjson" if is_ndjson else ("list" if isinstance(decoded, list) else "dict"))
    return {
        "top_level_type": resolved_top_type,
        "is_ndjson": is_ndjson,
        "primary_table": primary["table_name"],
        "row_count": primary["row_count"],
        "columns": primary["columns"],
        "tables": tables,
        "describe_tables": describe_ctx,
        "compact_schema": compact_schema,
        "stats": stats_summary,
    }


def preprocess_and_persist_json(
    file_path: str,
    *,
    manifest_path: str,
    table_path_fn,
    default_table: str = "data",
) -> dict[str, Any]:
    """Decode, profile, and export preprocessed Arrow/Parquet tables + jsonflux manifest."""
    import pyarrow.parquet as pq

    decoded, is_ndjson = decode_json_file(file_path)
    if isinstance(decoded, list) and len(decoded) == 0:
        raise ValueError("JSON array is empty")
    if isinstance(decoded, dict) and len(decoded) == 0:
        raise ValueError("JSON object is empty")

    top_level_type = "ndjson" if is_ndjson else ("list" if isinstance(decoded, list) else "dict")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with QueryEngine(sample_scan_limit=None) as engine:
        tables = register_json_into_engine(
            engine, file_path, default_table=default_table, decoded=decoded, is_ndjson=is_ndjson,
        )
        if not is_ndjson:
            del decoded
            decoded = None
            gc.collect()
        describe_ctx = engine.describe_tables()

        persisted_tables: list[dict[str, Any]] = []
        for idx, meta in enumerate(tables):
            tname = meta["table_name"]
            pq_path = table_path_fn(idx)
            os.makedirs(os.path.dirname(pq_path), exist_ok=True)
            arrow_tbl = engine.query_arrow(f"SELECT * FROM {tname}")
            pq.write_table(arrow_tbl, pq_path)
            del arrow_tbl
            persisted_tables.append({**meta, "parquet_path": pq_path})

    manifest = {
        "describe_tables": describe_ctx,
        "tables": persisted_tables,
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return _build_profile_dict(
        file_path, decoded, is_ndjson, persisted_tables, describe_ctx, default_table, top_level_type=top_level_type,
    )


# Backwards-compatible helpers (in case any legacy caller imports them)
def load_json(file_path: str):
    decoded, _ = decode_json_file(file_path)
    return decoded


def to_records(data) -> list:
    if isinstance(data, list):
        return data
    return [data]
