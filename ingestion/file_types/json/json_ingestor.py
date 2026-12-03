import os
import shutil
from typing import Callable, Optional

from ingestion.file_types.base import BaseIngestor
from ingestion.file_types.json.utils import decode_json_file, preprocess_and_persist_json, profile_json_file
from ingestion.models import IngestionResult
from sandbox.path_resolver import get_json_manifest_path, get_json_path, get_json_table_path


class JSONIngestor(BaseIngestor):
    """Ingests JSON/NDJSON files via jsonflux lossless schema profiling and preprocessed Parquet storage."""

    def validate(self, file_path: str) -> bool:
        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            return False
        try:
            decoded, _ = decode_json_file(file_path)
            if isinstance(decoded, (list, dict)):
                return len(decoded) > 0
            return False
        except Exception:
            return False

    def extract_metadata(self, file_path: str) -> dict:
        profile = profile_json_file(file_path)
        return {
            "columns": profile["columns"],
            "row_count": profile["row_count"],
            "top_level_type": profile["top_level_type"],
            "primary_table": profile["primary_table"],
            "tables": profile["tables"],
            "stats": profile["stats"],
        }

    def ingest(
        self,
        file_path: str,
        workspace_id: str,
        file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        try:
            if progress_callback is not None:
                progress_callback(0, 1)

            if self.storage is None or not getattr(self.storage, "root_dir", None):
                raise RuntimeError("no local storage backend with root_dir provided for JSON ingestion")

            root_dir = self.storage.root_dir
            manifest_path = get_json_manifest_path(root_dir, workspace_id, file_id)
            profile = preprocess_and_persist_json(
                file_path,
                manifest_path=manifest_path,
                table_path_fn=lambda idx: get_json_table_path(root_dir, workspace_id, file_id, idx),
            )

            dest_path = get_json_path(root_dir, workspace_id, file_id)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.copy2(file_path, dest_path)

            if progress_callback is not None:
                progress_callback(1, 1)

            schema_summary = {
                "format": "json",
                "top_level_type": profile["top_level_type"],
                "primary_table": profile["primary_table"],
                "columns": profile["columns"],
                "tables": profile["tables"],
                "compact_schema": profile["compact_schema"],
                "describe_tables": profile["describe_tables"],
                "stats": profile["stats"],
            }
            return IngestionResult(
                file_id=file_id,
                workspace_id=workspace_id,
                status="success",
                output_ref=file_id,
                schema_summary=schema_summary,
                row_count=profile["row_count"],
            )
        except Exception as exc:
            return IngestionResult(
                file_id=file_id,
                workspace_id=workspace_id,
                status="failed",
                output_ref="",
                schema_summary={},
                errors=[str(exc)],
            )
