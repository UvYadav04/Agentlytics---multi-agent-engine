import gc
import os
from typing import Callable, Optional

from ingestion.file_types.base import BaseIngestor, infer_dtypes
from ingestion.file_types.xlsx.utils import detect_tables, has_valid_table, iter_sheets
from ingestion.models import IngestionResult


class XLSXIngestor(BaseIngestor):
    def __init__(self, storage=None, vector_store=None):
        super().__init__(storage=storage, vector_store=vector_store)
        self.errors = []

    def validate(self, file_path: str) -> bool:
        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            return False
        try:
            ok, errors = has_valid_table(file_path)
            self.errors = errors
            return ok
        except Exception as exc:
            self.errors = [str(exc)]
            return False

    def extract_metadata(self, file_path: str) -> dict:
        sheet_names = []
        tables_meta = []
        for sheet_name, grid in iter_sheets(file_path):
            sheet_names.append(sheet_name)
            tables = detect_tables(grid)
            del grid
            for index, table in enumerate(tables):
                dataframe = table.pop("dataframe")
                tables_meta.append({
                    "sheet": sheet_name,
                    "index": index,
                    "columns": list(dataframe.columns),
                    "dtypes": infer_dtypes(dataframe),
                    "row_count": len(dataframe),
                })
                del dataframe
            del tables
        return {
            "sheet_count": len(sheet_names),
            "table_count": len(tables_meta),
            "sheets": sheet_names,
            "tables": tables_meta,
        }

    def ingest(
        self, file_path: str, workspace_id: str, file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        try:
            if self.storage is None:
                raise RuntimeError("no storage backend provided")

            sheet_names = []
            extracted_tables = []

            for sheet_name, grid in iter_sheets(file_path):
                sheet_names.append(sheet_name)
                tables = detect_tables(grid)
                del grid
                multi = len(tables) > 1
                for sheet_index, table in enumerate(tables):
                    dataframe = table.pop("dataframe")
                    table_file_id = f"{file_id}_table_{len(extracted_tables)}"

                    self.storage.write(dataframe, f"{workspace_id}/{table_file_id}.parquet")
                    output_ref = table_file_id
                    columns = [str(c) for c in dataframe.columns]
                    row_count = len(dataframe)
                    del dataframe
                    location = f"{sheet_name} - table {sheet_index + 1}" if multi else sheet_name

                    extracted_tables.append({
                        "file_id": table_file_id,
                        "output_ref": output_ref,
                        "row_count": row_count,
                        "columns": columns,
                        "location": location,
                        "sheet": sheet_name,
                        "index": sheet_index,
                    })
                del tables
                gc.collect()

            errors = [] if extracted_tables else ["no tables detected in any sheet"]
            status = "success" if extracted_tables else "failed"

            return IngestionResult(
                file_id=file_id,
                workspace_id=workspace_id,
                status=status,
                output_ref="",
                schema_summary={
                    "sheet_count": len(sheet_names),
                    "table_count": len(extracted_tables),
                    "sheets": sheet_names,
                },
                extracted_tables=extracted_tables,
                errors=errors,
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
