import os
from typing import Callable, Optional

import pandas as pd

from ingestion.file_types.base import SingleTableIngestor
from ingestion.file_types.csv.utils import (
    detect_delimiter,
    detect_encoding,
    normalized_csv_tempfile,
)
from ingestion.models import IngestionResult

STREAM_CSV_THRESHOLD_BYTES = 20 * 1024 * 1024


def _arrow_type_to_dtype_str(arrow_type) -> str:
    try:
        import numpy as np

        return str(np.dtype(arrow_type.to_pandas_dtype()))
    except Exception:
        return str(arrow_type)


def _has_embedded_newlines(df: pd.DataFrame) -> bool:
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col].dtype):
            if df[col].astype(str).str.contains(r"[\r\n]", regex=True).any():
                return True
    return False


class CSVIngestor(SingleTableIngestor):
    def _read_dataframe(self, file_path: str, nrows: Optional[int] = None) -> pd.DataFrame:
        enc = detect_encoding(file_path)
        delim = detect_delimiter(file_path, encoding=enc)
        try:
            df = pd.read_csv(file_path, sep=delim, encoding=enc, nrows=nrows)
        except pd.errors.ParserError:
            df = None

        if df is not None:
            # If two+ stray quotes paired across rows, pandas silently merges rows into cells with newlines.
            if nrows is None and _has_embedded_newlines(df):
                with normalized_csv_tempfile(file_path, delim=delim, encoding=enc) as clean_path:
                    df_clean = pd.read_csv(clean_path, sep=delim, encoding="utf-8")
                if len(df_clean) > len(df):
                    return df_clean
            return df

        with normalized_csv_tempfile(file_path, delim=delim, encoding=enc, max_data_rows=nrows) as clean_path:
            return pd.read_csv(clean_path, sep=delim, encoding="utf-8", nrows=nrows)

    def _metadata_extra(self, file_path: str) -> dict:
        enc = detect_encoding(file_path)
        return {"delimiter": detect_delimiter(file_path, encoding=enc), "encoding": enc}

    def ingest(
        self, file_path: str, workspace_id: str, file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        root_dir = getattr(self.storage, "root_dir", None)
        if (
            root_dir
            and os.path.isfile(file_path)
            and os.path.getsize(file_path) > STREAM_CSV_THRESHOLD_BYTES
        ):
            enc = detect_encoding(file_path)
            delim = detect_delimiter(file_path, encoding=enc)
            try:
                return self._stream_to_parquet(file_path, root_dir, workspace_id, file_id, delim=delim)
            except Exception:
                try:
                    with normalized_csv_tempfile(file_path, delim=delim, encoding=enc) as clean_path:
                        return self._stream_to_parquet(
                            clean_path, root_dir, workspace_id, file_id, delim=delim,
                        )
                except Exception:
                    # Fall back to pandas path for unusual dialects.
                    pass
        return super().ingest(file_path, workspace_id, file_id, progress_callback=progress_callback)

    def _stream_to_parquet(
        self, file_path: str, root_dir: str, workspace_id: str, file_id: str,
        *, delim: Optional[str] = None,
    ) -> IngestionResult:
        import duckdb
        import pyarrow.parquet as pq

        rel_path = f"{workspace_id}/{file_id}.parquet"
        full_path = os.path.join(root_dir, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        if delim is None:
            delim = detect_delimiter(file_path)

        con = duckdb.connect(":memory:")
        try:
            con.execute("SET memory_limit = '512MB'")
            con.execute("SET threads = 2")
            out_sql = full_path.replace("'", "''")
            con.execute(
                f"COPY (SELECT * FROM read_csv(?, delim=?, header=true, normalize_names=false, sample_size=-1)) "
                f"TO '{out_sql}' (FORMAT PARQUET)",
                [file_path, delim],
            )
        finally:
            con.close()

        metadata = pq.read_metadata(full_path)
        schema = pq.read_schema(full_path)
        columns = [field.name for field in schema]
        dtypes = {field.name: _arrow_type_to_dtype_str(field.type) for field in schema}

        return IngestionResult(
            file_id=file_id,
            workspace_id=workspace_id,
            status="success",
            output_ref=file_id,
            schema_summary={"columns": columns, "dtypes": dtypes},
            row_count=int(metadata.num_rows),
        )
