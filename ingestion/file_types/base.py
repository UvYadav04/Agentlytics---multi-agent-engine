import os
from abc import ABC, abstractmethod
from typing import Callable, Optional

import pandas as pd

from ingestion.models import IngestionResult
from ingestion.storage.base import BaseObjectStore
from vectordb.base import BaseVectorStore


def infer_dtypes(df: pd.DataFrame) -> dict:
    return {col: str(dtype) for col, dtype in df.dtypes.items()}


class BaseIngestor(ABC):

    def __init__(
        self,
        storage: Optional[BaseObjectStore] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ) -> None:
        self.storage = storage
        self.vector_store = vector_store

    @abstractmethod
    def validate(self, file_path: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def extract_metadata(self, file_path: str) -> dict:
        raise NotImplementedError

    @abstractmethod
    def ingest(
        self, file_path: str, workspace_id: str, file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        raise NotImplementedError


class SingleTableIngestor(BaseIngestor):
    def _read_dataframe(self, file_path: str, nrows: Optional[int] = None) -> pd.DataFrame:
        raise NotImplementedError

    def _postprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def _metadata_extra(self, file_path: str) -> dict:
        return {}

    def validate(self, file_path: str) -> bool:
        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            return False
        try:
            df = self._read_dataframe(file_path, nrows=5)
            return len(df.columns) > 0
        except Exception:
            return False

    def extract_metadata(self, file_path: str) -> dict:
        df = self._read_dataframe(file_path, nrows=50)
        return {
            "columns": list(df.columns),
            "dtypes": infer_dtypes(df),
            **self._metadata_extra(file_path),
        }

    def ingest(
        self, file_path: str, workspace_id: str, file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        try:
            df = self._postprocess(self._read_dataframe(file_path))

            if self.storage is None:
                raise RuntimeError("no storage backend provided")

            self.storage.write(df, f"{workspace_id}/{file_id}.parquet")
            columns = list(df.columns)
            dtypes = infer_dtypes(df)
            row_count = len(df)
            del df

            return IngestionResult(
                file_id=file_id,
                workspace_id=workspace_id,
                status="success",
                output_ref=file_id,
                schema_summary={"columns": columns, "dtypes": dtypes},
                row_count=row_count,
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
