import codecs
import os
import uuid
from typing import Callable, Optional

from ingestion.errors import is_size_related_error
from ingestion.file_types.base import BaseIngestor
from ingestion.file_types.pdf.chunker import BaseChunker, DoclingChunker
from ingestion.file_types.txt.utils import convert_document
from ingestion.models import IngestionResult
from vectordb.schema import ChunkRecord


class TXTIngestor(BaseIngestor):
    def __init__(self, storage=None, vector_store=None, chunker: BaseChunker = None):
        super().__init__(storage=storage, vector_store=vector_store)
        self.chunker = chunker or DoclingChunker()
        self.errors = []

    def validate(self, file_path: str) -> bool:
        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            self.errors = ["file does not exist or is empty"]
            return False
        try:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    if b"\x00" in chunk:
                        self.errors = ["file appears to be binary, not plain text"]
                        return False
                    if decoder.decode(chunk).strip():
                        self.errors = []
                        return True
            if decoder.decode(b"", final=True).strip():
                self.errors = []
                return True
            self.errors = ["file contains no readable text"]
            return False
        except Exception as exc:
            self.errors = [str(exc)]
            return False

    def extract_metadata(self, file_path: str) -> dict:
        document, _ = convert_document(file_path)
        return {"char_count": len(document.export_to_text())}

    def ingest(
        self, file_path: str, workspace_id: str, file_id: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> IngestionResult:
        try:
            document, errors = convert_document(file_path)

            if self.vector_store is None:
                raise RuntimeError("no vector store provided")

            char_count = len(document.export_to_text())
            chunks = self.chunker.chunk_document(document)
            chunk_records = [
                ChunkRecord(
                    chunk_id=f"{file_id}_{chunk.chunk_index}_{uuid.uuid4().hex[:8]}",
                    file_id=file_id,
                    workspace_id=workspace_id,
                    text=chunk.text,
                    metadata={"page": chunk.page, "chunk_index": chunk.chunk_index, "section": chunk.section},
                )
                for chunk in chunks
            ]
            del document, chunks

            if chunk_records:
                try:
                    self.vector_store.upsert(chunk_records)
                except Exception as exc:
                    return IngestionResult(
                        file_id=file_id,
                        workspace_id=workspace_id,
                        status="failed",
                        output_ref="",
                        schema_summary={},
                        errors=[f"Failed to index in the vector store: {exc}"],
                        error_kind="vector_store_size_exceeded" if is_size_related_error(exc) else None,
                    )

            status = "success" if not errors else "partial"

            return IngestionResult(
                file_id=file_id,
                workspace_id=workspace_id,
                status=status,
                output_ref=f"workspace_{workspace_id}",
                schema_summary={"char_count": char_count},
                chunk_count=len(chunk_records),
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
