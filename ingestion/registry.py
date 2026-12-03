import os
from typing import Type

from ingestion.file_types.base import BaseIngestor
from ingestion.file_types.csv.csv_ingestor import CSVIngestor
from ingestion.file_types.json.json_ingestor import JSONIngestor
from ingestion.file_types.pdf.pdf_ingestor import PDFIngestor
from ingestion.file_types.txt.txt_ingestor import TXTIngestor
from ingestion.file_types.xlsx.xlsx_ingestor import XLSXIngestor

EXTENSION_REGISTRY: dict[str, Type[BaseIngestor]] = {
    ".csv": CSVIngestor,
    ".json": JSONIngestor,
    ".xlsx": XLSXIngestor,
    ".pdf": PDFIngestor,
    ".txt": TXTIngestor,
}


def get_ingestor_for(file_path: str) -> Type[BaseIngestor]:

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    ingestor_cls = EXTENSION_REGISTRY.get(ext)
    if ingestor_cls is None:
        supported = ", ".join(sorted(EXTENSION_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported file type '{ext or '<none>'}' for '{file_path}'. "
            f"Supported types: {supported}"
        )
    return ingestor_cls
