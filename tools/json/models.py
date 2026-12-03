from dataclasses import dataclass
from typing import Optional


@dataclass
class FileRef:
    file_id: str
    filename: str = ""
    file_path: Optional[str] = None
