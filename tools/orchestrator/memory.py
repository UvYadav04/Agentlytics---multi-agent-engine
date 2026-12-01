import json
import os
from datetime import datetime, timezone


_EMPTY_FACTS = {"", "none", "none.", "n/a", "na", "null", "unknown", "-"}


def _clean_fact(info: str | None) -> str:
    text = (info or "").strip()
    if not text or text.lower() in _EMPTY_FACTS:
        return ""
    return text


class LongTermMemory:
    def __init__(self, path: str = "data/memory/long_term.json"):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            self._write([])

    def remember(self, info: str) -> None:
        cleaned = _clean_fact(info)
        if not cleaned:
            return
        entries = self._read()
        if any(_clean_fact(e.get("info")) == cleaned for e in entries):
            return
        entries.append({"info": cleaned, "stored_at": datetime.now(timezone.utc).isoformat()})
        self._write(entries)

    def recall_all(self) -> list:
        seen: set[str] = set()
        out: list[str] = []
        for e in self._read():
            cleaned = _clean_fact(e.get("info"))
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out

    def _read(self) -> list:
        with open(self.path) as f:
            return json.load(f)

    def _write(self, entries: list) -> None:
        with open(self.path, "w") as f:
            json.dump(entries, f, indent=2)
