import json
from typing import Annotated, Any

from pydantic import BeforeValidator


def _coerce_list(value: Any) -> Any:
    if value is None or isinstance(value, list):
        return value
    if isinstance(value, tuple | set):
        return list(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
        return [value]
    return value


def _coerce_str_list(value: Any) -> Any:
    coerced = _coerce_list(value)
    if isinstance(coerced, list):
        return [str(item) if not isinstance(item, str) else item for item in coerced]
    return coerced


# Note: autogen_core._function_utils.type2description requires Annotated __metadata__[0] to be a str.
CoercedList = Annotated[list, "List of items", BeforeValidator(_coerce_list)]
CoercedStrList = Annotated[list[str], "List of string IDs or names", BeforeValidator(_coerce_str_list)]
CoercedDictList = Annotated[list[dict], "List of specification objects", BeforeValidator(_coerce_list)]
