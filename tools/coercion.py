import json
from typing import Annotated, Any, Optional

from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic_core import core_schema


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


def _make_coerced_list_type(inner_type: Any, validator_fn: Any, name: str):
    """Build a Pydantic custom type so autogen_core strips only the outer Annotated description."""

    class _CoercedType:
        @classmethod
        def __get_pydantic_core_schema__(cls, _src: Any, handler: GetCoreSchemaHandler):
            return core_schema.no_info_before_validator_function(
                validator_fn,
                handler.generate_schema(inner_type),
            )

        @classmethod
        def __get_pydantic_json_schema__(cls, cs: core_schema.CoreSchema, handler: GetJsonSchemaHandler):
            return handler(cs)

    _CoercedType.__name__ = name
    return _CoercedType


_RawCoercedList = _make_coerced_list_type(list, _coerce_list, "_RawCoercedList")
_RawCoercedStrList = _make_coerced_list_type(list[str], _coerce_str_list, "_RawCoercedStrList")
_RawCoercedDictList = _make_coerced_list_type(list[dict], _coerce_list, "_RawCoercedDictList")


# Note: autogen_core._function_utils.type2description requires Annotated __metadata__[0] to be a str
# and placed on the outer type (not inside Optional[...]).
ExactFileId = Annotated[str, "Exact file_id string (never a filename)"]
OptionalExactFileId = Annotated[Optional[str], "Optional exact file_id string (never a filename)"]
ExactConnectionId = Annotated[str, "Exact connection_id string (never a connection or database name)"]
OptionalExactConnectionId = Annotated[Optional[str], "Optional exact connection_id string (never a connection or database name)"]
ExactChunkId = Annotated[str, "Exact chunk_id string returned by document search"]
ExactTableRef = Annotated[str, "Exact table_ref string returned by document table tools"]

CoercedList = Annotated[_RawCoercedList, "List of items"]
CoercedStrList = Annotated[_RawCoercedStrList, "List of strings"]
CoercedFileIdList = Annotated[_RawCoercedStrList, "List of exact file_id strings (never filenames)"]
OptionalCoercedFileIdList = Annotated[
    Optional[_RawCoercedStrList],
    "Optional list of exact file_id strings (never filenames)",
]
CoercedColumnList = Annotated[_RawCoercedStrList, "List of exact column names"]
OptionalCoercedColumnList = Annotated[
    Optional[_RawCoercedStrList],
    "Optional list of exact column names",
]
CoercedDictList = Annotated[_RawCoercedDictList, "List of specification objects"]
