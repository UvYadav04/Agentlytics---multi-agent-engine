import datetime
import math
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


def _is_null_scalar(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return type(value) is float and math.isnan(value)


def normalize_mixed_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce mixed-type object columns so PyArrow Parquet conversion does not fail."""
    object_cols = [col for col in df.columns if df[col].dtype == object]
    if not object_cols:
        return df

    updates: dict[Any, Any] = {}
    for col in object_cols:
        series = df[col]
        seen_types: set[type] = set()
        for value in series:
            if _is_null_scalar(value):
                continue
            seen_types.add(type(value))
            if len(seen_types) > 2:
                break

        if len(seen_types) <= 1:
            continue

        if seen_types == {int, float}:
            updates[col] = pd.to_numeric(series)
        elif seen_types == {datetime.date, datetime.datetime}:
            updates[col] = pd.to_datetime(series)
        else:
            updates[col] = pd.Series(
                [None if _is_null_scalar(v) else str(v) for v in series],
                index=df.index,
                dtype=object,
            )

    if not updates:
        return df

    df = df.copy(deep=False)
    for col, new_col in updates.items():
        df[col] = new_col
    return df


def dedupe_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.duplicated().any():
        counts: dict = {}
        new_columns = []
        for col in df.columns:
            if col not in counts:
                counts[col] = 0
                new_columns.append(col)
            else:
                counts[col] += 1
                new_columns.append(f"{col}__{counts[col]}")
        df = df.copy()
        df.columns = new_columns
    return df


class BaseObjectStore(ABC):
    @abstractmethod
    def write(self, data: Any, path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def read(self, ref: str) -> Any:
        raise NotImplementedError

    @abstractmethod
    def exists(self, ref: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def delete(self, ref: str) -> None:
        raise NotImplementedError
