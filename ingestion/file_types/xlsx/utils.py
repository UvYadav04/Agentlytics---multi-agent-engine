from collections.abc import Iterator
from typing import Optional

import openpyxl
import pandas as pd
from openpyxl.utils.cell import range_boundaries
from openpyxl.worksheet._reader import WorkSheetParser

MIN_TABLE_ROWS = 2
MIN_TABLE_COLS = 1
_EMPTY_ROW: tuple = ()


def load_sheets(file_path: str) -> dict:
    """Load all sheets into memory; prefer iter_sheets() for large workbooks."""
    return dict(iter_sheets(file_path))


def iter_sheets(file_path: str) -> Iterator[tuple[str, list]]:
    """Stream one sheet grid at a time using openpyxl read_only mode."""
    workbook = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    try:
        for name in workbook.sheetnames:
            yield name, _sheet_grid(workbook[name], workbook)
    finally:
        workbook.close()


def has_valid_table(file_path: str) -> tuple[bool, list[str]]:
    """Check whether the workbook contains at least one table, stopping early."""
    workbook = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    try:
        if not workbook.sheetnames:
            return False, ["workbook has no sheets"]

        for name in workbook.sheetnames:
            worksheet = workbook[name]
            if _worksheet_has_table(worksheet, workbook):
                return True, []

        return False, ["no tables detected in any sheet"]
    finally:
        workbook.close()


def _worksheet_has_table(worksheet, workbook) -> bool:
    prev_nonblank_row: Optional[int] = None
    streak = 0
    rows_iter, get_merged = _open_row_stream(worksheet, workbook)

    for row_idx, row_values in rows_iter:
        if not row_values:
            continue
        if prev_nonblank_row is not None and row_idx == prev_nonblank_row + 1:
            streak += 1
        else:
            streak = 1
        prev_nonblank_row = row_idx
        if streak >= MIN_TABLE_ROWS:
            return True

    # Fallback for single-row-with-vertical-merge sheets where merged cells create data rows.
    if get_merged():
        return bool(detect_tables(_sheet_grid(worksheet, workbook)))
    return False


def _open_row_stream(worksheet, workbook):
    """Return (iterator of (1-based row_idx, trimmed_row), merged_ranges_callable)."""
    if hasattr(worksheet, "_get_source"):
        merged_holder: dict = {"ranges": []}

        def _stream():
            with worksheet._get_source() as src:
                parser = WorkSheetParser(
                    src,
                    worksheet._shared_strings,
                    data_only=workbook.data_only,
                    epoch=workbook.epoch,
                    date_formats=workbook._date_formats,
                    timedelta_formats=workbook._timedelta_formats,
                )
                for row_idx, cells in parser.parse():
                    yield row_idx, _sparse_cells_to_trimmed_row(cells)
                merged_obj = getattr(parser, "merged_cells", None)
                if merged_obj is not None:
                    merged_holder["ranges"] = list(getattr(merged_obj, "mergeCell", None) or [])

        return _stream(), lambda: merged_holder["ranges"]

    def _fallback_stream():
        for row_idx, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
            yield row_idx, _trim_row(row)

    merged_ranges = list(getattr(getattr(worksheet, "merged_cells", None), "ranges", None) or [])
    return _fallback_stream(), lambda: merged_ranges


def _sparse_cells_to_trimmed_row(cells: list[dict]) -> list:
    if not cells:
        return []
    last_nonblank_col = 0
    for cell in cells:
        if not _is_blank_cell(cell["value"]) and cell["column"] > last_nonblank_col:
            last_nonblank_col = cell["column"]
    if last_nonblank_col == 0:
        return []
    row = [None] * last_nonblank_col
    for cell in cells:
        col = cell["column"]
        if col <= last_nonblank_col:
            row[col - 1] = cell["value"]
    return row


def _trim_row(row) -> list:
    row_list = list(row)
    while row_list and _is_blank_cell(row_list[-1]):
        row_list.pop()
    return row_list


def _sheet_grid(worksheet, workbook=None) -> list:
    if workbook is None:
        workbook = getattr(worksheet, "parent", None)
    grid: list = []
    rows_iter, get_merged = _open_row_stream(worksheet, workbook)

    for row_idx, row_values in rows_iter:
        if not row_values:
            continue
        if row_idx - 1 > len(grid):
            grid.extend([_EMPTY_ROW] * (row_idx - 1 - len(grid)))
        if row_idx - 1 == len(grid):
            grid.append(row_values)
        else:
            grid[row_idx - 1] = row_values

    for merged_range in get_merged():
        _fill_merged_range(grid, merged_range)
    return grid


def _merged_bounds(merged_range) -> tuple[int, int, int, int]:
    ref = getattr(merged_range, "ref", None)
    if ref:
        min_col, min_row, max_col, max_row = range_boundaries(ref)
        return min_row, min_col, max_row, max_col
    return merged_range.min_row, merged_range.min_col, merged_range.max_row, merged_range.max_col


def _fill_merged_range(grid: list, merged_range) -> None:
    min_row, min_col, max_row, max_col = _merged_bounds(merged_range)
    if min_row - 1 >= len(grid):
        return
    top_row = grid[min_row - 1]
    if min_col - 1 >= len(top_row):
        return
    value = top_row[min_col - 1]
    if _is_blank_cell(value):
        return

    if max_row > len(grid):
        grid.extend([_EMPTY_ROW] * (max_row - len(grid)))

    for row in range(min_row - 1, max_row):
        row_values = grid[row]
        if not isinstance(row_values, list):
            row_values = []
            grid[row] = row_values
        if len(row_values) < max_col:
            row_values.extend([None] * (max_col - len(row_values)))
        for col in range(min_col - 1, max_col):
            row_values[col] = value


def detect_tables(grid: list) -> list:
    tables = []
    for row_start, row_end in _nonblank_ranges(grid):
        row_block = grid[row_start:row_end]
        max_cols = max((len(row) for row in row_block), default=0)
        if max_cols == 0:
            continue
        col_has_data = [False] * max_cols
        for row in row_block:
            for col_idx, cell in enumerate(row):
                if not col_has_data[col_idx] and not _is_blank_cell(cell):
                    col_has_data[col_idx] = True

        for col_start, col_end in _true_ranges(col_has_data):
            table = _table_from_slice(
                row_block, anchor_row=row_start, anchor_col=col_start, col_end=col_end,
            )
            if table is not None:
                tables.append(table)
    return tables


def _true_ranges(flags: list[bool]) -> list[tuple[int, int]]:
    ranges = []
    start = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            ranges.append((start, i))
            start = None
    if start is not None:
        ranges.append((start, len(flags)))
    return ranges


def _nonblank_ranges(sequences: list) -> list:
    ranges = []
    start = None
    for i, seq in enumerate(sequences):
        blank = _is_blank_sequence(seq)
        if not blank and start is None:
            start = i
        elif blank and start is not None:
            ranges.append((start, i))
            start = None
    if start is not None:
        ranges.append((start, len(sequences)))
    return ranges


def _is_blank_sequence(seq) -> bool:
    return all(_is_blank_cell(cell) for cell in seq)


def _is_blank_cell(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _slice_row(row, col_start: int, col_end: int) -> list:
    width = col_end - col_start
    if len(row) <= col_start:
        return [None] * width
    sliced = list(row[col_start:col_end])
    if len(sliced) < width:
        sliced.extend([None] * (width - len(sliced)))
    return sliced


def _is_blank_slice(row, col_start: int, col_end: int) -> bool:
    if len(row) <= col_start:
        return True
    end = min(col_end, len(row))
    return all(_is_blank_cell(row[i]) for i in range(col_start, end))


def _table_from_slice(row_block: list, anchor_row: int, anchor_col: int, col_end: int):
    if len(row_block) < MIN_TABLE_ROWS:
        return None

    columns = _column_names(_slice_row(row_block[0], anchor_col, col_end))
    if len(columns) < MIN_TABLE_COLS:
        return None

    data_rows = [
        _slice_row(row, anchor_col, col_end)
        for row in row_block[1:]
        if not _is_blank_slice(row, anchor_col, col_end)
    ]
    if not data_rows:
        return None

    dataframe = pd.DataFrame(data_rows, columns=columns)
    del data_rows
    return {"dataframe": dataframe, "anchor_row": anchor_row, "anchor_col": anchor_col}


def _column_names(header: list) -> list:
    seen: dict = {}
    names = []
    for i, cell in enumerate(header):
        base = str(cell).strip() if not _is_blank_cell(cell) else f"column_{i + 1}"
        if base in seen:
            seen[base] += 1
            base = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
        names.append(base)
    return names
