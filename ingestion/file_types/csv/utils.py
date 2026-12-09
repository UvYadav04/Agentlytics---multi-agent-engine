import csv
import os
import tempfile
from contextlib import contextmanager
from typing import Iterator, Optional

_CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
_SAMPLE_BYTES = 32 * 1024
_SAMPLE_LINES = 30
_MAX_MULTILINE_LOOKAHEAD = 20


def detect_encoding(file_path: str) -> str:
    with open(file_path, "rb") as f:
        sample = f.read(64 * 1024)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _read_sample_lines(file_path: str, encoding: str) -> list[str]:
    lines: list[str] = []
    with open(file_path, "r", encoding=encoding, errors="replace", newline=None) as f:
        total = 0
        for raw in f:
            stripped = raw.rstrip("\r\n")
            if stripped:
                lines.append(stripped)
            total += len(raw)
            if len(lines) >= _SAMPLE_LINES or total >= _SAMPLE_BYTES:
                break
    return lines


def detect_delimiter(file_path: str, encoding: Optional[str] = None) -> str:
    enc = encoding or detect_encoding(file_path)
    lines = _read_sample_lines(file_path, enc)
    if not lines:
        return ","

    best_delim: Optional[str] = None
    best_score = (-1, -1)

    for delim in _CANDIDATE_DELIMITERS:
        counts: list[int] = []
        for line in lines:
            try:
                parsed = next(csv.reader([line], delimiter=delim))
                counts.append(len(parsed))
            except csv.Error:
                counts.append(len(line.split(delim)))

        header_cols = counts[0]
        if header_cols <= 1:
            continue
        consistent = sum(1 for c in counts if c == header_cols)
        if consistent == 0:
            continue
        # Prefer high consistency across sample lines, then higher column count.
        score = (consistent, header_cols)
        if score > best_score:
            best_score = score
            best_delim = delim

    if best_delim is not None:
        return best_delim

    sample = "\n".join(lines[:10])
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_CANDIDATE_DELIMITERS)).delimiter
    except csv.Error:
        return ","


def split_resilient_line(line: str, delim: str, allow_internal_quotes: bool = False) -> list[str]:
    """Split one CSV line, preserving stray/unclosed quotes as literal characters."""
    fields: list[str] = []
    n = len(line)
    i = 0
    while i <= n:
        if i == n:
            fields.append("")
            break
        if line[i] == '"':
            j = i + 1
            buf: list[str] = []
            closed = False
            invalid_internal = False
            while j < n:
                ch = line[j]
                if ch == '"':
                    if j + 1 < n and line[j + 1] == '"':
                        buf.append('"')
                        j += 2
                        continue
                    if j + 1 == n or line[j + 1] == delim:
                        closed = True
                        j += 1
                        break
                    if not allow_internal_quotes:
                        invalid_internal = True
                        break
                    buf.append('"')
                    j += 1
                    continue
                buf.append(ch)
                j += 1
            if closed and not invalid_internal:
                fields.append("".join(buf))
                if j < n and line[j] == delim:
                    i = j + 1
                    if i == n:
                        fields.append("")
                        break
                    continue
                break

        next_d = line.find(delim, i)
        if next_d == -1:
            fields.append(line[i:])
            break
        fields.append(line[i:next_d])
        i = next_d + 1
        if i == n:
            fields.append("")
            break
    return fields


def _parse_single_line(line: str, delim: str, expected_cols: int) -> list[str]:
    try:
        parsed = next(csv.reader([line], delimiter=delim))
        if len(parsed) == expected_cols:
            return parsed
    except csv.Error:
        pass

    fields = split_resilient_line(line, delim, allow_internal_quotes=False)
    if len(fields) == expected_cols:
        return fields

    alt = split_resilient_line(line, delim, allow_internal_quotes=True)
    if len(alt) == expected_cols:
        return alt

    # Keep exact column width if row is still ragged by padding or folding overflow.
    if len(fields) < expected_cols:
        return fields + [""] * (expected_cols - len(fields))
    return fields[: expected_cols - 1] + [delim.join(fields[expected_cols - 1 :])]


def _iter_resilient_rows(
    file_path: str, delim: str, encoding: str, max_data_rows: Optional[int] = None,
) -> Iterator[list[str]]:
    with open(file_path, "r", encoding=encoding, errors="replace", newline=None) as f:
        raw_lines = (line.rstrip("\r\n") for line in f)
        header_line = next(raw_lines, None)
        if header_line is None:
            return

        try:
            header = next(csv.reader([header_line], delimiter=delim))
        except csv.Error:
            header = split_resilient_line(header_line, delim)
        expected_cols = len(header)
        yield header

        emitted = 0
        pending: list[str] = []

        def _flush_pending() -> Iterator[list[str]]:
            nonlocal pending, emitted
            if not pending:
                return
            # Try joining buffered lines if they formed a valid multiline quoted record.
            if len(pending) > 1:
                joined = "\n".join(pending)
                try:
                    parsed = next(csv.reader([joined], delimiter=delim))
                    if len(parsed) == expected_cols:
                        pending.clear()
                        emitted += 1
                        yield parsed
                        return
                except csv.Error:
                    pass
            for raw in pending:
                if max_data_rows is not None and emitted >= max_data_rows:
                    break
                emitted += 1
                yield _parse_single_line(raw, delim, expected_cols)
            pending.clear()

        for line in raw_lines:
            if max_data_rows is not None and emitted >= max_data_rows:
                break

            if not pending:
                # Fast path: single clean line with balanced quotes matching expected column count.
                if line.count('"') % 2 == 0:
                    try:
                        parsed = next(csv.reader([line], delimiter=delim))
                        if len(parsed) == expected_cols:
                            emitted += 1
                            yield parsed
                            continue
                    except csv.Error:
                        pass
                    emitted += 1
                    yield _parse_single_line(line, delim, expected_cols)
                    continue

                # Odd quote count: check if line already splits into expected_cols on its own
                # before treating it as the start of a multiline quoted cell.
                if len(split_resilient_line(line, delim, allow_internal_quotes=False)) == expected_cols:
                    emitted += 1
                    yield _parse_single_line(line, delim, expected_cols)
                    continue

                if line:
                    pending.append(line)
                    continue

                emitted += 1
                yield _parse_single_line(line, delim, expected_cols)
            else:
                # If the next line already parses as a complete row on its own, pending was a stray quote, not multiline.
                try:
                    standalone = next(csv.reader([line], delimiter=delim))
                except csv.Error:
                    standalone = []
                if len(standalone) == expected_cols and line.count('"') % 2 == 0:
                    yield from _flush_pending()
                    emitted += 1
                    yield standalone
                    continue
                if line.count('"') % 2 == 1 and len(split_resilient_line(line, delim)) == expected_cols:
                    yield from _flush_pending()
                    emitted += 1
                    yield _parse_single_line(line, delim, expected_cols)
                    continue

                pending.append(line)
                joined = "\n".join(pending)
                try:
                    parsed = next(csv.reader([joined], delimiter=delim))
                    if len(parsed) == expected_cols and joined.count('"') % 2 == 0:
                        pending.clear()
                        emitted += 1
                        yield parsed
                        continue
                    if len(parsed) > expected_cols or len(pending) >= _MAX_MULTILINE_LOOKAHEAD:
                        yield from _flush_pending()
                except csv.Error:
                    if len(pending) >= _MAX_MULTILINE_LOOKAHEAD:
                        yield from _flush_pending()

        if pending:
            yield from _flush_pending()


@contextmanager
def normalized_csv_tempfile(
    file_path: str, delim: str, encoding: str, max_data_rows: Optional[int] = None,
) -> Iterator[str]:
    """Stream-repair dirty CSV rows into a temporary RFC-4180 CSV file."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", encoding="utf-8", newline="", delete=False,
    )
    tmp_path = tmp.name
    try:
        writer = csv.writer(tmp, delimiter=delim, quoting=csv.QUOTE_MINIMAL)
        for row in _iter_resilient_rows(file_path, delim, encoding, max_data_rows=max_data_rows):
            writer.writerow(row)
        tmp.close()
        yield tmp_path
    finally:
        try:
            if not tmp.closed:
                tmp.close()
        except Exception:
            pass
        try:
            os.remove(tmp_path)
        except OSError:
            pass
