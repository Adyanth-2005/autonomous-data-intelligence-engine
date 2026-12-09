"""Data ingestion for CSV, Excel and JSON with automatic format detection.

No column names are assumed. The loader sniffs encoding, delimiter and header,
flattens nested JSON, merges Excel sheets that share a layout, and normalises
column names into SQL-friendly snake_case while keeping the originals.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .errors import IngestionError, UnsupportedFormatError
from .store import slugify

EXTENSIONS = {
    ".csv": "csv", ".tsv": "csv", ".txt": "csv", ".dat": "csv",
    ".xlsx": "excel", ".xlsm": "excel", ".xls": "excel",
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
}
# "NA" is not in this list on purpose: it is often a real value (North America, Namibia).
# Numeric and date columns treat it as missing later, during profiling.
NA_TOKENS = ["", "N/A", "n/a", "NaN", "nan", "NULL", "null", "None", "none", "#N/A", "NaT", "#VALUE!", "#DIV/0!"]
RESERVED = {
    "select", "from", "where", "group", "order", "by", "limit", "table", "join", "on", "as", "and", "or", "not",
    "case", "when", "then", "else", "end", "union", "all", "distinct", "having", "in", "is", "null", "like",
    "between", "desc", "asc", "offset", "with", "create", "drop", "insert", "update", "delete", "into", "values",
    "set", "primary", "key", "default", "check", "column", "grant", "to", "user", "window", "over", "partition",
}


@dataclass
class IngestedData:
    name: str
    source_format: str
    tables: dict[str, pd.DataFrame]
    primary_table: str
    column_map: dict[str, dict[str, str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""

    @property
    def primary(self) -> pd.DataFrame:
        return self.tables[self.primary_table]


def clean_column_names(columns: list[Any]) -> tuple[list[str], dict[str, str]]:
    out: list[str] = []
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for i, col in enumerate(columns):
        raw = str(col).strip()
        name = raw
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
        name = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower() or f"column_{i + 1}"
        if name[0].isdigit():
            name = "c_" + name
        if name in RESERVED:
            name += "_"
        base, k = name, 2
        while name in seen:
            name = f"{base}_{k}"
            k += 1
        seen.add(name)
        out.append(name)
        mapping[name] = raw
    return out, mapping


def looks_binary(head: bytes) -> bool:
    """NUL bytes or many control characters: an executable, image, PDF ... not a text table."""
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 text has NULs by design
        return False
    if head[:4] in (b"%PDF", b"\x89PNG", b"GIF8", b"\x7fELF") or head[:3] == b"\xff\xd8\xff":
        return True
    sample = head[:8192]
    if b"\x00" in sample:
        return True
    control = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13))
    return control > 0.05 * max(1, len(sample))


def detect_format(filename: str, head: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in EXTENSIONS:
        fmt = EXTENSIONS[ext]
        if fmt != "excel" and looks_binary(head):
            raise UnsupportedFormatError(f"{filename!r} has a {ext} extension but binary content")
        return fmt
    if head[:4] == b"PK\x03\x04" or head[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "excel"
    if looks_binary(head):
        raise UnsupportedFormatError(f"{filename!r} is not CSV, Excel or JSON (binary content)")
    stripped = head.lstrip()
    if stripped[:1] in (b"[", b"{"):
        return "json"
    if stripped:
        return "csv"
    raise UnsupportedFormatError(f"cannot detect the format of {filename!r}")


def detect_encoding(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    sample = data[: 2_000_000]
    try:
        sample.decode("utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError as e:
        # A multi-byte character may be cut at the end of the sample.
        if e.start > len(sample) - 4:
            return "utf-8-sig"
    try:
        sample.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"


def detect_delimiter(text_sample: str) -> str:
    lines = [ln for ln in text_sample.splitlines()[:50] if ln.strip()]
    if not lines:
        return ","
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        pass
    best, best_score = ",", -1.0
    for d in [",", ";", "\t", "|"]:
        counts = [ln.count(d) for ln in lines]
        if not counts or max(counts) == 0:
            continue
        mode = max(set(counts), key=counts.count)
        score = counts.count(mode) / len(counts) * (1 if mode > 0 else 0) + mode * 1e-3
        if score > best_score:
            best, best_score = d, score
    return best


def _looks_numeric(cell: str) -> bool:
    return bool(re.fullmatch(r"\s*[-+]?[\d.,]+\s*", cell or ""))


def read_csv_bytes(data: bytes, warnings: list[str], details: dict[str, Any]) -> pd.DataFrame:
    encoding = detect_encoding(data)
    head_text = data[:200_000].decode(encoding, errors="replace")
    delimiter = detect_delimiter(head_text)
    first = next(csv.reader(io.StringIO(head_text.splitlines()[0] if head_text else ""), delimiter=delimiter), [])
    header: int | None = 0
    if first and all(_looks_numeric(c) for c in first):
        header = None
        warnings.append("No header row detected; generated column names")
    details.update({"encoding": encoding, "delimiter": delimiter, "header": header is not None})
    # index_col=False: pandas otherwise turns the first column(s) into the index when rows have more fields than the
    # header, which silently shifts every value one column to the left (trailing delimiters do that on every row).
    kwargs: dict[str, Any] = dict(sep=delimiter, header=header, na_values=NA_TOKENS, keep_default_na=False,
                                  skipinitialspace=True, index_col=False)
    if delimiter == ";":
        kwargs["decimal"] = ","
    try:
        df = pd.read_csv(io.BytesIO(data), encoding=encoding, low_memory=False, **kwargs)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        text, dropped, trimmed = _drop_overlong_lines(data.decode(encoding, errors="replace"), delimiter)
        df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines="skip", **kwargs)
        details["malformed_lines_skipped"] = dropped
        if dropped:
            warnings.append(f"Skipped {dropped:,} malformed lines with more values than the header has columns")
        if trimmed:
            warnings.append(f"Ignored empty trailing fields on {trimmed:,} lines")
        if not (dropped or trimmed):
            warnings.append("The file has encoding or quoting problems; it was read with a tolerant parser")
    return df


def _drop_overlong_lines(text: str, delimiter: str) -> tuple[str, int, int]:
    """Lines with more fields than the header: extra empty fields (trailing delimiters) are trimmed; lines with extra
    values are dropped and counted. Their values cannot be placed safely (usually an unquoted delimiter inside a
    text value such as `Smith, John`), and keeping the first fields would put them in the wrong columns.
    Returns (text, lines dropped, lines trimmed)."""
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
    n_fields: int | None = None
    dropped = trimmed = 0
    for row in csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True):
        if n_fields is None:
            if not row:
                continue
            n_fields = len(row)
        elif len(row) > n_fields:
            if any(cell.strip() for cell in row[n_fields:]):
                dropped += 1
                continue
            row, trimmed = row[:n_fields], trimmed + 1
        writer.writerow(row)
    return out.getvalue(), dropped, trimmed


# A workbook is a zip of XML. Real ones unpack to 5-20 times their size; a "zip bomb" unpacks a few MB to many GB and
# exhausts memory in the parser, so a workbook that would unpack past either limit is refused before it is read.
MAX_UNPACKED_BYTES = 1024 ** 3
MAX_UNPACK_RATIO = 200


def check_workbook_size(data: bytes) -> None:
    if not data.startswith(b"PK"):  # .xls is not a zip
        return
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            unpacked = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile as e:
        raise IngestionError(f"the workbook could not be opened: {e}") from e
    if unpacked > MAX_UNPACKED_BYTES or unpacked > MAX_UNPACK_RATIO * len(data):
        raise IngestionError(f"the workbook would unpack to {unpacked / 2**20:,.0f} MB from "
                             f"{len(data) / 2**20:,.1f} MB, far more than a real spreadsheet; it was not read")


def read_excel_bytes(data: bytes, warnings: list[str], details: dict[str, Any]) -> dict[str, pd.DataFrame]:
    check_workbook_size(data)
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="calamine", na_values=NA_TOKENS,
                               keep_default_na=False)
        details["excel_engine"] = "calamine"
    except Exception:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, na_values=NA_TOKENS, keep_default_na=False)
        details["excel_engine"] = "openpyxl"
    sheets = {str(k): v.dropna(how="all").dropna(axis=1, how="all") for k, v in sheets.items()}
    sheets = {k: v for k, v in sheets.items() if not v.empty}
    if not sheets:
        raise IngestionError("the workbook has no data")
    details["sheets"] = {k: int(len(v)) for k, v in sheets.items()}
    layouts = {tuple(map(str, v.columns)) for v in sheets.values()}
    if len(sheets) > 1 and len(layouts) == 1:
        merged = pd.concat([v.assign(source_sheet=k) for k, v in sheets.items()], ignore_index=True)
        warnings.append(f"Merged {len(sheets)} sheets with identical columns into one table")
        return {"__merged__": merged}
    return sheets


def _records_from_json(obj: Any) -> list[Any]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        list_values = {k: v for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)}
        if list_values:
            return max(list_values.values(), key=len)
        if obj and all(isinstance(v, list) for v in obj.values()):
            lengths = {len(v) for v in obj.values()}
            if len(lengths) == 1:
                return pd.DataFrame(obj).to_dict(orient="records")
        if obj and all(isinstance(v, dict) for v in obj.values()):
            return [{"key": k, **v} for k, v in obj.items()]
        return [obj]
    raise IngestionError("JSON must contain an object or a list of records")


def _normalize_records(records: list[Any], warnings: list[str]) -> pd.DataFrame:
    if records and not isinstance(records[0], dict):
        return pd.DataFrame({"value": records})
    df = pd.json_normalize(records, sep="_", max_level=4)
    for col in df.columns:
        sample = df[col].dropna().head(200)
        if len(sample) and sample.map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
            warnings.append(f"Column {col!r} holds nested lists; stored as JSON text")
    return df


def read_json_bytes(data: bytes, fmt: str, warnings: list[str], details: dict[str, Any]) -> pd.DataFrame:
    text = data.decode(detect_encoding(data), errors="replace")
    if fmt == "json":
        try:
            records = _records_from_json(json.loads(text))
            details["json_layout"] = "document"
            return _normalize_records(records, warnings)
        except json.JSONDecodeError:
            fmt = "jsonl"
    records = []
    bad = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if not records:
        raise IngestionError("no JSON records could be parsed")
    if bad:
        warnings.append(f"Skipped {bad} malformed JSON lines")
    details["json_layout"] = "lines"
    return _normalize_records(records, warnings)


def ingest_bytes(data: bytes, filename: str, name: str | None = None) -> IngestedData:
    if not data:
        raise IngestionError("the file is empty")
    fmt = detect_format(filename, data[:8192])
    warnings: list[str] = []
    details: dict[str, Any] = {"filename": Path(filename).name, "bytes": len(data)}
    base = slugify(name or Path(filename).stem)
    try:
        if fmt == "csv":
            raw_tables = {base: read_csv_bytes(data, warnings, details)}
        elif fmt == "excel":
            sheets = read_excel_bytes(data, warnings, details)
            raw_tables = {(base if (k == "__merged__" or len(sheets) == 1) else slugify(f"{base}_{k}")): v
                          for k, v in sheets.items()}
        else:
            raw_tables = {base: read_json_bytes(data, fmt, warnings, details)}
    except (IngestionError, UnsupportedFormatError):
        raise
    except Exception as e:
        raise IngestionError(f"could not read {filename!r} as {fmt}: {e}") from e

    tables: dict[str, pd.DataFrame] = {}
    column_map: dict[str, dict[str, str]] = {}
    for tname, df in raw_tables.items():
        df = df.dropna(how="all")
        if df.empty or df.shape[1] == 0:
            continue
        cols, mapping = clean_column_names(list(df.columns))
        df = df.copy()
        df.columns = cols
        tables[tname] = df.reset_index(drop=True)
        column_map[tname] = mapping
    if not tables:
        raise IngestionError("no rows found in the file")
    primary = max(tables, key=lambda t: len(tables[t]))
    return IngestedData(
        name=base,
        source_format=fmt,
        tables=tables,
        primary_table=primary,
        column_map=column_map,
        warnings=warnings,
        details=details,
        fingerprint=hashlib.sha256(data).hexdigest(),
    )


def ingest_file(path: str | Path, name: str | None = None) -> IngestedData:
    p = Path(path)
    if not p.exists():
        raise IngestionError(f"file not found: {p}")
    return ingest_bytes(p.read_bytes(), p.name, name)
