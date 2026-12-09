"""Fact registry: the single source of every number the system shows.

Numbers are computed by deterministic code (DuckDB SQL, pandas, or a model),
registered here with their provenance, and referenced by the LLM only through
placeholders such as {{F12}}. The validation agent later recomputes each fact
with an independent engine.
"""
from __future__ import annotations

import datetime as dt
import math
import re
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

AGGS = ("sum", "mean", "count", "count_distinct", "min", "max", "median", "count_null")
OPS = ("=", "!=", ">", ">=", "<", "<=", "in", "not_null", "is_null")
PLACEHOLDER_RE = re.compile(r"\{\{\s*(F\d+)\s*\}\}")


def as_float(s: pd.Series) -> pd.Series:
    """Numeric view of a column, treating booleans (numpy, nullable or object) as 1/0."""
    if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.BooleanDtype):
        return s.map({True: 1.0, False: 0.0}).astype(float)
    if s.dtype == object:
        sample = s.dropna().head(100)
        if len(sample) and sample.map(lambda v: isinstance(v, (bool, np.bool_))).all():
            return s.map({True: 1.0, False: 0.0}).astype(float)
    return pd.to_numeric(s, errors="coerce").astype(float)


def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def sql_literal(value: Any) -> str:
    """Render a Python value as a safe SQL literal (no string concatenation of user text)."""
    if value is None:
        return "NULL"
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError("non-finite literal")
        return repr(float(value))
    if isinstance(value, (pd.Timestamp, dt.datetime)):
        return f"TIMESTAMP '{pd.Timestamp(value).strftime('%Y-%m-%d %H:%M:%S')}'"
    if isinstance(value, dt.date):
        return f"TIMESTAMP '{value.isoformat()} 00:00:00'"
    return "'" + str(value).replace("'", "''") + "'"


@dataclass
class Filter:
    column: str
    op: str = "="
    value: Any = None

    def to_sql(self) -> str:
        col = quote_ident(self.column)
        if self.op == "is_null":
            return f"{col} IS NULL"
        if self.op == "not_null":
            return f"{col} IS NOT NULL"
        if self.op == "in":
            values = list(self.value or [])
            if not values:
                return "FALSE"
            return f"{col} IN ({', '.join(sql_literal(v) for v in values)})"
        return f"{col} {self.op} {sql_literal(self.value)}"

    def mask(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column]
        if self.op == "is_null":
            return s.isna()
        if self.op == "not_null":
            return s.notna()
        value = self.value
        if pd.api.types.is_datetime64_any_dtype(s) and value is not None and self.op != "in":
            value = pd.Timestamp(value)
        if self.op == "in":
            return s.isin(list(value or []))
        notna = s.notna()
        if self.op == "=":
            return notna & (s == value)
        if self.op == "!=":
            return notna & (s != value)
        if self.op == ">":
            return notna & (s > value)
        if self.op == ">=":
            return notna & (s >= value)
        if self.op == "<":
            return notna & (s < value)
        if self.op == "<=":
            return notna & (s <= value)
        raise ValueError(f"unsupported operator {self.op}")


@dataclass
class MetricSpec:
    """An aggregate that both DuckDB and pandas can evaluate independently."""

    agg: str
    column: str | None = None
    filters: list[Filter] = field(default_factory=list)

    def validate(self, columns: Iterable[str]) -> None:
        cols = set(columns)
        if self.agg not in AGGS:
            raise ValueError(f"unknown aggregation {self.agg!r}")
        if self.column is None and self.agg not in ("count",):
            raise ValueError(f"aggregation {self.agg!r} needs a column")
        if self.column is not None and self.column not in cols:
            raise ValueError(f"unknown column {self.column!r}")
        for f in self.filters:
            if f.column not in cols:
                raise ValueError(f"unknown filter column {f.column!r}")
            if f.op not in OPS:
                raise ValueError(f"unknown filter operator {f.op!r}")

    def select_expr(self) -> str:
        c = quote_ident(self.column) if self.column else None
        return {
            "sum": f"SUM(CAST({c} AS DOUBLE))",
            "mean": f"AVG(CAST({c} AS DOUBLE))",
            "count": "COUNT(*)" if c is None else f"COUNT({c})",
            "count_distinct": f"COUNT(DISTINCT {c})",
            "min": f"MIN({c})",
            "max": f"MAX({c})",
            "median": f"MEDIAN({c})",
            "count_null": f"COUNT(*) - COUNT({c})",
        }[self.agg]

    def where_sql(self) -> str:
        return " AND ".join(f.to_sql() for f in self.filters) if self.filters else ""

    def to_sql(self, table: str) -> str:
        sql = f"SELECT {self.select_expr()} AS value FROM {quote_ident(table)}"
        where = self.where_sql()
        return f"{sql} WHERE {where}" if where else sql

    def eval_pandas(self, df: pd.DataFrame) -> Any:
        frame = df
        if self.filters:
            mask = pd.Series(True, index=df.index)
            for f in self.filters:
                mask &= f.mask(df)
            frame = df[mask]
        if self.agg == "count" and self.column is None:
            return int(len(frame))
        s = frame[self.column]
        if self.agg == "count":
            return int(s.notna().sum())
        if self.agg == "count_null":
            return int(s.isna().sum())
        if self.agg == "count_distinct":
            return int(s.nunique(dropna=True))
        if s.notna().sum() == 0:
            return None
        if self.agg == "sum":
            return float(as_float(s).sum())
        if self.agg == "mean":
            return float(as_float(s).mean())
        if self.agg == "median":
            return float(as_float(s).median()) if not pd.api.types.is_datetime64_any_dtype(s) else s.median()
        if self.agg == "min":
            return s.min()
        if self.agg == "max":
            return s.max()
        raise ValueError(self.agg)

    def to_dict(self) -> dict[str, Any]:
        return {"agg": self.agg, "column": self.column, "filters": [asdict(f) for f in self.filters]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MetricSpec":
        return cls(agg=d["agg"], column=d.get("column"), filters=[Filter(**f) for f in d.get("filters", [])])


@dataclass
class Fact:
    id: str
    name: str
    value: Any
    unit: str | None = None
    description: str = ""
    agent: str = ""
    method: str = "duckdb"  # duckdb | pandas | model | derived
    sql: str | None = None
    table: str | None = None
    spec: MetricSpec | None = None
    verify_sql: str | None = None
    derived: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    verified: bool | None = None
    verification_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "name": self.name,
            "value": to_jsonable(self.value),
            "display": format_value(self.value, self.unit),
            "unit": self.unit,
            "description": self.description,
            "agent": self.agent,
            "method": self.method,
            "sql": self.sql,
            "table": self.table,
            "spec": self.spec.to_dict() if self.spec else None,
            "verify_sql": self.verify_sql,
            "derived": self.derived,
            "verified": self.verified,
            "verification_note": self.verification_note,
            "evidence": to_jsonable(self.evidence),
        }
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Fact":
        return cls(id=d["id"], name=d["name"], value=d.get("value"), unit=d.get("unit"),
                   description=d.get("description", ""), agent=d.get("agent", ""), method=d.get("method", "duckdb"),
                   sql=d.get("sql"), table=d.get("table"),
                   spec=MetricSpec.from_dict(d["spec"]) if d.get("spec") else None, verify_sql=d.get("verify_sql"),
                   derived=d.get("derived"), evidence=d.get("evidence"), verified=d.get("verified"),
                   verification_note=d.get("verification_note", ""))


def to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    return value


def format_value(value: Any, unit: str | None = None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (pd.Timestamp, dt.datetime)):
        ts = pd.Timestamp(value)
        return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if unit == "fraction" and isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
        pct = float(value) * 100  # a 0-1 rate (e.g. mean of a yes/no flag) stored as computed, shown as a percentage
        return f"{pct:,.2f}%" if abs(pct) < 1 else f"{pct:,.1f}%"
    if unit == "pp" and isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
        pts = float(value) * 100  # the difference of two 0-1 rates, in percentage points (not a relative change)
        return f"{pts:,.2f} pp" if abs(pts) < 1 else f"{pts:,.1f} pp"
    if isinstance(value, (int, np.integer)):
        text = f"{int(value):,}"
        return f"{text}%" if unit == "%" else text
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            return "n/a"
        if unit == "%":
            return f"{v:,.1f}%"
        if unit == "currency":
            return f"{v:,.2f}"
        if unit in ("rows", "count") and v.is_integer():
            return f"{int(v):,}"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        if abs(v) >= 1 or v == 0:
            return f"{v:,.2f}"
        return f"{v:.4g}"
    return str(value)


class FactRegistry:
    """Thread-safe store of facts for one analysis run."""

    def __init__(self) -> None:
        self._facts: dict[str, Fact] = {}
        self._lock = threading.Lock()
        self._counter = 0

    def add(self, name: str, value: Any, **kwargs: Any) -> Fact:
        with self._lock:
            self._counter += 1
            fid = f"F{self._counter}"
            fact = Fact(id=fid, name=name, value=_clean_number(value), **kwargs)
            self._facts[fid] = fact
            return fact

    def add_derived(self, name: str, op: str, args: list[str], **kwargs: Any) -> Fact:
        value = compute_derived(op, [self._facts[a].value for a in args])
        kwargs.setdefault("method", "derived")
        return self.add(name, value, derived={"op": op, "args": args}, **kwargs)

    def get(self, fid: str) -> Fact | None:
        return self._facts.get(fid)

    def __contains__(self, fid: str) -> bool:
        return fid in self._facts

    def __len__(self) -> int:
        return len(self._facts)

    def all(self) -> list[Fact]:
        return list(self._facts.values())

    def by_agent(self, agent: str) -> list[Fact]:
        return [f for f in self._facts.values() if f.agent == agent]

    def prompt_table(self, ids: Iterable[str] | None = None, limit: int = 60) -> str:
        facts = [self._facts[i] for i in ids if i in self._facts] if ids is not None else self.all()
        lines = [f"{f.id} | {f.description or f.name} | {format_value(f.value, f.unit)}" for f in facts[:limit]]
        return "\n".join(lines)

    def render(self, text: str) -> tuple[str, list[str]]:
        """Replace {{F#}} placeholders with formatted values. Returns (text, unknown_ids)."""
        unknown: list[str] = []

        def repl(m: re.Match[str]) -> str:
            fact = self._facts.get(m.group(1))
            if fact is None:
                unknown.append(m.group(1))
                return f"[unknown {m.group(1)}]"
            return format_value(fact.value, fact.unit)

        return PLACEHOLDER_RE.sub(repl, text), unknown

    def to_dict(self) -> dict[str, Any]:
        return {fid: f.to_dict() for fid, f in self._facts.items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FactRegistry":
        reg = cls()
        for fid, fd in d.items():
            reg._facts[fid] = Fact.from_dict(fd)
        reg._counter = max((int(f[1:]) for f in reg._facts if f[1:].isdigit()), default=0)
        return reg


def _clean_number(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def compute_derived(op: str, values: list[Any]) -> Any:
    vals = [None if v is None else float(v) for v in values]
    if any(v is None for v in vals):
        return None
    if op == "pct_change":
        old, new = vals
        return None if old == 0 else (new - old) / abs(old) * 100.0
    if op == "ratio":
        num, den = vals
        return None if den == 0 else num / den
    if op == "share":
        part, whole = vals
        return None if whole == 0 else part / whole * 100.0
    if op == "diff":
        a, b = vals
        return a - b
    if op == "skill":
        model_err, base_err = vals
        return None if base_err == 0 else (1 - model_err / base_err) * 100.0
    if op == "sum":
        return sum(vals)
    raise ValueError(f"unknown derived op {op}")


def values_match(a: Any, b: Any, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (pd.Timestamp, dt.datetime, dt.date)) or isinstance(b, (pd.Timestamp, dt.datetime, dt.date)):
        try:
            return pd.Timestamp(a) == pd.Timestamp(b)
        except Exception:
            return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
