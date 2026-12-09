"""Automatic dataset profiling and schema identification.

Column meaning is inferred from the values, never from hardcoded names:
money and percentage strings, dates in many formats, booleans, identifiers,
categories, free text and PII. On top of the column view it finds the primary
time column and its frequency, the main business measure, exact arithmetic
relationships between columns (c = a x b), category hierarchies and strong
correlations.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

CURRENCY_RE = re.compile(r"[$€£₹¥]|\b(?:USD|EUR|GBP|INR|JPY|AUD|CAD|CHF|CNY|Rs)\b\.?", re.IGNORECASE)
NUMBERISH_RE = re.compile(r"^\(?[-+]?\(?\s*(?:[$€£₹¥]|[A-Za-z]{2,3}\.?)?\s*[-+]?[\d.,]*\d[\d.,]*\s*%?\s*(?:[A-Za-z]{2,3})?\)?$")
THOUSANDS_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
DECIMAL_COMMA_RE = re.compile(r"^[^\d]*-?\d+,\d{1,2}[^\d]*$")
DATE_HINT_RE = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    r"|^\d{1,2}[ -]?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}",
    re.IGNORECASE,
)
CODE_RE = re.compile(r"^[A-Za-z]{1,6}[-_ /]?\d{3,}[A-Za-z0-9-]*$")
# Tokens that mean "missing" inside numeric/date columns. "NA" is deliberately not treated as
# missing at read time because it is often a real code (e.g. North America).
SOFT_NA = {"na", "n.a.", "n/a", "-", "--", "—", "none", "null", "nan", "nat", "missing", "#n/a", "?"}
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
PHONE_RE = re.compile(r"^\+?[\d\s().-]{7,20}$")
URL_RE = re.compile(r"^https?://", re.IGNORECASE)
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False, "y": True, "n": False,
               "t": True, "f": False}
DATE_FORMATS = [
    "ISO8601", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%Y/%m/%d",
    "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d-%m-%Y %H:%M",
    "%m/%d/%Y %I:%M %p", "%m/%d/%Y %I:%M:%S %p", "%d %b %Y", "%b %d, %Y", "%d-%b-%Y", "%d %B %Y", "%B %d, %Y",
    "%d-%b-%y", "%d/%m/%y", "%m/%d/%y",
]
ID_NAME_HINTS = {"id", "key", "code", "no", "num", "sku", "zip", "zipcode", "postcode", "uuid", "guid"}
FREQ_TRUNC = {"h": "hour", "D": "day", "W-MON": "week", "MS": "month", "QS": "quarter", "YS": "year"}
FREQ_SEASON = {"h": 24, "D": 7, "W-MON": 52, "MS": 12, "QS": 4, "YS": 1}
FREQ_LABEL = {"h": "hourly", "D": "daily", "W-MON": "weekly", "MS": "monthly", "QS": "quarterly", "YS": "yearly"}
FREQ_UNIT = FREQ_TRUNC  # for labels: "per day", "next 28 days"


def period_word(freq: str | None) -> str:
    """"D" -> "days", "MS" -> "months"; unknown -> "periods"."""
    return FREQ_UNIT.get(freq or "", "period") + "s"


@dataclass
class ColumnProfile:
    name: str
    original_name: str
    dtype: str
    semantic_type: str
    role: str
    n_missing: int
    missing_pct: float
    n_unique: int
    unique_ratio: float
    sample_values: list[Any] = field(default_factory=list)
    top_values: list[tuple[Any, int]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    pii: bool = False
    conversion: dict[str, Any] | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        from .facts import to_jsonable

        return to_jsonable(asdict(self))


@dataclass
class Relationship:
    target: str
    kind: str
    inputs: list[str]
    formula: str
    match_pct: float

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        cols = [df[c].astype(float) for c in self.inputs]
        if self.kind == "product":
            return cols[0] * cols[1]
        if self.kind == "sum":
            return cols[0] + cols[1]
        if self.kind == "difference":
            return cols[0] - cols[1]
        if self.kind == "product_discount":
            return cols[0] * cols[1] * (1 - cols[2])
        raise ValueError(self.kind)


@dataclass
class DatasetProfile:
    table: str
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile]
    time_column: str | None = None
    time_native_freq: str | None = None
    analysis_freq: str | None = None
    time_start: str | None = None
    time_end: str | None = None
    primary_measure: str | None = None
    relationships: list[Relationship] = field(default_factory=list)
    hierarchies: list[tuple[str, str]] = field(default_factory=list)
    correlations: list[tuple[str, str, float]] = field(default_factory=list)
    domain: str = "unknown"
    domain_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def by_role(self, role: str) -> list[str]:
        return [c.name for c in self.columns if c.role == role]

    @property
    def measures(self) -> list[str]:
        return self.by_role("measure")

    @property
    def dimensions(self) -> list[str]:
        return self.by_role("dimension")

    @property
    def identifiers(self) -> list[str]:
        return self.by_role("identifier")

    @property
    def flags(self) -> list[str]:
        return self.by_role("flag")

    @property
    def season_length(self) -> int:
        return FREQ_SEASON.get(self.analysis_freq or "", 1)

    @property
    def trunc_unit(self) -> str | None:
        return FREQ_TRUNC.get(self.analysis_freq or "")

    def summary_text(self, max_cols: int = 40) -> str:
        lines = [f"Table `{self.table}`: {self.n_rows:,} rows x {self.n_cols} columns."]
        if self.time_column:
            lines.append(f"Time column `{self.time_column}` from {self.time_start} to {self.time_end} "
                         f"(native grain {self.time_native_freq}, analysed {FREQ_LABEL.get(self.analysis_freq or '', '?')}).")
        if self.primary_measure:
            lines.append(f"Primary measure: `{self.primary_measure}`.")
        lines.append("Columns:")
        for c in self.columns[:max_cols]:
            samples = ", ".join(str(v)[:30] for v in c.sample_values[:4])
            extra = f" {c.description}" if c.description else ""
            lines.append(f"- {c.name} [{c.semantic_type}, {c.role}] missing {c.missing_pct:.1f}%,"
                         f" {c.n_unique:,} distinct; e.g. {samples}.{extra}")
        if self.relationships:
            lines.append("Exact relationships: " + "; ".join(r.formula for r in self.relationships))
        if self.hierarchies:
            lines.append("Hierarchies: " + "; ".join(f"{p} > {c}" for p, c in self.hierarchies))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        from .facts import to_jsonable

        d = asdict(self)
        d["columns"] = [c.to_dict() for c in self.columns]
        d["measures"] = self.measures
        d["dimensions"] = self.dimensions
        d["identifiers"] = self.identifiers
        d["flags"] = self.flags
        d["season_length"] = self.season_length
        return to_jsonable(d)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DatasetProfile":
        cols = []
        for c in d["columns"]:
            c = dict(c)
            c["top_values"] = [tuple(x) for x in c.get("top_values", [])]
            cols.append(ColumnProfile(**c))
        return cls(
            table=d["table"], n_rows=d["n_rows"], n_cols=d["n_cols"], columns=cols,
            time_column=d.get("time_column"), time_native_freq=d.get("time_native_freq"),
            analysis_freq=d.get("analysis_freq"), time_start=d.get("time_start"), time_end=d.get("time_end"),
            primary_measure=d.get("primary_measure"),
            relationships=[Relationship(**r) for r in d.get("relationships", [])],
            hierarchies=[tuple(h) for h in d.get("hierarchies", [])],
            correlations=[tuple(c) for c in d.get("correlations", [])],
            domain=d.get("domain", "unknown"), domain_reason=d.get("domain_reason", ""),
            warnings=d.get("warnings", []),
        )


# --------------------------------------------------------------------------- conversion helpers

def _sample(s: pd.Series, n: int = 5000) -> pd.Series:
    s = s.dropna()
    if len(s) <= n:
        return s
    head = s.iloc[: n // 2]
    rest = s.iloc[n // 2:].sample(n - n // 2, random_state=0)
    return pd.concat([head, rest])


def parse_numeric(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Parse money/percent/thousand-separated strings into floats."""
    s = values.astype(str).str.strip()
    sample = s.head(20000)
    thousands_hits = sample.str.contains(THOUSANDS_RE).mean()
    decimal_comma_hits = sample.str.match(DECIMAL_COMMA_RE).mean()
    decimal_comma = decimal_comma_hits > 0.2 and decimal_comma_hits > thousands_hits
    has_currency = s.str.contains(CURRENCY_RE)
    has_pct = s.str.endswith("%")
    negative_paren = s.str.match(r"^\(.*\)$")
    cleaned = s.str.replace(CURRENCY_RE, "", regex=True).str.replace(r"[\s%()]", "", regex=True)
    if decimal_comma:
        cleaned = cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        cleaned = cleaned.str.replace(",", "", regex=False)
    num = pd.to_numeric(cleaned, errors="coerce")
    num = num.where(~negative_paren, -num)
    info = {
        "currency_pct": float(has_currency.mean() * 100),
        "percent_pct": float(has_pct.mean() * 100),
        "decimal_comma": bool(decimal_comma),
    }
    return num.astype(float), info


def parse_datetime(values: pd.Series) -> tuple[pd.Series, str | None]:
    s = values.astype(str).str.strip()
    sample = _sample(s, 3000)
    best_fmt, best_ratio = None, 0.0
    for fmt in DATE_FORMATS:
        try:
            parsed = pd.to_datetime(sample, format=fmt, errors="coerce", utc=fmt == "ISO8601")
        except (ValueError, TypeError):
            continue
        ratio = float(parsed.notna().mean())
        if ratio > best_ratio + 1e-9:
            best_fmt, best_ratio = fmt, ratio
        if ratio >= 0.999:
            break
    if best_fmt is None or best_ratio < 0.9:
        try:
            parsed = pd.to_datetime(sample, format="mixed", errors="coerce", utc=True)
            if parsed.notna().mean() >= 0.95:
                best_fmt = "mixed"
        except (ValueError, TypeError):
            return pd.Series(pd.NaT, index=values.index), None
        if best_fmt is None:
            return pd.Series(pd.NaT, index=values.index), None
    utc = best_fmt in ("ISO8601", "mixed")
    full = pd.to_datetime(s, format=best_fmt, errors="coerce", utc=utc)
    if utc:
        full = full.dt.tz_convert(None)
    return full, best_fmt


def _num_stats(s: pd.Series) -> dict[str, Any]:
    x = s.dropna().astype(float)
    if x.empty:
        return {}
    q = x.quantile([0.25, 0.5, 0.75])
    return {
        "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std(ddof=0)),
        "p25": float(q.iloc[0]), "median": float(q.iloc[1]), "p75": float(q.iloc[2]),
        "sum": float(x.sum()), "skew": float(x.skew()) if len(x) > 2 else 0.0,
        "negative_pct": float((x < 0).mean() * 100), "zero_pct": float((x == 0).mean() * 100),
        "integer_valued": bool(np.all(np.isclose(x.head(20000) % 1, 0))),
        "two_decimals_pct": _two_decimals_pct(x),
    }


def _two_decimals_pct(x: pd.Series) -> float:
    """Share of values with exactly two decimals: a strong hint that a column holds money."""
    v = x.head(20000).to_numpy(dtype=float)
    if len(v) == 0:
        return 0.0
    cents = np.abs(v * 100 - np.round(v * 100)) < 1e-6
    tenths = np.abs(v * 10 - np.round(v * 10)) < 1e-6
    return float(np.mean(cents & ~tenths) * 100)


def _top_values(s: pd.Series, k: int = 8) -> list[tuple[Any, int]]:
    vc = s.value_counts(dropna=True).head(k)
    return [(v.item() if hasattr(v, "item") else v, int(c)) for v, c in vc.items()]


def _name_tokens(name: str) -> set[str]:
    return set(name.lower().split("_"))


# --------------------------------------------------------------------------- column inference

def infer_column(s: pd.Series, name: str, original: str, n_rows: int) -> tuple[pd.Series, ColumnProfile]:
    conversion: dict[str, Any] | None = None
    semantic = "text"
    out = s
    non_null = s.dropna()

    if pd.api.types.is_bool_dtype(s):
        semantic = "boolean"
    elif pd.api.types.is_datetime64_any_dtype(s):
        out = s.dt.tz_convert(None) if getattr(s.dt, "tz", None) is not None else s
        semantic = "datetime"
    elif pd.api.types.is_numeric_dtype(s):
        semantic = "number"
    elif len(non_null) > 0:
        text = non_null.astype(str).str.strip()
        soft_na_all = s.astype(str).str.strip().str.lower().isin(SOFT_NA) & s.notna()
        sample = _sample(text, 5000)
        sample = sample[~sample.str.lower().isin(SOFT_NA)] if len(sample) else sample
        if len(sample) == 0:
            sample = _sample(text, 5000)
        lower = sample.str.lower()
        leading_zero = sample.str.match(r"^0\d+$").mean() > 0.1
        n_real = max(1, int(len(non_null) - soft_na_all.sum()))
        if lower.isin(BOOL_TOKENS.keys()).mean() >= 0.98 and lower.nunique() <= 2:
            mapped = s.astype(str).str.strip().str.lower().map(BOOL_TOKENS)
            out = mapped.where(s.notna(), None).astype("boolean")
            semantic = "boolean"
            conversion = {"from": "text", "to": "boolean"}
        elif not leading_zero and sample.str.match(NUMBERISH_RE).mean() >= 0.95:
            parsed, info = parse_numeric(s.where(s.notna() & ~soft_na_all, None).dropna())
            parsed = parsed.reindex(s.index)
            ok_ratio = float(parsed.notna().sum() / n_real)
            if ok_ratio >= 0.9:
                failed_mask = s.notna() & ~soft_na_all & parsed.isna()
                conversion = {"from": "text", "to": "number", "parsed_pct": round(ok_ratio * 100, 2),
                              "failed_count": int(failed_mask.sum()),
                              "failed_examples": list(map(str, s[failed_mask].astype(str).unique()[:5])), **info}
                out = parsed
                semantic = "currency" if info["currency_pct"] >= 30 else ("percent" if info["percent_pct"] >= 50
                                                                          else "number")
        if semantic == "text" and sample.str.contains(DATE_HINT_RE).mean() >= 0.9:
            parsed, fmt = parse_datetime(s.where(s.notna() & ~soft_na_all, None))
            ok_ratio = float(parsed.notna().sum() / n_real)
            if fmt and ok_ratio >= 0.9:
                failed_mask = s.notna() & ~soft_na_all & parsed.isna()
                conversion = {"from": "text", "to": "datetime", "format": fmt, "parsed_pct": round(ok_ratio * 100, 2),
                              "failed_count": int(failed_mask.sum()),
                              "failed_examples": list(map(str, s[failed_mask].astype(str).unique()[:5]))}
                out = parsed
                semantic = "datetime"
        if semantic == "text":
            if sample.str.match(EMAIL_RE).mean() >= 0.9:
                semantic = "email"
            elif sample.str.match(URL_RE).mean() >= 0.9:
                semantic = "url"
            elif sample.str.match(PHONE_RE).mean() >= 0.9 and sample.str.count(r"\d").mean() >= 7:
                semantic = "phone"
            out = s.where(s.isna(), s.astype(str).str.strip()) if not leading_zero else s.astype(object)

    n_missing = int(out.isna().sum())
    nn = out.dropna()
    n_unique = int(nn.nunique()) if len(nn) else 0
    unique_ratio = n_unique / max(1, len(nn))
    stats: dict[str, Any] = {}
    role = "dimension"
    pii = semantic in ("email", "phone")

    if len(nn) == 0:
        role, semantic = "empty", "empty"
    elif n_unique == 1:
        role = "constant"
    elif semantic == "boolean":
        role = "flag"
    elif semantic == "datetime":
        role = "time"
        stats = {"min": nn.min(), "max": nn.max()}
    elif semantic in ("number", "currency", "percent") or pd.api.types.is_numeric_dtype(out):
        out = out.astype(float) if not pd.api.types.is_integer_dtype(out) else out
        stats = _num_stats(out)
        integer_valued = stats.get("integer_valued", False)
        vmin, vmax = stats.get("min", 0), stats.get("max", 0)
        dense_range = (vmax - vmin + 1) / max(1, n_unique) if integer_valued else math.inf
        tokens = _name_tokens(name)
        if integer_valued and set(np.unique(nn.head(50000).astype(float))) <= {0.0, 1.0}:
            role, semantic = "flag", "boolean"
        elif integer_valued and 1900 <= vmin and vmax <= 2100 and n_unique <= 200:
            role, semantic = "dimension", "year"
            # whole years are labels: store them as integers so labels, filters and prose say 2023, not 2023.0
            out = out.astype("Int64") if out.isna().any() else out.astype("int64")
            nn = out.dropna()  # sample values shown to the LLM must be the integers too
        elif integer_valued and n_unique >= 50 and (
                unique_ratio >= 0.98
                or (n_unique >= 500 and vmin >= 100 and dense_range <= 3 and abs(stats.get("skew", 0)) < 1)):
            role, semantic = "identifier", "identifier"
        elif integer_valued and tokens & ID_NAME_HINTS and n_unique >= 20:
            role, semantic = "identifier", "identifier"
        else:
            role = "measure"
            if semantic == "number":
                semantic = "count" if integer_valued and vmin >= 0 else "number"
    else:  # text-like
        lengths = nn.astype(str).str.len()
        if semantic in ("email", "phone", "url"):
            role = "identifier"
        elif lengths.mean() > 40 and unique_ratio > 0.5:
            role, semantic = "text", "text"
        elif n_unique > 1000 and nn.astype(str).head(5000).str.match(CODE_RE).mean() >= 0.95:
            role, semantic = "identifier", "identifier"
        elif unique_ratio >= 0.95 and n_unique > 50:
            role, semantic = "identifier", "identifier"
        elif n_unique > 0.5 * n_rows and n_unique > 1000:
            role, semantic = "identifier", "identifier"
        else:
            role, semantic = "dimension", "category"

    sample_values = [v.item() if hasattr(v, "item") else v for v in nn.drop_duplicates().head(5).tolist()]
    top = _top_values(out) if role in ("dimension", "flag", "constant") else []
    profile = ColumnProfile(
        name=name, original_name=original, dtype=str(out.dtype), semantic_type=semantic, role=role,
        n_missing=n_missing, missing_pct=round(n_missing / max(1, n_rows) * 100, 3), n_unique=n_unique,
        unique_ratio=round(unique_ratio, 4), sample_values=sample_values, top_values=top, stats=stats, pii=pii,
        conversion=conversion,
    )
    return out, profile


# --------------------------------------------------------------------------- dataset-level inference

def infer_native_freq(ts: pd.Series) -> str | None:
    u = ts.dropna().drop_duplicates().sort_values()
    if len(u) < 3:
        return None
    med = u.diff().dropna().dt.total_seconds().median()
    if med <= 2 * 3600:
        return "h"
    if med <= 2 * 86400:
        return "D"
    if med <= 10 * 86400:
        return "W-MON"
    if med <= 45 * 86400:
        return "MS"
    if med <= 120 * 86400:
        return "QS"
    return "YS"


def choose_analysis_freq(native: str | None, span_days: float) -> str | None:
    if native is None:
        return None
    if native == "h":
        if span_days <= 21:
            return "h"
        return "D" if span_days <= 3 * 366 else "W-MON"
    if native == "D":
        if span_days <= 3 * 366:
            return "D"
        return "W-MON" if span_days <= 10 * 366 else "MS"
    if native == "W-MON":
        return "W-MON" if span_days <= 10 * 366 else "MS"
    return native


def discover_relationships(df: pd.DataFrame, measures: list[str], max_cols: int = 12) -> list[Relationship]:
    cols = sorted(measures, key=lambda c: -df[c].notna().sum())[:max_cols]
    if len(cols) < 3:
        return []
    sample = df[cols].dropna()
    if len(sample) < 50:
        return []
    sample = sample.sample(min(20000, len(sample)), random_state=0).astype(float)
    arr = {c: sample[c].to_numpy() for c in cols}
    informative = {c for c in cols if np.mean(np.abs(arr[c]) > 1e-12) > 0.5 and np.std(arr[c]) > 0}
    unit_interval = {c for c in cols if arr[c].min() >= 0 and arr[c].max() <= 1}
    found: list[Relationship] = []

    def close(pred: np.ndarray, actual: np.ndarray) -> float:
        return float(np.mean(np.isclose(pred, actual, rtol=2e-3, atol=0.011)))

    for target in cols:
        if target not in informative:
            continue
        y = arr[target]
        best: Relationship | None = None
        others = [c for c in cols if c != target and c in informative]
        for a, b in combinations(others, 2):
            if np.allclose(arr[a], y) or np.allclose(arr[b], y):
                continue
            candidates = [("product", [a, b], arr[a] * arr[b], f"{target} = {a} × {b}"),
                          ("sum", [a, b], arr[a] + arr[b], f"{target} = {a} + {b}"),
                          ("difference", [a, b], arr[a] - arr[b], f"{target} = {a} − {b}"),
                          ("difference", [b, a], arr[b] - arr[a], f"{target} = {b} − {a}")]
            for d in unit_interval - {a, b, target}:
                candidates.append(("product_discount", [a, b, d], arr[a] * arr[b] * (1 - arr[d]),
                                   f"{target} = {a} × {b} × (1 − {d})"))
            for kind, inputs, pred, formula in candidates:
                m = close(pred, y)
                if m >= 0.98 and (best is None or m > best.match_pct / 100 + 1e-9):
                    best = Relationship(target=target, kind=kind, inputs=inputs, formula=formula,
                                        match_pct=round(m * 100, 2))
        if best:
            found.append(best)
    # The same identity can be written several ways (a = b + c, c = a − b ...). Keep one per column set,
    # choosing the column that appears last in the table as the derived one.
    position = {c: i for i, c in enumerate(df.columns)}
    kept: list[Relationship] = []
    seen: set[frozenset[str]] = set()
    for rel in sorted(found, key=lambda r: -position.get(r.target, 0)):
        key = frozenset([rel.target, *rel.inputs])
        if key in seen:
            continue
        seen.add(key)
        kept.append(rel)
    return kept


def discover_hierarchies(df: pd.DataFrame, dims: list[str]) -> list[tuple[str, str]]:
    cand = [d for d in dims if 2 <= df[d].nunique() <= 5000][:12]
    out: list[tuple[str, str]] = []
    for child, parent in permutations(cand, 2):
        if df[child].nunique() <= df[parent].nunique():
            continue
        pairs = df[[child, parent]].dropna().drop_duplicates()
        if pairs.empty:
            continue
        ratio = float((pairs.groupby(child)[parent].nunique() == 1).mean())
        if ratio >= 0.99:
            out.append((parent, child))
    # keep only direct parents
    return out


def strong_correlations(df: pd.DataFrame, measures: list[str], threshold: float = 0.5) -> list[tuple[str, str, float]]:
    cols = measures[:15]
    if len(cols) < 2:
        return []
    sample = df[cols].dropna()
    if len(sample) < 30:
        return []
    sample = sample.sample(min(20000, len(sample)), random_state=0)
    corr = sample.rank().corr()
    out = []
    for a, b in combinations(cols, 2):
        r = corr.loc[a, b]
        if pd.notna(r) and abs(r) >= threshold:
            out.append((a, b, round(float(r), 3)))
    return sorted(out, key=lambda t: -abs(t[2]))


def propagate_currency(profile: DatasetProfile) -> None:
    """A column computed from money (price x qty, amount - fee) is money too."""
    for rel in profile.relationships:
        if any((profile.column(i) or ColumnProfile("", "", "", "", "", 0, 0, 0, 0)).semantic_type == "currency"
               for i in rel.inputs):
            target = profile.column(rel.target)
            if target and target.semantic_type in ("number", "count"):
                target.semantic_type = "currency"


def choose_primary_measure(profile: DatasetProfile) -> str | None:
    best, best_score = None, -math.inf
    rel_targets = {r.target for r in profile.relationships}
    rel_inputs = {i for r in profile.relationships for i in r.inputs}
    for c in profile.columns:
        if c.role != "measure" or c.semantic_type == "percent":
            continue
        score = 0.0
        if c.semantic_type == "currency":
            score += 3
        elif c.stats.get("two_decimals_pct", 0) >= 50:
            score += 1.5
        if c.name in rel_targets:
            score += 2
        if c.name in rel_inputs:
            score -= 1
        score += 1 - c.missing_pct / 100
        score += min(1.0, math.log10(1 + abs(c.stats.get("sum", 0.0))) / 10)
        if c.stats.get("negative_pct", 0) > 40:
            score -= 1
        if score > best_score:
            best, best_score = c.name, score
    return best



DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "retail / e-commerce": ["order", "product", "sku", "store", "quantity", "qty", "unit_price", "discount",
                            "customer", "category", "cart", "basket", "sales", "return", "item", "brand"],
    "saas / subscriptions": ["subscription", "mrr", "arr", "churn", "churned", "plan", "seat", "seats", "tier",
                             "renewal", "trial", "license", "billing", "upgrade", "downgrade", "nps"],
    "healthcare": ["patient", "admission", "diagnosis", "hospital", "ward", "los", "stay", "insurance",
                   "doctor", "physician", "readmitted", "readmission", "icd", "discharge", "bed", "triage"],
    "logistics / supply chain": ["shipment", "carrier", "freight", "delivery", "transit", "warehouse", "origin",
                                 "destination", "tracking", "weight", "distance", "delay", "eta", "route",
                                 "pallet", "shipped", "delivered"],
    "energy / utilities": ["kwh", "mwh", "meter", "energy", "consumption", "load", "grid", "voltage", "tariff",
                           "solar", "temperature", "power", "demand", "outage"],
    "banking / finance": ["transaction", "txn", "amount", "fee", "balance", "merchant", "card", "fraud", "debit",
                          "credit", "branch", "loan", "interest", "channel", "net"],
    "hr / workforce": ["employee", "salary", "hire", "attrition", "tenure", "manager", "performance", "leave",
                       "headcount", "payroll"],
    "marketing": ["campaign", "click", "clicks", "impression", "impressions", "ctr", "conversion", "lead", "spend",
                  "cpc", "utm", "ad"],
    "manufacturing": ["machine", "defect", "yield", "batch", "production", "downtime", "shift", "scrap", "oee"],
}


def detect_domain(profile: "DatasetProfile") -> tuple[str, str]:
    """Keyword vote over column names (and a few top values). The LLM may refine the label later."""
    scores: dict[str, float] = {d: 0.0 for d in DOMAIN_KEYWORDS}
    hits: dict[str, list[str]] = {d: [] for d in DOMAIN_KEYWORDS}
    for col in profile.columns:
        tokens = set(re.split(r"[^a-z0-9]+", col.name.lower())) | {col.name.lower()}
        for d, kws in DOMAIN_KEYWORDS.items():
            if tokens & set(kws):
                scores[d] += 2
                hits[d].append(col.name)
        for v in (col.top_values or [])[:5]:
            label = str(v.get("value") if isinstance(v, dict) else v).lower()
            for d, kws in DOMAIN_KEYWORDS.items():
                if label in kws:
                    scores[d] += 0.5
    best = max(scores, key=lambda d: scores[d])
    if scores[best] < 3:
        return "general", "no domain vocabulary found in column names"
    return best, "columns " + ", ".join(hits[best][:6])


def profile_dataframe(df: pd.DataFrame, table: str, original_names: dict[str, str] | None = None
                      ) -> tuple[pd.DataFrame, DatasetProfile]:
    original_names = original_names or {}
    n_rows = int(len(df))
    typed: dict[str, pd.Series] = {}
    columns: list[ColumnProfile] = []
    for name in df.columns:
        series, prof = infer_column(df[name], str(name), original_names.get(str(name), str(name)), n_rows)
        typed[str(name)] = series
        columns.append(prof)
    typed_df = pd.DataFrame(typed, index=df.index)
    profile = DatasetProfile(table=table, n_rows=n_rows, n_cols=int(df.shape[1]), columns=columns)

    time_cols = [c for c in columns if c.role == "time"]
    if time_cols:
        best = max(time_cols, key=lambda c: (1 - c.missing_pct / 100, c.n_unique))
        ts = typed_df[best.name]
        # Ignore impossible dates (future typos, 1900 placeholders) when deciding the analysis window.
        now = pd.Timestamp.now()
        ts = ts[(ts <= now + pd.Timedelta(1, unit="D")) & (ts >= pd.Timestamp("1900-01-01"))]
        start, end = ts.min(), ts.max()
        if pd.notna(start) and pd.notna(end) and end > start:
            profile.time_column = best.name
            profile.time_start = pd.Timestamp(start).isoformat()
            profile.time_end = pd.Timestamp(end).isoformat()
            profile.time_native_freq = infer_native_freq(ts)
            span_days = (end - start).total_seconds() / 86400
            profile.analysis_freq = choose_analysis_freq(profile.time_native_freq, span_days)

    profile.relationships = discover_relationships(typed_df, profile.measures)
    propagate_currency(profile)
    profile.hierarchies = discover_hierarchies(typed_df, profile.dimensions)
    profile.correlations = strong_correlations(typed_df, profile.measures)
    profile.primary_measure = choose_primary_measure(profile)
    profile.domain, profile.domain_reason = detect_domain(profile)
    if not profile.measures:
        profile.warnings.append("No numeric measures found; analysis will use record counts")
    if not profile.time_column:
        profile.warnings.append("No usable time column; forecasting and time-based anomalies are skipped")
    return typed_df, profile
