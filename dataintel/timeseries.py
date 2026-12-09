"""Turning a table into a regular time series, plus the Mann-Kendall trend test."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .facts import Filter, quote_ident, sql_literal
from .profiling import FREQ_TRUNC, DatasetProfile


@dataclass
class Series:
    values: pd.Series          # indexed by period start
    counts: pd.Series          # records per period
    metric: str                # e.g. "sum of revenue"
    measure: str | None
    agg: str
    freq: str
    sql: str
    trimmed: list[str]

    @property
    def season_length(self) -> int:
        from .profiling import FREQ_SEASON

        return FREQ_SEASON.get(self.freq, 1)


def _where(profile: DatasetProfile, filters: list[Filter] | None = None) -> str:
    tc = quote_ident(profile.time_column)  # type: ignore[arg-type]
    parts = [f"{tc} >= {sql_literal(pd.Timestamp(profile.time_start))}",
             f"{tc} <= {sql_literal(pd.Timestamp(profile.time_end))}"]
    parts += [f.to_sql() for f in (filters or [])]
    return " AND ".join(parts)


def series_sql(profile: DatasetProfile, measure: str | None, agg: str = "sum",
               filters: list[Filter] | None = None) -> str:
    unit = FREQ_TRUNC[profile.analysis_freq]  # type: ignore[index]
    tc = quote_ident(profile.time_column)  # type: ignore[arg-type]
    if measure is None or agg == "count":
        expr = "COUNT(*)"
    elif agg == "mean":
        expr = f"AVG(CAST({quote_ident(measure)} AS DOUBLE))"
    else:
        expr = f"SUM(CAST({quote_ident(measure)} AS DOUBLE))"
    return (f"SELECT date_trunc('{unit}', {tc}) AS period, {expr} AS value, COUNT(*) AS n "
            f"FROM {quote_ident(profile.table)} WHERE {_where(profile, filters)} GROUP BY 1 ORDER BY 1")


def _native_step(profile: DatasetProfile) -> pd.Timedelta:
    try:
        from pandas.tseries.frequencies import to_offset

        off = to_offset(profile.time_native_freq)  # type: ignore[arg-type]
        return pd.Timedelta(off.nanos) if hasattr(off, "nanos") else pd.Timedelta(0)
    except Exception:
        return pd.Timedelta(0)


def _trim_partial_edges(values: pd.Series, counts: pd.Series, profile: DatasetProfile
                        ) -> tuple[pd.Series, pd.Series, list[str]]:
    """Drop a first/last period the data only partly covers (e.g. a month that has just started),
    which would otherwise look like a crash. Coverage comes from the time range; a period with under
    half the records of its neighbour is also treated as partial. Growth is never mistaken for it."""
    trimmed: list[str] = []
    step = _native_step(profile)
    ts = pd.Timestamp(profile.time_start) if profile.time_start else None
    te = pd.Timestamp(profile.time_end) if profile.time_end else None
    if ts is not None and ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    if te is not None and te.tzinfo is not None:
        te = te.tz_localize(None)

    def period_len(i: int) -> pd.Timedelta:
        idx = values.index
        return (idx[i + 1] - idx[i]) if i + 1 < len(idx) else (idx[i] - idx[i - 1])

    for _ in range(2):  # at most two periods per edge
        if len(counts) <= 8:
            break
        first, length = values.index[0], period_len(0)
        partial = (ts is not None and ts - first > 0.1 * length) or counts.iloc[0] < 0.5 * counts.iloc[1]
        if not partial:
            break
        trimmed.append(str(first.date()))
        values, counts = values.iloc[1:], counts.iloc[1:]
    for _ in range(2):
        if len(counts) <= 8:
            break
        last, length = values.index[-1], period_len(len(values) - 1)
        partial = ((te is not None and (last + length) - (te + step) > 0.1 * length)
                   or counts.iloc[-1] < 0.5 * counts.iloc[-2])
        if not partial:
            break
        trimmed.append(str(last.date()))
        values, counts = values.iloc[:-1], counts.iloc[:-1]
    return values, counts, trimmed


def build_series(query: Any, profile: DatasetProfile, measure: str | None, agg: str = "sum",
                 filters: list[Filter] | None = None, trim_partial: bool = True) -> Series | None:
    """`query(sql) -> DataFrame` runs against the dataset (DuckDB)."""
    if not profile.time_column or not profile.analysis_freq:
        return None
    sql = series_sql(profile, measure, agg, filters)
    df = query(sql)
    if df.empty:
        return None
    df["period"] = pd.to_datetime(df["period"])
    idx = pd.date_range(df["period"].min(), df["period"].max(), freq=profile.analysis_freq)
    values = df.set_index("period")["value"].astype(float).reindex(idx)
    counts = df.set_index("period")["n"].astype(float).reindex(idx).fillna(0)
    if agg in ("sum", "count") or measure is None:
        values = values.fillna(0.0)
    else:
        values = values.interpolate(limit_direction="both")
    trimmed: list[str] = []
    if trim_partial and len(counts) > 8:
        values, counts, trimmed = _trim_partial_edges(values, counts, profile)
    label = "number of records" if measure is None or agg == "count" else f"{'total' if agg == 'sum' else 'average'} {measure}"
    return Series(values=values, counts=counts, metric=label, measure=measure, agg=agg,
                  freq=profile.analysis_freq, sql=sql, trimmed=trimmed)  # type: ignore[arg-type]


@dataclass
class TrendResult:
    direction: str  # increasing | decreasing | no significant trend
    s: float
    z: float
    p_value: float
    sens_slope: float
    n: int


def mann_kendall(values: Any, alpha: float = 0.05) -> TrendResult:
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    n = len(y)
    if n < 8:
        return TrendResult("no significant trend", 0.0, 0.0, 1.0, 0.0, n)
    if n > 1500:  # keep it O(n^2)-cheap: aggregate into 1500 buckets
        y = np.array([chunk.mean() for chunk in np.array_split(y, 1500)])
        n = len(y)
    s = 0.0
    for k in range(n - 1):
        s += np.sign(y[k + 1:] - y[k]).sum()
    _, counts = np.unique(y, return_counts=True)
    ties = sum(c * (c - 1) * (2 * c + 5) for c in counts if c > 1)
    var = (n * (n - 1) * (2 * n + 5) - ties) / 18.0
    if var <= 0:
        return TrendResult("no significant trend", s, 0.0, 1.0, 0.0, n)
    z = (s - 1) / math.sqrt(var) if s > 0 else ((s + 1) / math.sqrt(var) if s < 0 else 0.0)
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    i, j = np.triu_indices(n, k=1)
    if len(i) > 400_000:
        pick = np.random.default_rng(0).choice(len(i), 400_000, replace=False)
        i, j = i[pick], j[pick]
    slope = float(np.median((y[j] - y[i]) / (j - i)))
    direction = "no significant trend"
    if p < alpha:
        direction = "increasing" if z > 0 else "decreasing"
    return TrendResult(direction, float(s), float(z), p, slope, n)
