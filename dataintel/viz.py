"""Visualization recommender.

Charts are chosen from column roles, scored, and checked against chart lint rules
(too many categories, a line chart with no time axis, skewed values on a linear axis).
Each recommendation carries the read-only SQL that produces its data, so every point
on a chart can be traced back to the dataset.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import pandas as pd

from .facts import quote_ident
from .profiling import FREQ_UNIT, DatasetProfile
from .timeseries import _where

Query = Callable[[str], pd.DataFrame]
MAX_CATEGORIES = 15
HIST_BINS = 60
SCATTER_POINTS = 2000


@dataclass
class ChartSpec:
    chart_type: str  # line | bar | hbar | stacked_area | histogram | scatter | heatmap | box | kpi
    title: str
    x: str | None
    y: str | None
    sql: str
    color: str | None = None
    rationale: str = ""
    score: float = 0.0
    log_y: bool = False
    lint: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _value_expr(measure: str | None, agg: str = "sum") -> str:
    if measure is None or agg == "count":
        return "COUNT(*)"
    fn = {"sum": "SUM", "mean": "AVG"}.get(agg, "SUM")
    return f"{fn}(CAST({quote_ident(measure)} AS DOUBLE))"


def _label(measure: str | None, agg: str) -> str:
    return "records" if measure is None or agg == "count" else (f"total {measure}" if agg == "sum" else f"average {measure}")


def lint_chart(spec: ChartSpec, profile: DatasetProfile) -> list[str]:
    issues = []
    if spec.chart_type in ("line", "stacked_area") and spec.x != "period":
        issues.append("line charts need an ordered (time) x-axis")
    if spec.color:
        c = profile.column(spec.color)
        if c and c.n_unique > 8:
            issues.append(f"{spec.color} has {c.n_unique} categories: too many colours to tell apart")
    if spec.chart_type in ("bar", "hbar") and spec.x:
        c = profile.column(spec.x)
        if c and c.n_unique > MAX_CATEGORIES:
            issues.append(f"showing the top {MAX_CATEGORIES} of {c.n_unique} categories")
    if spec.y and spec.chart_type in ("histogram", "box", "scatter"):
        c = profile.column(spec.y)
        if c and abs(c.stats.get("skew", 0) or 0) > 2 and not spec.log_y:
            issues.append(f"{spec.y} is heavily skewed: use a log axis")
    return issues


def recommend_charts(profile: DatasetProfile, max_charts: int = 8) -> list[ChartSpec]:
    t = quote_ident(profile.table)
    pm = profile.primary_measure
    agg = "sum" if pm else "count"
    out: list[ChartSpec] = []
    dims = [d for d in profile.dimensions if (profile.column(d).n_unique if profile.column(d) else 0) >= 2]
    small_dims = [d for d in dims if profile.column(d).n_unique <= 8]  # type: ignore[union-attr]

    if profile.time_column and profile.analysis_freq:
        unit = profile.trunc_unit
        tc = quote_ident(profile.time_column)
        where = _where(profile)
        freq = FREQ_UNIT.get(profile.analysis_freq, profile.analysis_freq)
        out.append(ChartSpec(
            "line", f"{_label(pm, agg).capitalize()} per {freq}", "period", "value",
            f"SELECT date_trunc('{unit}', {tc}) AS period, {_value_expr(pm, agg)} AS value FROM {t} "
            f"WHERE {where} GROUP BY 1 ORDER BY 1",
            rationale="Trend over time of the main measure: the first thing a manager checks.", score=10))
        if small_dims:
            d = small_dims[0]
            out.append(ChartSpec(
                "stacked_area", f"{_label(pm, agg).capitalize()} per {freq} by {d}", "period", "value",
                f"SELECT date_trunc('{unit}', {tc}) AS period, {quote_ident(d)} AS {quote_ident(d)}, "
                f"{_value_expr(pm, agg)} AS value FROM {t} WHERE {where} AND {quote_ident(d)} IS NOT NULL "
                f"GROUP BY 1, 2 ORDER BY 1", color=d,
                rationale=f"Shows which {d} drives the trend and whether the mix is shifting.", score=8.5))
        for flag in profile.flags[:2]:
            out.append(ChartSpec(
                "line", f"{flag} rate per {freq}", "period", "value",
                f"SELECT date_trunc('{unit}', {tc}) AS period, AVG(CAST({quote_ident(flag)} AS DOUBLE)) * 100 "
                f"AS value FROM {t} WHERE {where} GROUP BY 1 ORDER BY 1",
                rationale=f"Rates such as {flag} are usually tracked as a percentage over time.", score=7.5))

    for i, d in enumerate(dims[:4]):
        c = profile.column(d)
        many = c.n_unique > 8  # type: ignore[union-attr]
        out.append(ChartSpec(
            "hbar" if many else "bar", f"{_label(pm, agg).capitalize()} by {d}", d, "value",
            f"SELECT {quote_ident(d)} AS {quote_ident(d)}, {_value_expr(pm, agg)} AS value FROM {t} "
            f"WHERE {quote_ident(d)} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT {MAX_CATEGORIES}",
            rationale=f"Compares {d} groups; bars sorted by size make the ranking easy to read"
                      + (" (horizontal because labels are many)." if many else "."), score=8 - i * 0.5))

    if pm:
        c = profile.column(pm)
        skew = abs((c.stats.get("skew") if c else 0) or 0)
        v = quote_ident(pm)
        finite = f"WHERE {v} IS NOT NULL AND isfinite(CAST({v} AS DOUBLE))"
        # Binned in the database over every row: about 60 rows to send (bin_start, bin_end, count). The page used
        # to receive a fresh 20,000-value sample (186 KB) on every visit and bin it in the browser.
        out.append(ChartSpec(
            "histogram", f"Distribution of {pm}", pm, pm,
            f"WITH v AS (SELECT CAST({v} AS DOUBLE) AS x FROM {t} {finite}), "
            f"r AS (SELECT MIN(x) AS lo, MAX(x) AS hi FROM v), "
            f"b AS (SELECT LEAST(CAST(FLOOR((x - lo) / NULLIF(hi - lo, 0) * {HIST_BINS}) AS INTEGER), "
            f"{HIST_BINS - 1}) AS k, COUNT(*) AS n FROM v, r GROUP BY 1) "
            f"SELECT COALESCE(lo + (hi - lo) * k / {HIST_BINS}, lo) AS bin_start, "
            f"COALESCE(lo + (hi - lo) * (k + 1) / {HIST_BINS}, hi) AS bin_end, n AS count FROM b, r ORDER BY 1",
            rationale="Shows the spread, skew and extreme values of the main measure.", score=6,
            log_y=skew > 2))
        if small_dims:
            g = quote_ident(small_dims[0])
            # Five-number summaries per group over every row (whiskers at the furthest value within 1.5 IQR), not
            # a 20,000-row sample for the browser to summarise.
            out.append(ChartSpec(
                "box", f"{pm} by {small_dims[0]}", small_dims[0], pm,
                f"WITH v AS (SELECT {g} AS grp, CAST({v} AS DOUBLE) AS x FROM {t} {finite} AND {g} IS NOT NULL), "
                f"q AS (SELECT grp, quantile_cont(x, 0.25) AS q1, quantile_cont(x, 0.5) AS median, "
                f"quantile_cont(x, 0.75) AS q3, AVG(x) AS mean, COUNT(*) AS n FROM v GROUP BY grp) "
                f"SELECT q.grp AS {g}, q1, median, q3, mean, n, "
                f"MIN(x) FILTER (WHERE x >= q1 - 1.5 * (q3 - q1)) AS lower_fence, "
                f"MAX(x) FILTER (WHERE x <= q3 + 1.5 * (q3 - q1)) AS upper_fence, "
                f"COUNT(*) FILTER (WHERE x < q1 - 1.5 * (q3 - q1) OR x > q3 + 1.5 * (q3 - q1)) AS outliers "
                f"FROM q JOIN v ON v.grp = q.grp GROUP BY q.grp, q1, median, q3, mean, n ORDER BY median DESC",
                rationale="Compares the spread, not just the totals, across groups.", score=5.5, log_y=skew > 2))
    if profile.correlations:
        a, b, r = profile.correlations[0]
        out.append(ChartSpec(
            "scatter", f"{b} vs {a} (rank correlation {r:+.2f})", a, b,
            f"SELECT CAST({quote_ident(a)} AS DOUBLE) AS {quote_ident(a)}, CAST({quote_ident(b)} AS DOUBLE) AS "
            f"{quote_ident(b)} FROM {t} WHERE {quote_ident(a)} IS NOT NULL AND {quote_ident(b)} IS NOT NULL "
            f"USING SAMPLE {SCATTER_POINTS} ROWS",
            rationale="The strongest relationship between two measures.", score=6.5))
    if len(small_dims) >= 2 or (len(small_dims) == 1 and len(dims) >= 2):
        d1 = small_dims[0]
        d2 = next(d for d in dims if d != d1)
        out.append(ChartSpec(
            "heatmap", f"{_label(pm, agg).capitalize()} by {d1} and {d2}", d2, d1,
            f"SELECT {quote_ident(d1)} AS {quote_ident(d1)}, {quote_ident(d2)} AS {quote_ident(d2)}, "
            f"{_value_expr(pm, agg)} AS value FROM {t} WHERE {quote_ident(d1)} IS NOT NULL AND "
            f"{quote_ident(d2)} IS NOT NULL GROUP BY 1, 2",
            color="value", rationale="Finds combinations of two groups that stand out.", score=5))
    for spec in out:
        spec.lint = lint_chart(spec, profile)
        spec.score -= 0.5 * len([x for x in spec.lint if not x.startswith("showing")])
    out.sort(key=lambda s: -s.score)
    return out[:max_charts]


def chart_data(query: Query, spec: ChartSpec) -> pd.DataFrame:
    return query(spec.sql)


def recommend_for_result(df: pd.DataFrame) -> dict[str, Any]:
    """Pick a chart for an arbitrary query result (used for NL-to-SQL answers)."""
    if df.empty:
        return {"chart_type": "table", "reason": "no rows"}
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    dt = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    cat = [c for c in df.columns if c not in num and c not in dt]
    if len(df) == 1 and len(num) >= 1 and not cat:
        return {"chart_type": "kpi", "y": num[0], "reason": "single value"}
    if dt and num:
        return {"chart_type": "line", "x": dt[0], "y": num[0], "color": cat[0] if cat else None,
                "reason": "time on x, measure on y"}
    if cat and num:
        return {"chart_type": "bar" if df[cat[0]].nunique() <= 8 else "hbar", "x": cat[0], "y": num[0],
                "reason": "category comparison"}
    if len(num) >= 2:
        return {"chart_type": "scatter", "x": num[0], "y": num[1], "reason": "two measures"}
    if len(num) == 1:
        return {"chart_type": "histogram", "x": num[0], "reason": "one measure"}
    return {"chart_type": "table", "reason": "no numeric column"}
