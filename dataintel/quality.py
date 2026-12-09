"""Data quality assessment: completeness, uniqueness, validity, consistency, outliers.

Every count is registered as a fact with an independent DuckDB check, so the
validation agent can confirm it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .facts import Fact, FactRegistry, Filter, MetricSpec, quote_ident, sql_literal
from .profiling import DatasetProfile

AGENT = "data_quality"
# name words of whole-number columns that count things (generic, not tied to any dataset)
COUNT_HINTS = {"qty", "quantity", "quantities", "units", "items", "count", "counts", "seats", "orders", "visits",
               "sessions", "clicks", "tickets", "stock", "inventory", "pieces", "pcs", "beds", "admissions", "trips"}


@dataclass
class QualityIssue:
    type: str
    severity: str  # high | medium | low | info
    description: str
    column: str | None = None
    count: int = 0
    pct: float = 0.0
    examples: list[Any] = field(default_factory=list)
    fact_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        from .facts import to_jsonable

        return to_jsonable(asdict(self))


@dataclass
class QualityReport:
    score: float
    dimensions: dict[str, float]
    issues: list[QualityIssue]
    duplicate_rows: int
    total_missing_cells: int
    outlier_summary: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "dimensions": {k: round(v, 2) for k, v in self.dimensions.items()},
            "issues": [i.to_dict() for i in self.issues],
            "duplicate_rows": self.duplicate_rows,
            "total_missing_cells": self.total_missing_cells,
            "outlier_summary": self.outlier_summary,
        }


def _severity(pct: float, high: float = 20, medium: float = 5) -> str:
    return "high" if pct >= high else ("medium" if pct >= medium else "low")


def _normalise_label(v: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0 or pd.isna(mad):
        std = x.std(ddof=0)
        return (x - x.mean()) / std if std and std > 0 else pd.Series(0.0, index=x.index)
    return 0.6745 * (x - med) / mad


def assess_quality(df: pd.DataFrame, profile: DatasetProfile, facts: FactRegistry | None = None,
                   now: pd.Timestamp | None = None, cleaning: list[dict[str, Any]] | None = None) -> QualityReport:
    """`cleaning` lists the fixes applied at ingestion (see cleaning.py); they count against the
    score, because they describe the source data, and each one is checked against the raw table."""
    facts = facts if facts is not None else FactRegistry()
    table = profile.table
    n_rows, n_cols = len(df), df.shape[1]
    total_cells = max(1, n_rows * n_cols)
    issues: list[QualityIssue] = []
    now = now or pd.Timestamp.now()

    def fact(name: str, value: Any, desc: str, **kw: Any) -> Fact:
        return facts.add(name, value, description=desc, agent=AGENT, table=table, **kw)

    fact("row_count", n_rows, "number of rows in the dataset", method="pandas", unit="rows",
         spec=MetricSpec("count"), sql=MetricSpec("count").to_sql(table))

    # ---- completeness
    missing_total = int(df.isna().sum().sum())
    for col in profile.columns:
        if col.n_missing == 0:
            continue
        spec = MetricSpec("count_null", col.name)
        f = fact(f"missing_{col.name}", int(df[col.name].isna().sum()), f"missing values in {col.name}",
                 method="pandas", unit="rows", spec=spec, sql=spec.to_sql(table))
        if col.role == "empty":
            issues.append(QualityIssue("empty_column", "medium", f"Column {col.name} is completely empty",
                                       col.name, col.n_missing, 100.0, fact_id=f.id))
        else:
            issues.append(QualityIssue("missing_values", _severity(col.missing_pct),
                                       f"{col.name} has missing values", col.name, col.n_missing,
                                       col.missing_pct, fact_id=f.id))

    # ---- uniqueness
    dup_rows = int(df.duplicated().sum())
    dup_sql = (f"SELECT COALESCE(SUM(c - 1), 0) AS value FROM "
               f"(SELECT COUNT(*) AS c, * FROM {quote_ident(table)} GROUP BY ALL)")
    f_dup = fact("duplicate_rows", dup_rows, "exact duplicate rows", method="pandas", unit="rows",
                 verify_sql=dup_sql, sql=dup_sql)
    if dup_rows:
        pct = dup_rows / max(1, n_rows) * 100
        issues.append(QualityIssue("duplicate_rows", _severity(pct, 5, 1), "Exact duplicate rows", None, dup_rows,
                                   round(pct, 3), fact_id=f_dup.id))
    for col in profile.columns:
        if col.role == "identifier" and col.unique_ratio >= 0.9 and not col.pii:
            s = df[col.name].dropna()
            dups = int(len(s) - s.nunique())
            if dups:
                sql = (f"SELECT COUNT({quote_ident(col.name)}) - COUNT(DISTINCT {quote_ident(col.name)}) AS value "
                       f"FROM {quote_ident(table)}")
                f = fact(f"duplicate_ids_{col.name}", dups, f"repeated values in identifier {col.name}",
                         method="pandas", unit="rows", verify_sql=sql, sql=sql)
                issues.append(QualityIssue("duplicate_identifier", "medium",
                                           f"Identifier {col.name} has repeated values", col.name, dups,
                                           round(dups / max(1, len(s)) * 100, 3), fact_id=f.id))

    invalid_cells = 0
    inconsistent_cells = 0

    # ---- validity: values that failed type conversion
    for col in profile.columns:
        conv = col.conversion or {}
        failed = int(conv.get("failed_count", 0) or 0)
        if failed:
            invalid_cells += failed
            issues.append(QualityIssue("unparseable_values", _severity(failed / max(1, n_rows) * 100, 5, 1),
                                       f"{col.name} contains values that are not valid {conv.get('to')}s",
                                       col.name, failed, round(failed / max(1, n_rows) * 100, 3),
                                       examples=conv.get("failed_examples", [])))

    # ---- validity: negatives in mostly non-negative measures, percentages out of range, odd dates
    rel_columns = {r.target for r in profile.relationships} | {i for r in profile.relationships for i in r.inputs}
    for col in profile.columns:
        s = df[col.name]
        if col.role == "measure" and col.stats:
            neg_pct = col.stats.get("negative_pct", 0.0)
            # Negatives matter for counts and money; a temperature or a growth rate may legitimately dip below 0.
            # A count with a few negatives is typed "number", so whole-number columns named like counts (quantity,
            # units, seats...) and the terms of a discovered formula (revenue = quantity x price) are checked too.
            count_like = bool(col.stats.get("integer_valued")) and bool(set(col.name.lower().split("_")) & COUNT_HINTS)
            money_or_count = (col.semantic_type in ("count", "currency") or col.name in rel_columns or count_like
                              or col.stats.get("two_decimals_pct", 0) >= 50)
            if 0 < neg_pct < 5 and money_or_count:
                spec = MetricSpec("count", col.name, [Filter(col.name, "<", 0)])
                n_neg = int((s < 0).sum())
                f = fact(f"negative_{col.name}", n_neg, f"negative values in {col.name}", method="pandas",
                         unit="rows", spec=spec, sql=spec.to_sql(table))
                invalid_cells += n_neg
                issues.append(QualityIssue("unexpected_negatives", "medium",
                                           f"{col.name} is almost always non-negative but has negative values "
                                           "(returns, refunds or entry errors?)", col.name, n_neg,
                                           round(n_neg / max(1, n_rows) * 100, 3),
                                           examples=s[s < 0].head(5).tolist(), fact_id=f.id))
            if col.semantic_type == "percent":
                hi = 1.0 if col.stats.get("max", 0) <= 1.0 else 100.0
                bad = int(((s < 0) | (s > hi)).sum())
                if bad:
                    invalid_cells += bad
                    issues.append(QualityIssue("out_of_range", "medium", f"{col.name} has percentages outside "
                                               f"0-{hi:g}", col.name, bad, round(bad / max(1, n_rows) * 100, 3)))
        if col.role == "time":
            future = int((s > now + pd.Timedelta(1, unit="D")).sum())
            ancient = int((s < pd.Timestamp("1900-01-01")).sum())
            if future:
                spec = MetricSpec("count", col.name, [Filter(col.name, ">", (now + pd.Timedelta(1, unit="D")).floor("s"))])
                f = fact(f"future_dates_{col.name}", future, f"dates in the future in {col.name}", method="pandas",
                         unit="rows", spec=spec, sql=spec.to_sql(table))
                invalid_cells += future
                issues.append(QualityIssue("future_dates", "medium", f"{col.name} has dates in the future", col.name,
                                           future, round(future / max(1, n_rows) * 100, 3),
                                           examples=[str(v) for v in s[s > now].head(3)], fact_id=f.id))
            if ancient:
                invalid_cells += ancient
                issues.append(QualityIssue("implausible_dates", "low", f"{col.name} has dates before 1900",
                                           col.name, ancient, round(ancient / max(1, n_rows) * 100, 3)))
        if col.role == "constant":
            issues.append(QualityIssue("constant_column", "info", f"{col.name} has a single value and carries no "
                                       "information", col.name))

    # ---- fixes applied at ingestion (counted against the source quality)
    removed_dups = 0
    for a in cleaning or []:
        n = int(a.get("rows_affected", 0))
        if a.get("action") == "drop_exact_duplicates":
            removed_dups = n
            pct = n / max(1, n_rows + n) * 100
            f = fact("duplicate_rows_removed", n, "exact duplicate rows removed at ingestion", method="pandas",
                     unit="rows", verify_sql=a.get("verify_sql"), sql=a.get("verify_sql"))
            issues.append(QualityIssue("duplicate_rows_removed", _severity(pct, 5, 1),
                                       "Exact duplicate rows were found and removed at ingestion", None, n,
                                       round(pct, 3), fact_id=f.id))
        elif a.get("action") == "standardise_labels":
            col = a.get("column")
            inconsistent_cells += n
            f = fact(f"labels_standardised_{col}", n, f"cells in {col} whose spelling was standardised",
                     method="pandas", unit="rows", verify_sql=a.get("verify_sql"), sql=a.get("verify_sql"))
            ex = [f"{k!r} -> {v!r}" for k, v in list((a.get("mapping") or {}).items())[:4]]
            issues.append(QualityIssue("inconsistent_labels_fixed", _severity(n / max(1, n_rows) * 100, 5, 0.5),
                                       f"{col} spelled the same category in different ways; variants were merged "
                                       "into the most common spelling", col, n, round(n / max(1, n_rows) * 100, 3),
                                       examples=ex, fact_id=f.id))

    # ---- consistency: label variants ("North", "north ", "NORTH")
    for col in profile.columns:
        if col.role != "dimension" or col.semantic_type != "category" or col.n_unique > 5000:
            continue
        vc = df[col.name].dropna().astype(str).value_counts()
        if vc.empty:
            continue
        keys = vc.index.map(_normalise_label)
        groups = pd.DataFrame({"value": vc.index, "count": vc.values, "key": keys}).groupby("key")
        affected, examples = 0, []
        for _, g in groups:
            if len(g) > 1:
                g = g.sort_values("count", ascending=False)
                affected += int(g["count"].iloc[1:].sum())
                if len(examples) < 4:
                    examples.append(list(g["value"].head(4)))
        if affected:
            inconsistent_cells += affected
            issues.append(QualityIssue("inconsistent_labels", _severity(affected / max(1, n_rows) * 100, 5, 0.5),
                                       f"{col.name} spells the same category in different ways", col.name, affected,
                                       round(affected / max(1, n_rows) * 100, 3), examples=examples))

    # ---- consistency: rows that break a discovered formula
    for rel in profile.relationships:
        if rel.match_pct >= 100:
            continue
        sub = df[[rel.target, *rel.inputs]].dropna()
        pred = rel.evaluate(sub)
        bad = int((~np.isclose(pred, sub[rel.target].astype(float), rtol=2e-3, atol=0.011)).sum())
        if bad:
            inconsistent_cells += bad
            issues.append(QualityIssue("formula_violation", "medium",
                                       f"{bad:,} rows break the relationship {rel.formula}", rel.target, bad,
                                       round(bad / max(1, n_rows) * 100, 3)))

    # ---- outliers
    outlier_summary: dict[str, dict[str, Any]] = {}
    for col in profile.columns:
        if col.role != "measure":
            continue
        x = df[col.name].dropna().astype(float)
        if len(x) < 20:
            continue
        # Money and counts are usually right-skewed; judge them on a signed log scale so that
        # big-but-normal values are not reported as errors.
        skewed = abs(col.stats.get("skew", 0.0)) > 2
        xt = np.sign(x) * np.log1p(np.abs(x)) if skewed else x
        q1, q3 = xt.quantile(0.25), xt.quantile(0.75)
        iqr = q3 - q1
        lo_t, hi_t = q1 - 3 * iqr, q3 + 3 * iqr
        iqr_mask = (xt < lo_t) | (xt > hi_t) if iqr > 0 else pd.Series(False, index=x.index)
        z = robust_z(xt)
        z_mask = z.abs() > 3.5
        both = iqr_mask & z_mask
        n_out = int(both.sum())
        inv = (lambda v: float(np.sign(v) * np.expm1(abs(v)))) if skewed else float
        lo, hi = inv(lo_t), inv(hi_t)
        outlier_summary[col.name] = {"iqr_fences": [lo, hi], "scale": "signed-log" if skewed else "linear",
                                     "iqr_outliers": int(iqr_mask.sum()), "robust_z_outliers": int(z_mask.sum()),
                                     "flagged": n_out}
        if n_out:
            pct = n_out / max(1, n_rows) * 100
            sql =(f"SELECT COUNT(*) AS value FROM {quote_ident(table)} WHERE {quote_ident(col.name)} < "
                   f"{sql_literal(float(lo))} OR {quote_ident(col.name)} > {sql_literal(float(hi))}")
            n_iqr = int(((x < lo) | (x > hi)).sum())
            f = fact(f"outliers_{col.name}", n_iqr, f"values of {col.name} outside the 3×IQR fences",
                     method="pandas", unit="rows", verify_sql=sql, sql=sql)
            top = x[both].sort_values(key=lambda v: -v.abs()).head(5)
            issues.append(QualityIssue("outliers", "low" if pct < 1 else "medium",
                                       f"{col.name} has extreme values (beyond 3×IQR and robust z > 3.5)",
                                       col.name, n_out, round(pct, 3),
                                       examples=[round(float(v), 4) for v in top], fact_id=f.id))

    completeness = 100 * (1 - missing_total / total_cells)
    uniqueness = 100 * (1 - (dup_rows + removed_dups) / max(1, n_rows + removed_dups))
    validity = 100 * (1 - invalid_cells / total_cells)
    consistency = 100 * (1 - inconsistent_cells / total_cells)
    weights = [0.3, 0.2, 0.25, 0.25]
    parts = [completeness, uniqueness, validity, consistency]
    score = float(sum(w * p for w, p in zip(weights, parts)))
    fact("quality_score", score, "overall data quality score (0-100)", method="model", unit="score",
         evidence={"kind": "weighted_sum", "weights": weights, "values": parts})
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    issues.sort(key=lambda i: (order.get(i.severity, 9), -i.count))
    return QualityReport(score=score,
                         dimensions={"completeness": completeness, "uniqueness": uniqueness,
                                     "validity": validity, "consistency": consistency},
                         issues=issues, duplicate_rows=dup_rows, total_missing_cells=missing_total,
                         outlier_summary=outlier_summary)
