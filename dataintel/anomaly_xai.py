"""Explainable AI for anomalies: a model says why a flagged period or record is unusual, with exact Shapley values.

Periods: contrastive TreeSHAP. An XGBoost classifier learns to tell the records behind an anomalous period from the
records behind comparable ordinary periods (the same point in the season, skipping other anomalies; every ordinary
period when those hold too few records). Exact TreeSHAP, XGBoost's built-in ``pred_contribs`` (no extra package),
splits each prediction over the columns, and a column's share of the mean absolute attribution says how much the model
relies on it. A column is only named when the data backs it: the period must differ from the comparable periods by more
than those differ from one another (a random-effects test whose sampling error comes from the records' own weights, so
neither day-to-day drift such as the weather nor a few heavy records can fake a pattern), at a level corrected for every
input the model could have picked (Bonferroni, 5% overall), and a column that differs only because the leading segment
does (fees are lower because the records are online) is an echo and is left out. The explanation leads with the
segment (a category, hour or weekday) that sets the period apart; numbers that still differ within that segment
describe its records (they were late, they were small). The named differences become facts that the Validation Agent
recomputes in SQL. Out-of-fold AUC says
how well the model tells the two apart (0.5 = chance). It is a readout, not the test: a segment that carries a small
part of the period (one site's cost doubling is +7% of the day) leaves most records ordinary and the AUC near 0.5, while
drift such as the weather lets the model tell any two days apart. When no column passes, the change was across the
board (more or fewer of the usual mix), not in one kind of record. A change that one record covers on its own (a single huge payment) is
named as that record: no pattern model can learn from one row, and calling it "broad" would be wrong.

What a record weighs depends on the metric, so the model compares what the metric is made of:
  number of records       every record weighs 1
  total of a measure      a record weighs |value| (no record above 1/30 of its side while the model learns)
  rate of a yes/no flag   the cases (flag = 1) for a rise, the non-cases (flag = 0) for a fall, each weighs 1
  average of a measure    a record weighs how far it lies past the usual average, in the anomaly's direction

Records: exact Shapley values of the outlier score itself (no surrogate). A measure left out of a coalition takes its
typical value (robust z = 0); the score is the one reported (the mean of the isolation rank and the largest-deviation
rank among all rows), so the values add up exactly to the record's score minus a typical record's score, and
measures that are extreme together (amount, fee and net amount of one huge payment) share the credit evenly.
"""
from __future__ import annotations

import logging
import math
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd

from .facts import format_value, quote_ident, sql_literal
from .profiling import FREQ_TRUNC, DatasetProfile

log = logging.getLogger(__name__)
Query = Callable[[str], pd.DataFrame]

METHOD = "contrastive TreeSHAP on an XGBoost classifier"
ROW_METHOD = "exact Shapley values of the outlier score"
MAX_BASE_PERIODS = 12  # comparable periods: the same point in the season, the most recent first
MIN_PERIOD_RECORDS = 15  # fewer weighted records in the period: too little to learn from
MIN_BASE_RECORDS = 40  # fewer in the comparable periods (a rare flag): compare with every ordinary period
MIN_BASE_PERIODS = 6  # fewer comparable periods (monthly data): too few to know how much periods vary; use every one
MAX_TRAIN = {0: 8000, 1: 4000}  # records sampled per class (0 = comparable, 1 = period); the facts use every record
EVAL_PER_CLASS = 400  # out-of-fold predictions kept per class: the AUC is computed on them and stored as evidence
ALPHA, MIN_PP, MIN_D = 0.05, 0.02, 0.1  # a named difference: significant at 5% overall (Bonferroni over the model's
# inputs, as the model searched them all) and at least 2 points (a share) or 0.1 standard deviations (an average)
ONE_RECORD = 0.5  # one record that covers at least half of the change explains it on its own
MIN_SHARE = 5.0  # columns with a smaller share of the attribution are not listed
MAX_DIMS, MAX_NUMERIC, MAX_LEVELS = 12, 15, 30
HOUR, DOW = "_hour", "_dayofweek"
TIME_LABEL = {HOUR: "hour of day", DOW: "day of week"}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PERIOD = "__xai_period"
SUB_DAILY = {"D", "W-MON", "MS", "QS", "YS"}  # periods that span several hours: hour of day can differ
MULTI_DAY = {"W-MON", "MS", "QS", "YS"}  # periods that span several days: day of week can differ


# --------------------------------------------------------------------------- what the metric is made of

def mass_kind(measure: str | None, agg: str, profile: DatasetProfile) -> str | None:
    if measure is None or agg == "count":
        return "records"
    if agg == "sum":
        return "value"
    if agg == "mean":
        return "cases" if measure in profile.flags else "excess"
    return None


def mass_label(kind: str, measure: str | None, direction: str) -> str:
    if kind == "cases":
        return f"{measure} cases" if direction == "spike" else f"records without {measure}"
    return {"records": "records", "value": f"total {measure}"}.get(
        kind, f"{'above' if direction == 'spike' else 'below'}-usual {measure}")


def to_float(s: pd.Series) -> np.ndarray:
    """Numbers as floats, yes/no flags as 1/0, anything else as NaN."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    if s.dtype == object:
        s = s.map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v)
    return pd.to_numeric(s, errors="coerce").astype(float).to_numpy()


def mass_weights(x: np.ndarray | None, kind: str, direction: str, base_mean: float | None, n: int) -> np.ndarray:
    if kind == "records" or x is None:
        return np.ones(n)
    if kind == "value":
        w = np.abs(x)
    elif kind == "cases":
        w = (x == (1 if direction == "spike" else 0)).astype(float)
    else:
        w = np.clip((1.0 if direction == "spike" else -1.0) * (x - float(base_mean or 0.0)), 0.0, None)
    return np.nan_to_num(w, nan=0.0)


# --------------------------------------------------------------------------- which periods to compare with

def comparable_periods(index: pd.DatetimeIndex, period: pd.Timestamp, m: int, exclude: set[pd.Timestamp],
                       k: int = MAX_BASE_PERIODS) -> list[pd.Timestamp]:
    """Up to k earlier periods at the same point in the season that were not flagged; later ones too when the period
    is near the start of the data."""
    pos, step = index.get_loc(period), (m if m > 1 else 1)
    out = [index[j] for j in range(pos - step, -1, -step) if index[j] not in exclude][:k]
    if len(out) < 4:
        out += [index[j] for j in range(pos + step, len(index), step) if index[j] not in exclude][:k - len(out)]
    return out


def _period_sql(profile: DatasetProfile) -> str:
    return f"date_trunc('{FREQ_TRUNC[profile.analysis_freq]}', {quote_ident(profile.time_column)})"  # type: ignore[index]


def period_where(profile: DatasetProfile, period: Any) -> str:
    return f"{_period_sql(profile)} = {sql_literal(pd.Timestamp(period))}"


def base_where(profile: DatasetProfile, base: dict[str, Any]) -> str:
    pe = _period_sql(profile)
    if base["mode"] == "same_season":
        return f"{pe} IN ({', '.join(sql_literal(pd.Timestamp(p)) for p in base['periods'])})"
    excluded = ", ".join(sql_literal(pd.Timestamp(p)) for p in base["exclude"])
    return f"{pe} IS NOT NULL" + (f" AND {pe} NOT IN ({excluded})" if excluded else "")


def base_name(base: dict[str, Any], freq: str | None) -> str:
    unit = FREQ_TRUNC.get(freq or "", "period")
    if base["mode"] == "same_season":
        n = len(base["periods"])
        return f"the {n} comparable {unit}{'s' if n != 1 else ''}"
    return f"ordinary {unit}s"


# --------------------------------------------------------------------------- SQL used to verify the facts

def _num_sql(col: str) -> str:
    return f"CAST({quote_ident(col)} AS DOUBLE)"


def mass_sql(profile: DatasetProfile, kind: str, measure: str | None, direction: str, base: dict[str, Any]) -> str:
    if kind == "records":
        return "1.0"
    x = _num_sql(measure)  # type: ignore[arg-type]
    if kind == "value":
        return f"ABS({x})"
    if kind == "cases":
        return f"CASE WHEN {x} = {1 if direction == 'spike' else 0} THEN 1.0 ELSE 0.0 END"
    mean = f"(SELECT AVG({x}) FROM {quote_ident(profile.table)} WHERE {base_where(profile, base)})"
    return f"GREATEST({1.0 if direction == 'spike' else -1.0} * ({x} - {mean}), 0.0)"


def feature_condition_sql(profile: DatasetProfile, column: str, value: Any) -> str:
    if column == HOUR:
        return f"EXTRACT(hour FROM {quote_ident(profile.time_column)}) = {int(value)}"  # type: ignore[arg-type]
    if column == DOW:
        return f"isodow({quote_ident(profile.time_column)}) - 1 = {int(value)}"  # type: ignore[arg-type]
    return f"{quote_ident(column)} IS NULL" if value is None else f"{quote_ident(column)} = {sql_literal(value)}"


def segment_sql(profile: DatasetProfile, xai: dict[str, Any], side: str, feature: dict[str, Any]) -> str:
    """The share of the side's weight with the feature's value (in %), or the feature's weighted average."""
    w = mass_sql(profile, xai["mass"], xai["measure"], xai["direction"], xai["base"])
    where = period_where(profile, xai["period"]) if side == "period" else base_where(profile, xai["base"])
    table = quote_ident(profile.table)
    if feature["kind"] == "numeric":
        x = _num_sql(feature["column"])
        return f"SELECT SUM(({w}) * {x}) / SUM({w}) FROM {table} WHERE ({where}) AND {x} IS NOT NULL"
    cond = feature_condition_sql(profile, feature["column"], feature["value"])
    return f"SELECT SUM(CASE WHEN {cond} THEN {w} ELSE 0.0 END) * 100.0 / SUM({w}) FROM {table} WHERE {where}"


def typical_sql(profile: DatasetProfile, xai: dict[str, Any]) -> str:
    """The typical record behind the one-record check: the median value in comparable periods for a total, their
    average for an average."""
    agg = "MEDIAN" if xai["mass"] == "value" else "AVG"
    return (f"SELECT {agg}({_num_sql(xai['measure'])}) FROM {quote_ident(profile.table)} "
            f"WHERE {base_where(profile, xai['base'])}")


# --------------------------------------------------------------------------- features

def _isna(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _py(value: Any) -> Any:
    if _isna(value):
        return None
    return value.item() if hasattr(value, "item") and not isinstance(value, pd.Timestamp) else value


def value_label(column: str, value: Any) -> str:
    if column == HOUR:
        return f"{int(value):02d}:00-{(int(value) + 1) % 24:02d}:00"
    if column == DOW:
        return DAYS[int(value)]
    return "(missing)" if value is None else str(value)


def _constant_within_periods(values: pd.Series, periods: pd.Series) -> bool:
    """True for a column that never varies inside a period (a year or weekday column, a per-day attribute): it would
    separate the period from the others by construction and explain nothing."""
    return bool(values.groupby(periods.to_numpy()).nunique(dropna=False).max() <= 1)


def candidate_columns(profile: DatasetProfile, measure: str | None) -> tuple[list[str], list[str]]:
    """Categories and numbers the model may use: never the metric's own measure or a formula partner of it."""
    leaks: set[str] = {measure} if measure else set()
    if measure:
        for rel in profile.relationships:
            if measure in {rel.target, *rel.inputs}:
                leaks |= {rel.target, *rel.inputs}
    dims = [d for d in profile.dimensions if d not in leaks
            and 2 <= (profile.column(d).n_unique if profile.column(d) else 0) <= 60][:MAX_DIMS]  # type: ignore[union-attr]
    nums = [c for c in [*profile.measures, *profile.flags] if c not in leaks][:MAX_NUMERIC]
    return dims, nums


def build_features(rows: pd.DataFrame, profile: DatasetProfile, dims: list[str], nums: list[str]
                   ) -> tuple[np.ndarray, list[str], list[tuple[str, Any] | None]]:
    """The model's inputs: one-hot columns for categories (their most common values, missing as a value of its own) and
    for the hour of day or day of week, numbers as they are. Returns X, the source column of every input, and for a
    one-hot input the (column, value) it stands for."""
    cols: list[np.ndarray] = []
    source: list[str] = []
    level: list[tuple[str, Any] | None] = []
    per = rows[PERIOD]
    for c in dims:
        v = rows[c]
        if v.nunique(dropna=False) < 2 or _constant_within_periods(v, per):
            continue
        for val in v.value_counts(dropna=False).index[:MAX_LEVELS]:
            missing = _isna(val)
            cols.append((v.isna() if missing else v == val).to_numpy(dtype=float))
            source.append(c)
            level.append((c, None if missing else _py(val)))
    for c in nums:  # as they are: centring on each period's mean would give every period's values (a 0/1 flag above
        x = to_float(rows[c])  # all) an offset of their own and let the model tell periods apart by it
        if np.isnan(x).all() or np.nanstd(x) == 0 or _constant_within_periods(pd.Series(x), per):
            continue
        cols.append(x)
        source.append(c)
        level.append(None)
    ts = pd.to_datetime(rows[profile.time_column], errors="coerce")
    for key, values, wanted in ((HOUR, ts.dt.hour, SUB_DAILY), (DOW, ts.dt.dayofweek, MULTI_DAY)):
        if profile.analysis_freq in wanted and values.nunique() > 1 and not _constant_within_periods(values, per):
            for val in sorted(values.dropna().unique()):
                cols.append((values == val).to_numpy(dtype=float))
                source.append(key)
                level.append((key, int(val)))
    X = np.column_stack(cols) if cols else np.empty((len(rows), 0))
    return X, source, level


# --------------------------------------------------------------------------- statistics

def _classifier(seed: int = 0) -> Any:
    import xgboost as xgb

    return xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5.0, reg_lambda=5.0, tree_method="hist", device="cpu", n_jobs=4,
                             random_state=seed, eval_metric="logloss")


def critical_z(n_tests: int, alpha: float = ALPHA) -> float:
    """|z| a difference needs when the model could have picked any of n_tests inputs (Bonferroni, two-sided)."""
    from statistics import NormalDist

    return float(NormalDist().inv_cdf(1 - alpha / (2 * max(int(n_tests), 1))))


def weighted_auc(labels: Any, scores: Any, weights: Any) -> float:
    """Chance that a random unit of the period's weight scores above a random unit of the comparable periods' weight,
    ties counting half (the weighted Mann-Whitney statistic). It equals the area under the weighted ROC curve but is
    computed by ranks, so it independently checks the AUC the model reported."""
    y, s, w = np.asarray(labels, int), np.asarray(scores, float), np.asarray(weights, float)
    order = np.argsort(s, kind="mergesort")
    y, s, w = y[order], s[order], w[order]
    _, start = np.unique(s, return_index=True)
    w0 = np.add.reduceat(np.where(y == 0, w, 0.0), start)
    w1 = np.add.reduceat(np.where(y == 1, w, 0.0), start)
    below = np.concatenate([[0.0], np.cumsum(w0)[:-1]])
    return float(np.sum(w1 * (below + 0.5 * w0)) / (w1.sum() * w0.sum()))


def effective_n(w: np.ndarray) -> float:
    """Kish's effective sample size: a handful of heavy records count as a handful, however many light ones there are."""
    s2 = float((w ** 2).sum())
    return float(w.sum()) ** 2 / s2 if s2 > 0 else 0.0


def auc_z(auc: float, labels: np.ndarray, weights: np.ndarray) -> float:
    """How many standard errors the AUC lies above chance (0.5), with effective sample sizes for weighted records."""
    n1, n0 = effective_n(weights[labels == 1]), effective_n(weights[labels == 0])
    if n1 <= 0 or n0 <= 0:
        return 0.0
    return float((auc - 0.5) / math.sqrt((n1 + n0 + 1) / (12 * n1 * n0)))


def difference_test(w: np.ndarray, side1: np.ndarray, side0: np.ndarray, x: np.ndarray | None = None,
                    hit: np.ndarray | None = None, min_n: float = 2.0) -> tuple[float, float] | None:
    """(z, effect) of the difference between two weighted groups: in the share with `hit` (effect in share points) or
    in the weighted average of x (effect in pooled standard deviations). None when a side has too little weight."""
    if x is not None:
        ok = ~np.isnan(x)
        side1, side0 = side1 & ok, side0 & ok
    w1, w0 = w[side1], w[side0]
    n1, n0 = effective_n(w1), effective_n(w0)
    if n1 < min_n or n0 < min_n:
        return None
    if hit is not None:
        p1, p0 = float(w1[hit[side1]].sum() / w1.sum()), float(w0[hit[side0]].sum() / w0.sum())
        p = (p1 * n1 + p0 * n0) / (n1 + n0)
        se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / n1 + 1 / n0))
        return (p1 - p0) / se, p1 - p0
    a, b = x[side1], x[side0]  # type: ignore[index]
    m1, m0 = float(np.sum(w1 * a) / w1.sum()), float(np.sum(w0 * b) / w0.sum())
    v1, v0 = float(np.sum(w1 * (a - m1) ** 2) / w1.sum()), float(np.sum(w0 * (b - m0) ** 2) / w0.sum())
    se, sd = math.sqrt(v1 / n1 + v0 / n0), math.sqrt((v1 + v0) / 2)
    if se == 0 or sd == 0:
        return None
    return (m1 - m0) / se, (m1 - m0) / sd


def period_test(w: np.ndarray, codes: np.ndarray, side1: np.ndarray, side0: np.ndarray, x: np.ndarray | None = None,
                hit: np.ndarray | None = None) -> tuple[float, float] | None:
    """(z, effect) of the period against the comparable periods, allowing for how much those differ from one another.

    Each period's share (with `hit`) or weighted average (of x) gets the sampling error it would have if its records
    were drawn from the comparable periods' records: the linearised error of a ratio, so a share carried by a few heavy
    records gets a large one, divided by the period's number of records (the period's own records would inflate its
    error exactly when it differs). The comparable periods then show how good that error is. When
    they differ by more, the excess is natural variation such as the weather from one day to the next
    (DerSimonian-Laird tau²); when they differ by less, the mix is fixed by design (every site reports 24 times a
    day) and the error is scaled down to what they show (as in the Hartung-Knapp-Sidik-Jonkman method). As that is
    estimated from k periods, the statistic is referred to a t distribution with k - 1 degrees of freedom and
    returned as the equivalent normal z. The effect is in share points, or in within-period standard deviations for
    an average."""
    from scipy import stats

    val = hit.astype(float) if hit is not None else x
    ok = ~np.isnan(val) & (w > 0)  # type: ignore[arg-type]
    p_mask, b_mask = side1 & ok, side0 & ok
    if effective_n(w[p_mask]) < 2 or b_mask.sum() < 2:
        return None
    wp, xp = w[p_mask], val[p_mask]  # type: ignore[index]
    wb, xb = w[b_mask], val[b_mask]  # type: ignore[index]
    _, inv = np.unique(codes[b_mask], return_inverse=True)
    sw = np.bincount(inv, wb)
    y_b = np.bincount(inv, wb * xb) / sw
    k = len(y_b)
    if k < 3:
        return None
    pooled = float(np.sum(wb * xb) / wb.sum())
    if hit is not None:  # kept off 0 and 1 by half a typical record
        centre = (float(np.sum(wb * xb)) + 0.5 * float(wb.mean())) / (float(wb.sum()) + float(wb.mean()))
    else:
        centre = pooled
    y_p = float(np.sum(wp * xp) / wp.sum())
    dev = (xb - centre) if hit is not None else (xb - y_b[inv])
    unit = float(np.mean(wb ** 2 * dev ** 2)) / float(np.mean(wb)) ** 2  # error of one record's worth
    if unit <= 0:
        return None
    v_p, v_b = unit / len(wp), unit / np.bincount(inv)
    W = 1 / v_b
    q = float(np.sum(W * (y_b - float(np.sum(W * y_b) / W.sum())) ** 2))
    if q < k - 1:  # less spread than random records give: a fixed mix
        phi, tau2 = max(q / (k - 1), 0.01), 0.0
    else:
        C = float(W.sum() - np.sum(W ** 2) / W.sum())
        phi, tau2 = 1.0, (max(0.0, (q - (k - 1)) / C) if C > 0 else 0.0)
    Wr = 1 / (phi * v_b + tau2)
    mu, var_mu = float(np.sum(Wr * y_b) / Wr.sum()), float(1 / Wr.sum())
    t = (y_p - mu) / math.sqrt(phi * v_p + tau2 + var_mu)
    p = float(2 * stats.t.sf(abs(t), k - 1))
    z = math.copysign(min(float(stats.norm.isf(max(p / 2, 1e-300))), 37.0), t)
    if hit is not None:
        return z, y_p - pooled
    sd = math.sqrt(float(np.sum(wb * (xb - y_b[inv]) ** 2) / wb.sum()))  # within-period spread
    return (z, (y_p - pooled) / sd) if sd > 0 else None


def _round_sig(a: np.ndarray, digits: int = 6) -> np.ndarray:
    return np.array([float(f"{v:.{digits}g}") for v in a], dtype=float)


def _sample(ii: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(ii, cap, replace=False)) if len(ii) > cap else ii


# --------------------------------------------------------------------------- the explanation in words

def _pct(v: float) -> str:
    return f"{v:.0f}%" if abs(v) >= 10 or v == 0 else f"{v:.1f}%"


def stated_features(x: dict[str, Any]) -> list[dict[str, Any]]:
    """The columns the explanation names, backed by the data and no echo of the leading segment: up to two segments,
    then one number that describes their records (two numbers when no segment stands out)."""
    st = [f for f in x.get("features") or [] if f.get("stated")]
    segs = [f for f in st if f["kind"] != "numeric"][:2]
    return segs + [f for f in st if f["kind"] == "numeric"][:1 if segs else 2]


Cite = Callable[[str, str], str]  # (key in the explanation's fact_ids, plain text) -> the text to show


def _plain(key: str, text: str) -> str:
    return text


def number_text(f: dict[str, Any], rank: int = 0, c: Cite = _plain) -> str:
    more = f["period_avg"] > f["base_avg"]
    if f.get("flag"):
        return (f"{'more' if more else 'fewer'} {f['column']} ({c(f'period_{rank}', _pct(f['period_avg'] * 100))} "
                f"vs {c(f'base_{rank}', _pct(f['base_avg'] * 100))} of them)")
    return (f"{'higher' if more else 'lower'} {f['column']} ({c(f'period_{rank}', format_value(f['period_avg']))} "
            f"vs {c(f'base_{rank}', format_value(f['base_avg']))} on average)")


def record_text(x: dict[str, Any], c: Cite = _plain) -> str:
    r = x["record"]
    ctx = ", ".join(f"{k} = {value_label(k, v)}" for k, v in r["context"].items())
    return (f"a single record{f' ({ctx})' if ctx else ''} with {x['measure']} = "
            f"{c('record', format_value(r['value']))}, where a typical record has "
            f"{c('typical', format_value(r['typical']))}: on its own it covers "
            f"{c('record_share', format(r['share_pct'], '.0f') + '%')} of the change")


def _not_named_reason(f: dict[str, Any], x: dict[str, Any]) -> str:
    unit = FREQ_TRUNC.get(x.get("freq") or "", "period")
    if f.get("z") is not None and abs(f["z"]) >= x.get("z_crit", 3.0):
        return f"{f['label']} differs by too little to matter"
    return f"{f['label']} varies as much from one ordinary {unit} to the next"


def unnamed_driver(x: dict[str, Any]) -> dict[str, Any] | None:
    """The rule-based largest contributor when the data does not back it as a difference of its own."""
    f = next((f for f in x.get("features") or [] if f.get("from_driver")), None)
    return f if f is not None and not f.get("significant") and not x.get("record") else None


def driver_note(x: dict[str, Any], c: Cite = _plain) -> str:
    f = unnamed_driver(x)
    if f is None:
        return ""
    why = ("a difference too small to matter" if f.get("z") is not None and abs(f["z"]) >= x.get("z_crit", 3.0)
           else "within the usual variation")
    return (f" The largest contributor above, {f['label']} = {f['value_label']}, made up "
            f"{c('driver_period', _pct(f['period_pct']))} of the {x['mass_label']} vs "
            f"{c('driver_base', _pct(f['base_pct']))} in {x['base_name']}: {why}.")


def sentence(x: dict[str, Any], cite: Callable[[str], str] | None = None) -> str:
    """The explanation in words. With cite (fact id -> "value [F12]"), every number the facts cover is cited."""
    ids = x.get("fact_ids") or {}

    def c(key: str, text: str) -> str:
        return cite(ids[key]) if cite is not None and ids.get(key) else text

    base, mass = x["base_name"], x["mass_label"]
    auc = f"AUC {c('auc', format(x['auc'], '.2f'))}, where 0.5 is chance"
    if not x["clear"]:
        unit = FREQ_TRUNC.get(x.get("freq") or "", "period")
        if x.get("record"):
            text = (f"XAI model: no pattern sets this period's records apart from {base}; the change comes from "
                    f"{record_text(x, c)}.")
        else:
            text = (f"XAI model: no column sets this period's {mass} apart from {base} by more than the usual "
                    f"variation from one {unit} to the next, so the change was across the board, not in one kind of "
                    "record." + driver_note(x, c))
        top = (x.get("features") or [None])[0]
        if top is not None and x["auc"] >= 0.7:
            return text + (f" The model does tell them apart ({auc}), mostly by {top['label']}, but "
                           f"{_not_named_reason(top, x)} ({METHOD}).")
        return text + f" ({METHOD}; {auc}.)"
    ranked = list(enumerate(stated_features(x)))
    segs = [(r, f) for r, f in ranked if f["kind"] != "numeric"]
    nums = [(r, f) for r, f in ranked if f["kind"] == "numeric"]
    if segs:
        r, f = segs[0]
        text = (f"XAI model: what sets this period's {mass} apart from {base} is {f['label']} = {f['value_label']}: "
                f"it made up {c(f'period_{r}', _pct(f['period_pct']))} of the {mass} vs "
                f"{c(f'base_{r}', _pct(f['base_pct']))} in {base} "
                f"({c(f'share_{r}', format(f['share_pct'], '.0f') + '%')} of the SHAP attribution).")
        for r, f in segs[1:]:
            text += (f" Also {f['label']} = {f['value_label']}: {c(f'period_{r}', _pct(f['period_pct']))} vs "
                     f"{c(f'base_{r}', _pct(f['base_pct']))}.")
        for r, f in nums:
            text += f" These records also had {number_text(f, r, c)}."
    else:
        (r0, f0), more = nums[0], nums[1:]
        text = (f"XAI model: no segment sets this period's {mass} apart from {base}; what differs is "
                f"{number_text(f0, r0, c)} ({c(f'share_{r0}', format(f0['share_pct'], '.0f') + '%')} of the SHAP "
                "attribution)" + "".join(f", and {number_text(f, r, c)}" for r, f in more) + ".")
    if x.get("record"):
        text += f" Besides, {record_text(x, c)}."
    text += driver_note(x, c)
    if x["auc"] < 0.6:
        return text + (f" The period's other records look ordinary, so the model tells the period apart only weakly "
                       f"({METHOD}; {auc}).")
    return text + f" ({METHOD}; {auc}.)"


# --------------------------------------------------------------------------- period explanation

def _fetch(query: Query, profile: DatasetProfile, columns: list[str], where: str) -> pd.DataFrame:
    cols = ", ".join(quote_ident(c) for c in dict.fromkeys(columns))
    return query(f"SELECT {cols}, {_period_sql(profile)} AS {PERIOD} FROM {quote_ident(profile.table)} WHERE {where}")


def explain_period(query: Query, profile: DatasetProfile, measure: str | None, agg: str, direction: str,
                   period: pd.Timestamp, index: pd.DatetimeIndex, season: int, flagged: set[pd.Timestamp],
                   actual: float | None = None, expected: float | None = None, seed: int = 0,
                   driver: tuple[str, Any] | None = None) -> dict[str, Any] | None:
    """Why the period is unusual, from a model (see the module docstring). None when the metric has no record-level
    make-up to compare; {"skipped": reason} when there are too few records to learn from. The result holds the
    out-of-fold evaluation set under "_eval" (labels, scores, weights) for the AUC fact; the caller removes it.
    driver, the rule-based decomposition's largest contributor (column, value), is tested the same way, so the two
    explanations never silently disagree."""
    kind = mass_kind(measure, agg, profile)
    if kind is None or not profile.time_column or not profile.analysis_freq:
        return None
    dims, nums = candidate_columns(profile, measure)
    wanted = [profile.time_column, *dims, *nums, *([measure] if measure else [])]
    p_where = period_where(profile, period)
    base: dict[str, Any] = {"mode": "same_season",
                            "periods": [p.isoformat() for p in comparable_periods(index, period, season, flagged)]}

    def load(base: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float | None]:
        if base["mode"] == "same_season" and not base["periods"]:
            return pd.DataFrame(), np.empty(0), np.empty(0, int), None
        rows = _fetch(query, profile, wanted, f"({p_where}) OR ({base_where(profile, base)})")
        y = (pd.to_datetime(rows[PERIOD]) == pd.Timestamp(period)).to_numpy(dtype=int)
        x = to_float(rows[measure]) if measure else None
        mean = float(np.nanmean(x[y == 0])) if kind == "excess" and x is not None and (y == 0).any() else None
        return rows, mass_weights(x, kind, direction, mean, len(rows)), y, mean

    rows, w, y, mean = load(base)
    if len(base["periods"]) < MIN_BASE_PERIODS or int(((y == 0) & (w > 0)).sum()) < MIN_BASE_RECORDS:
        base = {"mode": "all_unflagged", "exclude": sorted(p.isoformat() for p in {*flagged, pd.Timestamp(period)})}
        rows, w, y, mean = load(base)
    n1, n0 = int(((y == 1) & (w > 0)).sum()), int(((y == 0) & (w > 0)).sum())
    if n1 < MIN_PERIOD_RECORDS or n0 < MIN_BASE_RECORDS:
        return {"skipped": f"too few records to learn from ({n1:,} in the period, {n0:,} in comparable periods)",
                "method": METHOD}
    X, source, level = build_features(rows, profile, dims, nums)
    if X.shape[1] == 0:
        return {"skipped": "no column to compare the records by", "method": METHOD}

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    idx = np.concatenate([_sample(np.flatnonzero((y == c) & (w > 0)), MAX_TRAIN[c], rng) for c in (0, 1)])
    Xt, yt, tw = X[idx], y[idx], w[idx].copy()
    if kind in ("value", "excess"):  # one giant record must not decide what the model learns
        for c in (0, 1):
            tw[yt == c] = np.minimum(tw[yt == c], tw[yt == c].sum() / 30)
    for c in (0, 1):  # each class carries half of the training weight; within a class records weigh by the metric
        tw[yt == c] *= (len(idx) / 2) / tw[yt == c].sum()
    oof = np.zeros(len(idx))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(Xt, yt):
            m = _classifier(seed)
            m.fit(Xt[tr], yt[tr], sample_weight=tw[tr])
            oof[te] = m.predict_proba(Xt[te])[:, 1]
        model = _classifier(seed)
        model.fit(Xt, yt, sample_weight=tw)
    ev = np.concatenate([_sample(np.flatnonzero(yt == c), EVAL_PER_CLASS, rng) for c in (0, 1)])
    labels, scores, weights = yt[ev].astype(int), np.round(oof[ev], 6), _round_sig(tw[ev])
    auc = float(roc_auc_score(labels, scores, sample_weight=weights))
    z = auc_z(auc, labels, weights)

    booster = model.get_booster()
    dm = xgb.DMatrix(Xt)
    contrib = booster.predict(dm, pred_contribs=True)
    additivity = float(np.max(np.abs(contrib.sum(axis=1) - booster.predict(dm, output_margin=True))))
    contrib = contrib[:, :-1]  # the last column is the bias
    src = np.asarray(source)
    names = list(dict.fromkeys(source))
    group = np.column_stack([contrib[:, src == c].sum(axis=1) for c in names])
    imp = (tw[:, None] * np.abs(group)).sum(axis=0) / tw.sum()
    attribution = {c: float(v) for c, v in zip(names, imp)}
    total = float(imp.sum()) or 1.0

    # The data behind each column the model leans on, on every record (not the training sample)
    is_p, is_b = y == 1, y == 0
    codes = pd.factorize(rows[PERIOD])[0]
    ts = pd.to_datetime(rows[profile.time_column], errors="coerce")
    features: list[dict[str, Any]] = []
    hits: dict[int, np.ndarray] = {}  # a segment's records, by the feature's position in `features`
    zc = critical_z(X.shape[1])

    def segment(c: str, value: Any, hit: np.ndarray, f: dict[str, Any]) -> None:
        hits[len(features)] = hit
        f.update(kind="time" if c in TIME_LABEL else "category", value=value, value_label=value_label(c, value),
                 period_pct=float(w[is_p & hit].sum() / w[is_p].sum() * 100),
                 base_pct=float(w[is_b & hit].sum() / w[is_b].sum() * 100))
        f["direction"] = "more" if f["period_pct"] > f["base_pct"] else "less"
        test = period_test(w, codes, is_p, is_b, hit=hit)
        f["significant"] = bool(test and abs(test[0]) >= zc and abs(test[1]) >= MIN_PP)
        f["z"] = test[0] if test else None
    for c in sorted(names, key=lambda n: -attribution[n]):
        share = attribution[c] / total * 100
        if features and (share < MIN_SHARE or len(features) >= 5):
            break
        f: dict[str, Any] = {"column": c, "label": TIME_LABEL.get(c, c), "share_pct": share}
        if level[source.index(c)] is None:  # a number: compare its weighted averages
            xc = to_float(rows[c])
            ok = ~np.isnan(xc)
            wp, wb = float(np.sum(w[is_p & ok])), float(np.sum(w[is_b & ok]))
            if wp <= 0 or wb <= 0:
                continue
            f.update(kind="numeric", period_avg=float(np.sum((w * np.nan_to_num(xc))[is_p & ok]) / wp),
                     base_avg=float(np.sum((w * np.nan_to_num(xc))[is_b & ok]) / wb))
            f["direction"] = "higher" if f["period_avg"] > f["base_avg"] else "lower"
            f["flag"] = c in profile.flags
            test = period_test(w, codes, is_p, is_b, x=xc)
            f["significant"] = bool(test and abs(test[0]) >= zc and abs(test[1]) >= MIN_D)
        else:  # a category: the value whose one-hot input carries most of the column's attribution
            cols_j = np.flatnonzero(src == c)
            j = cols_j[int(np.argmax((tw[:, None] * np.abs(contrib[:, cols_j])).sum(axis=0)))]
            value = level[j][1]  # type: ignore[index]
            if c == HOUR:
                hit = (ts.dt.hour == value).to_numpy()
            elif c == DOW:
                hit = (ts.dt.dayofweek == value).to_numpy()
            else:
                hit = (rows[c].isna() if value is None else rows[c] == value).to_numpy()
            segment(c, value, hit, f)
            features.append(f)
            continue
        f["z"] = test[0] if test else None
        features.append(f)
    # The rule-based decomposition's largest contributor faces the same test (already tested if the model picked it)
    if driver is not None and driver[0] in attribution and driver[0] in rows.columns:
        c, value = driver[0], _py(driver[1])
        same = next((f for f in features if f["column"] == c and f.get("value") == value), None)
        if same is not None:
            same["from_driver"] = True
        else:
            f = {"column": c, "label": c, "share_pct": attribution[c] / total * 100, "from_driver": True}
            segment(c, value, (rows[c].isna() if value is None else rows[c] == value).to_numpy(), f)
            features.append(f)
    # One record that covers the change on its own (a single huge payment, one absurd delivery time)
    record, lone = None, None
    if kind in ("value", "excess") and measure and actual is not None and expected is not None and actual != expected:
        xm = to_float(rows[measure])
        inside = np.flatnonzero(is_p & ~np.isnan(xm))
        if len(inside):
            typical = float(np.nanmedian(xm[is_b])) if kind == "value" else float(mean)  # type: ignore[arg-type]
            n_p = len(inside)
            share = (xm[inside] - typical) / (1 if kind == "value" else n_p) / (actual - expected)
            k = int(np.argmax(share))
            if share[k] >= ONE_RECORD:
                lone = int(inside[k])
                record = {"value": float(xm[lone]), "typical": typical, "share_pct": float(share[k] * 100),
                          "n_period": n_p, "agg": "max" if actual > expected else "min",
                          "context": {c: _py(rows[c].iloc[lone]) for c in dims[:3]},
                          "time": pd.Timestamp(ts.iloc[lone]).isoformat() if pd.notna(ts.iloc[lone]) else None}

    def retest(f: dict[str, Any], side1: np.ndarray, side0: np.ndarray, record_level: bool = False) -> bool:
        """Does the difference survive on these records?"""
        xc = to_float(rows[f["column"]]) if f["kind"] == "numeric" else None
        hit = hits.get(next(i for i, g in enumerate(features) if g is f))
        test = (difference_test(w, side1, side0, x=xc, hit=hit, min_n=10) if record_level else
                period_test(w, codes, side1, side0, x=xc, hit=hit))
        return test is None or abs(test[0]) >= zc

    # The segments a lone record belongs to (its hour, its region) carry more of the change only because of it
    if lone is not None:
        without = np.ones(len(rows), dtype=bool)
        without[lone] = False
        for f in features:
            if f["significant"] and not retest(f, is_p & without, is_b):
                f["echo_of"] = "record"
    # A column whose difference vanishes among the records of the leading segment only echoes it
    lead = next((f for f in features if f["significant"] and not f.get("echo_of") and f["kind"] != "numeric"), None)
    if lead is not None:
        g = hits[next(i for i, f in enumerate(features) if f is lead)]
        for f in features:
            if f is not lead and f["significant"] and not f.get("echo_of") and not retest(f, is_p & g, is_b & g, True):
                f["echo_of"] = lead["column"]
    for f in features:
        f["stated"] = bool(f["significant"] and not f.get("echo_of"))
    clear = any(f["stated"] for f in features)  # the data decides, not the AUC (see the module docstring)

    n_base_periods = len(base["periods"]) if base["mode"] == "same_season" else \
        int(pd.to_datetime(rows[PERIOD])[is_b].nunique())
    out: dict[str, Any] = {
        "method": METHOD, "mass": kind, "mass_label": mass_label(kind, measure, direction), "measure": measure,
        "agg": agg, "direction": direction, "period": pd.Timestamp(period).isoformat(), "base": base,
        "base_name": base_name(base, profile.analysis_freq), "n_base_periods": n_base_periods,
        "n_period": n1, "n_base": n0, "n_train": int(len(idx)), "n_inputs": int(X.shape[1]),
        "auc": auc, "z": z, "z_crit": zc, "clear": clear, "shap_additivity_error": additivity, "base_mean": mean,
        "freq": profile.analysis_freq,
        "features": features, "attribution": attribution, "record": record,
        "_eval": {"labels": labels.tolist(), "scores": scores.tolist(), "weights": weights.tolist()},
    }
    out["sentence"] = sentence(out)
    return out


# --------------------------------------------------------------------------- record explanation

def _avg_rank(sorted_values: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Average rank (1-based, ties averaged, as scipy's rankdata) of each v among sorted_values."""
    return (np.searchsorted(sorted_values, v, "left") + np.searchsorted(sorted_values, v, "right") + 1) / 2


def explain_rows(model: Any, Z: pd.DataFrame, iso: np.ndarray, maxz: np.ndarray, flagged: np.ndarray
                 ) -> dict[str, Any] | None:
    """Exact Shapley values of each flagged row's outlier score (see the module docstring), as shares of its positive
    attribution, plus the largest gap between a row's values and its score minus a typical row's (0 = exact)."""
    n, F = Z.shape
    if F < 2 or F > 12 or n < 50 or not len(flagged):
        return None
    Zv = Z.to_numpy(dtype=float)
    iso_sorted, z_sorted = np.sort(iso), np.sort(maxz)
    masks = ((np.arange(2 ** F)[:, None] >> np.arange(F)) & 1).astype(bool)
    size = masks.sum(axis=1)
    weight = np.array([math.factorial(s) * math.factorial(F - s - 1) / math.factorial(F) for s in range(F)])
    X = np.concatenate([np.where(masks, Zv[i], 0.0) for i in flagged])  # every coalition of every flagged row
    v_all = (_avg_rank(iso_sorted, -model.score_samples(X)) + _avg_rank(z_sorted, np.abs(X).max(axis=1))) / (2 * n)
    per_row, gap = [], 0.0
    for r in range(len(flagged)):
        v = v_all[r * 2 ** F:(r + 1) * 2 ** F]
        phi = np.empty(F)
        for j in range(F):
            s = np.flatnonzero(~masks[:, j])
            phi[j] = float(np.sum(weight[size[s]] * (v[s | (1 << j)] - v[s])))
        gap = max(gap, abs(float(phi.sum()) - float(v[-1] - v[0])))
        pos = np.clip(phi, 0.0, None)
        tot = float(pos.sum())
        per_row.append([] if tot <= 0 else
                       [{"feature": Z.columns[j], "share_pct": float(pos[j] / tot * 100)}
                        for j in np.argsort(-pos, kind="stable")[:3] if pos[j] / tot * 100 >= MIN_SHARE])
    return {"method": ROW_METHOD, "baseline": "a typical record (every measure at its median)", "n_features": F,
            "features": list(Z.columns), "efficiency_gap": gap, "per_row": per_row}
