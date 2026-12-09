"""Anomaly detection with explanations.

Time anomalies: several metrics (the main measure, record volume, rates of
yes/no columns and averages of other measures) are aggregated per period,
decomposed with robust STL (trend + seasonality), and residuals scored with a
robust z-score whose spread is calibrated on the real noise: the MAD of the
residuals is corrected for the noise the fit absorbs and the noise in the
expected value, season positions that are usually zero (closed days or
hours) are left out of it, and positions that are clearly noisier or calmer
than the rest (busy weekends) get their own level. A run of moderate same-direction deviations that is
significant as a whole is flagged as one incident. A series that is zero in most periods (a discount used only on
promo days, a rare yes/no flag, sparse counts) has a median and MAD of zero, so
it is compared with the average of its season position and scored with a plain
z-score instead, and its deviation is given in the metric's own units: a
percentage of a near-zero expected value is meaningless. Each anomaly is then
explained:
  * which segments drove it (contribution of every category vs its own seasonal baseline),
  * whether it came from volume (more records) or value (bigger records),
  * whether it could be a data problem (missing values, duplicates, few records).
Each period is also explained by an XAI model (anomaly_xai): contrastive
TreeSHAP on an XGBoost classifier that tells the period's records from those of
comparable ordinary periods, with the data behind its leading columns stated as
facts the Validation Agent recomputes in SQL.
Row anomalies: an Isolation Forest over all measures, with each flagged row
explained by the features that are furthest from typical and by exact Shapley
values of its outlier score.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import pandas as pd

from .anomaly_xai import explain_period, explain_rows, segment_sql, stated_features, typical_sql, unnamed_driver
from .facts import FactRegistry, Filter, MetricSpec, format_value, quote_ident, sql_literal, to_jsonable
from .profiling import FREQ_TRUNC, DatasetProfile
from .quality import robust_z
from .timeseries import Series, build_series

log = logging.getLogger(__name__)
AGENT = "anomaly_detection"
Query = Callable[[str], pd.DataFrame]


@dataclass
class Driver:
    dimension: str
    value: Any
    actual: float
    expected: float
    contribution: float
    share_pct: float
    fact_id: str | None = None
    baseline_share_pct: float = 0.0  # the segment's usual share; share_pct far above it = a real driver


@dataclass
class TimeAnomaly:
    metric: str
    measure: str | None
    agg: str
    period: str
    actual: float
    expected: float
    deviation_pct: float | None
    z_score: float
    direction: str
    drivers: list[Driver] = field(default_factory=list)
    decomposition: dict[str, float] | None = None
    data_checks: list[str] = field(default_factory=list)
    explanation: str = ""
    fact_ids: dict[str, str] = field(default_factory=dict)
    unit: str | None = None  # "fraction" for rates of yes/no flags (shown as %)
    also_flagged: list[str] = field(default_factory=list)  # other metrics unusual in the same period and direction
    zero_share: float | None = None  # set when the series is zero in most periods (compared with its average)
    incident_periods: int = 1  # consecutive periods in this metric's incident that deviate the same way
    xai: dict[str, Any] | None = None  # the XAI model's explanation (anomaly_xai.explain_period)


@dataclass
class RowAnomaly:
    row: int
    score: float
    context: dict[str, Any]
    reasons: list[str]
    xai: list[dict[str, Any]] = field(default_factory=list)  # measures that push its outlier score up (TreeSHAP)


@dataclass
class AnomalyReport:
    time_anomalies: list[TimeAnomaly]
    row_anomalies: list[RowAnomaly]
    metrics_scanned: list[str]
    notes: list[str] = field(default_factory=list)
    series: dict[str, dict[str, Any]] = field(default_factory=dict)
    row_xai: dict[str, Any] | None = None  # how the records' Shapley values were computed

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


# --------------------------------------------------------------------------- detection on one series

INTERMITTENT_ZERO_SHARE = 0.5


def zero_share(y: pd.Series) -> float:
    """Share of periods whose value is exactly zero."""
    v = y.dropna()
    return float((v == 0).mean()) if len(v) else 0.0


def is_intermittent(y: pd.Series) -> bool:
    """True when the series is zero in more than half of its periods: a discount used only on promo days, the rate
    of a rare yes/no flag with few records per period, sparse counts. Its median and MAD are zero, so trend +
    seasonality and the robust z have nothing to anchor on. Robust STL then chases single points, and the plain fit
    smears one spike over the neighbouring periods: a single flash sale made eight ordinary zero-discount days look
    like drops of -100% (z down to -149)."""
    return zero_share(y) > INTERMITTENT_ZERO_SHARE


def deviation_pct(actual: float, expected: float, level: float) -> float | None:
    """Deviation from the expected value in percent, or None when the expected value is no base for a percentage:
    smaller than a tenth of the series' typical level (its median absolute value), which is zero for a series that
    is zero in most periods. A percentage of a near-zero base explodes (a mostly-zero discount column once showed
    +98,014%), so the difference in the metric's own units is reported instead."""
    if not (level > 0 and abs(expected) >= 0.1 * level):
        return None
    return (actual - expected) / abs(expected) * 100


def has_seasonality(y: pd.Series, m: int) -> bool:
    """STL needs a season longer than one period and at least two full seasons plus one period."""
    return m > 1 and len(y) >= 2 * m + 1


def _stl_settings(n: int, m: int) -> dict[str, int | None]:
    """STL settings shared by the expected values and by the spread they are judged against.

    Daily data gets a monthly trend window: STL's default for a weekly season is 15 days, which absorbs half of a
    week-long incident into the trend. With at least six full seasons, each season position (every Tuesday, every
    9 o'clock hour) is smoothed over 13 seasons instead of STL's default 7: with 7 the seasonal fit follows noise
    (an expected Tuesday rests on about three Tuesdays' worth of weight), so the expected value itself is noisy and
    robust STL rejects 7-13% of ordinary days. With fewer seasons the default is kept: each position then has only
    three to five values, and the wider window made robust STL unstable (it switched to the plain fit, or absorbed a
    planted spike in four years of monthly churn)."""
    return {"period": m, "trend": 31 if m == 7 and n >= 62 else None, "seasonal": 13 if n >= 6 * m else 7}


def _stl(y: pd.Series | np.ndarray, m: int, robust: bool) -> Any:
    from statsmodels.tsa.seasonal import STL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return STL(np.asarray(y, dtype=float), robust=robust, **_stl_settings(len(y), m)).fit()


def expected_values(y: pd.Series, m: int) -> pd.Series:
    """Expected level per period: robust STL trend + seasonality (rolling median when too short; see _stl_settings).

    Robust STL can collapse on a smooth series: the fit becomes exact on some points and weights out the rest (a
    steadily growing subscription count had 22 of 47 months weighted out and a residual MAD of 0.0002). When more
    than a quarter of the points are weighted out, the plain fit is used.

    A series that is zero in most periods (see is_intermittent) is compared with the average of its season position
    (every Monday, every January), or with its overall average when it covers fewer than two full seasons. For counts
    and rates the average is the expected value; a median would be zero.
    """
    y = y.astype(float)
    if is_intermittent(y):
        if has_seasonality(y, m):
            return y.groupby(np.arange(len(y)) % m).transform("mean")
        return pd.Series(float(y.mean()), index=y.index)
    if has_seasonality(y, m):
        res = _stl(y, m, robust=True)
        if float(np.mean(np.asarray(res.weights) < 0.5)) > 0.25:
            res = _stl(y, m, robust=False)
        return pd.Series(np.asarray(res.trend) + np.asarray(res.seasonal), index=y.index)
    return y.rolling(7, center=True, min_periods=3).median()


def usually_open(y: pd.Series, m: int) -> np.ndarray:
    """Season positions that are usually non-zero (trading days, open hours): those whose median is not zero. Every
    position counts when the series has no usable seasonality."""
    if not has_seasonality(y, m):
        return np.ones(len(y), dtype=bool)
    pos = np.arange(len(y)) % m
    return (y.fillna(0.0).groupby(pos).median() != 0).reindex(pos).to_numpy()


NOISE_VALUES = 12_000  # white-noise values per calendar: the shares then vary by about 2% or less between seeds


@lru_cache(maxsize=256)
def _noise_shares(n: int, m: int, open_bytes: bytes) -> tuple[float, float]:
    """What the plain STL fit does to pure noise on this calendar: (share of the noise variance left in its residuals,
    share carried into its fitted values), measured with unit white noise on the usually-open positions, in 4 to 64
    probes of the series' length. The seed is fixed, so the validator recomputes exactly the same z."""
    open_ = np.frombuffer(open_bytes, dtype=bool)
    probes = int(min(64, max(4, np.ceil(NOISE_VALUES / n))))
    rng = np.random.default_rng(0)
    kept = carried = 0.0
    for _ in range(probes):
        noise = rng.standard_normal(n) * open_
        res = _stl(noise, m, robust=False)
        fit = np.asarray(res.trend) + np.asarray(res.seasonal)
        kept += float(np.mean((noise - fit)[open_] ** 2))
        carried += float(np.mean(fit[open_] ** 2))
    return kept / probes, carried / probes


POSITION_MIN_VALUES = 10  # values a season position needs before its own noise level is measured
BIWEIGHT_LOG_VAR = 0.5 / 0.867  # n * variance of the log biweight scale of n normal values (87% efficiency)


def _biweight_sd(x: np.ndarray, c: float = 9.0) -> float:
    """Biweight midvariance scale (as a standard deviation). As robust as the median absolute deviation but about
    87% efficient on normal noise instead of 37%, so 100 values measure a position's noise to about 7% instead of
    11%; with the MAD, chance differences between positions added false flags on series with even noise."""
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad <= 0:
        return 0.0
    u = (x - med) / (c * mad)
    inside = np.abs(u) < 1
    num = len(x) * float(np.sum(((x - med) ** 2 * (1 - u ** 2) ** 4)[inside]))
    den = float(np.sum(((1 - u ** 2) * (1 - 5 * u ** 2))[inside])) ** 2
    return float(np.sqrt(num / den)) if den > 0 else 0.0


def position_noise_ratios(r: np.ndarray, open_: np.ndarray, m: int) -> np.ndarray:
    """Noise level of each period's season position relative to the series' typical level (1 = typical).

    Season positions can differ in noise: weekend sales are often bigger and twice as variable as weekday sales.
    One spread for every period then turned ordinary weekends into anomalies: 6-18 false flags in two years of daily
    data whose weekends are twice as noisy (now 0-2), 101 in 20 such one-year series (now 6). Each usually-open
    position with at least
    POSITION_MIN_VALUES values gets the biweight scale of its residuals; the log scales are shrunk towards their
    mean by how much they differ beyond sampling noise (empirical Bayes: between-position variance tau2, counted
    only beyond twice the sampling variance). Positions that differ by chance therefore keep the common spread
    (series with even noise are scored exactly as before), and positions that clearly differ keep most of their
    own. With fewer values per position (four years of months) every ratio stays 1: four values cannot tell a
    noisy month from a spike, and per-month scales hid the planted churn spike of the saas sample."""
    pos = np.arange(len(r)) % m
    logs, var, kept_pos = [], [], []
    for p in range(m):
        x = r[(pos == p) & open_]
        if len(x) < POSITION_MIN_VALUES:
            continue
        s = _biweight_sd(x)
        if s > 0:
            logs.append(np.log(s))
            var.append(BIWEIGHT_LOG_VAR / len(x))
            kept_pos.append(p)
    ratio = np.ones(m)
    if len(logs) >= 2:
        logs_a, var_a = np.array(logs), np.array(var)
        tau2 = max(0.0, float(logs_a.var(ddof=1)) - 2.0 * float(var_a.mean()))
        ratio[kept_pos] = np.exp(tau2 / (tau2 + var_a) * (logs_a - logs_a.mean()))
    return ratio[pos]


def deviation_spread(y: pd.Series, m: int, open_: np.ndarray) -> np.ndarray:
    """Standard deviation of an ordinary period's deviation from its expected value, per period, for a series with
    seasonality.

    STL's own residuals understate it twice. The fit absorbs part of every point, about a third of its noise
    variance with the default seasonal window, so the residuals are smaller than the noise; and the expected value
    carries noise of its own, which an anomaly (weighted out by robust STL) does not share. Measured on the robust
    fit's residuals the spread was also shrunk by the fat tails robust STL leaves, and two years of pure noise gave
    11-25 "anomalies" a series. So the noise is measured on the plain fit's residuals (median absolute deviation,
    usually-open positions only), scaled by the noise level of the period's season position (see
    position_noise_ratios), divided by the square root of the share of noise the fit leaves in its residuals, and
    widened by the noise the expected value carries (both shares from _noise_shares)."""
    res = _stl(y, m, robust=False)
    r_all = y.to_numpy(dtype=float) - np.asarray(res.trend) - np.asarray(res.seasonal)
    r = r_all[open_]
    noise_sd = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    kept, carried = _noise_shares(len(y), m, open_.tobytes())
    return noise_sd * position_noise_ratios(r_all, open_, m) / np.sqrt(kept) * np.sqrt(1.0 + carried)


def _seasonal_z(y: pd.Series, resid: pd.Series, m: int, level: float) -> pd.Series:
    """z of each deviation from the robust expected value against deviation_spread. Season positions that are usually
    zero (a shop's closed Sundays or night hours) are left out of the spread: their exact zeros used to shrink it
    (23-52 false flags a year with closed Sundays, 215-238 in 60 days for a shop open 08-22), but they are still
    scored, against the series' typical spread, so trading on a closed day is flagged. The spread is floored at 0.2%
    of the series level (as a median absolute deviation), so a near-perfect fit cannot inflate z."""
    open_ = usually_open(y, m)
    if open_.sum() < 2 * m + 1:  # (nearly) every position is usually zero: no open part to measure
        open_ = np.ones(len(y), dtype=bool)
    spread = np.maximum(deviation_spread(y, m, open_), 0.002 * level / 0.6745)
    r = resid.fillna(0.0)
    return (r - float(r[open_].median())) / spread


def _intermittent_z(y: pd.Series, resid: pd.Series, m: int) -> pd.Series:
    """Plain z for a series that is zero in most periods: each residual over the standard deviation of its group.
    Season positions that are usually non-zero (open hours, weekends) and those that are usually zero form separate
    groups, so the exact zeros of a closed night do not shrink the spread of the open hours (pooled, ordinary weekend
    days of a weekend-only series came out as 4-sigma events). Without seasonality there is one group."""
    r = resid.fillna(0.0)
    usually_active = usually_open(y, m)
    z = pd.Series(0.0, index=y.index)
    for group in (True, False):
        mask = usually_active == group
        sd = float(r[mask].std(ddof=0)) if mask.any() else 0.0
        if sd > 0:
            z[mask] = r[mask] / sd
    return z


def _resid_z(resid: pd.Series, level: float) -> pd.Series:
    """Robust z of residuals, with the spread floored at 0.2% of the series level: a near-exact fit (MAD close to
    0) would otherwise turn any deviation into a z of millions."""
    r = resid.fillna(0.0)
    med = float(r.median())
    spread = max(float((r - med).abs().median()), 0.002 * level)
    return 0.6745 * (r - med) / spread if spread > 0 else robust_z(r)


def series_z(values: pd.Series, m: int, counts: pd.Series | None = None, rate: bool = False
             ) -> tuple[pd.Series, pd.Series]:
    """(expected level, robust z) per period. Shared by the detector and the validator, so a reported z-score is
    recomputed exactly the way it was flagged. A series with seasonality is scored against the spread of ordinary
    deviations from its expected value (see _seasonal_z and deviation_spread); a shorter one with the robust z of its
    residuals from a rolling median. For the rate of a yes/no column the weaker of that z and the binomial z (which
    accounts for the number of records in the period) is used. A series that is zero in most periods has no robust
    spread (its MAD is zero), so its residuals are scored with a plain z: the residual over their standard deviation
    (see _intermittent_z)."""
    y = values.astype(float)
    expected = expected_values(y, m)
    resid = y - expected
    level = float(y.abs().median())
    if is_intermittent(y):
        z = _intermittent_z(y, resid, m)
    elif has_seasonality(y, m):
        z = _seasonal_z(y, resid, m, level)
    else:
        z = _resid_z(resid, level)
    if rate and counts is not None:
        p = expected.clip(1e-6, 1 - 1e-6)
        z_binom = (resid / np.sqrt(p * (1 - p) / counts.reindex(y.index).fillna(0).clip(lower=1))).fillna(0.0)
        z = pd.Series(np.where(z_binom.abs() < z.abs(), z_binom, z), index=y.index)
    return expected, z


SUSTAINED_EXTRA_Z = 0.5


def _sustained_shifts(zv: np.ndarray, sign: np.ndarray, rel: np.ndarray, core: np.ndarray, z_threshold: float,
                      min_rel: float) -> np.ndarray:
    """Periods in a sustained shift: a run of consecutive periods that all deviate the same way by at least one
    standard deviation and half the minimum size, whose moderate (not individually flagged) periods together are
    beyond the threshold plus SUSTAINED_EXTRA_Z: their combined z, the sum over the square root of their number
    (Stouffer), and their average size at least min_rel. A week of days each about 3 standard deviations below
    normal is an incident although few days pass the threshold alone; once the spread is honest the per-day test
    caught 58 of 74 planted periods, with the run test 69 of 74, still without a false flag on pure noise.
    Individually flagged periods do not count towards a run's evidence: otherwise every ordinary neighbouring day
    that happens to deviate the same way (z = 1.1 the day before a hospital surge) would join the incident."""
    out = np.zeros(len(zv), dtype=bool)
    moderate = (np.abs(zv) >= 1.0) & (rel >= min_rel / 2) & (np.sign(zv) == sign)
    i = 0
    while i < len(zv):
        if not moderate[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(zv) and moderate[j + 1] and sign[j + 1] == sign[i]:
            j += 1
        mild = np.arange(i, j + 1)
        mild = mild[~core[mild]]
        if len(mild) >= 2 and abs(float(zv[mild].sum())) / np.sqrt(len(mild)) > z_threshold + SUSTAINED_EXTRA_Z \
                and float(rel[mild].mean()) >= min_rel:
            out[i:j + 1] = True
        i = j + 1
    return out


def detect_in_series(values: pd.Series, m: int, z_threshold: float = 3.5, min_rel: float = 0.05,
                     counts: pd.Series | None = None, rate: bool = False) -> pd.DataFrame:
    """Flag periods whose residual from trend + seasonality is extreme, grouped into incidents.

    A period is flagged when its robust z exceeds the threshold and it is at least `min_rel` away from the expected
    level. An incident then extends to neighbouring periods that deviate the same way at 3/4 of the z threshold and
    half the size, so a week-long surge is reported whole, not as its two strongest days. A run of moderate
    deviations in one direction is flagged whole when together they are significant (see _sustained_shifts; not for
    a series that is zero in most periods, where consecutive active days are its normal pattern). For the rate of a
    yes/no column the deviation must also be significant for the number of records in the period (binomial z): a
    quiet day with a handful of records is not an incident. Rows come strongest incident first (its largest |z|,
    column `peak`), then in time order; `incident_len` is the number of periods in the row's incident. Ranking by
    combined evidence instead put two 7-day festival surges of the café demo above its 3-day flood, and the report's
    per-metric budget then dropped the flood.
    """
    cols = ["period", "actual", "expected", "resid", "z", "incident", "peak", "incident_len"]
    y = values.astype(float)
    if len(y) < 10:
        return pd.DataFrame(columns=cols)
    expected, z = series_z(y, m, counts, rate)
    resid = y - expected
    scale = np.maximum(np.abs(expected), np.abs(y).median() * 0.1 + 1e-9)
    rel = (resid.abs() / scale).fillna(0.0).to_numpy()
    zv, sign = z.to_numpy(dtype=float), np.sign(resid.fillna(0.0).to_numpy())
    core = (np.abs(zv) > z_threshold) & (rel >= min_rel)
    flagged = core.copy()
    if not is_intermittent(y):
        flagged |= _sustained_shifts(zv, sign, rel, core, z_threshold, min_rel)
    if not flagged.any():
        return pd.DataFrame(columns=cols)
    weak = (np.abs(zv) > 0.75 * z_threshold) & (rel >= min_rel / 2)
    for i in np.flatnonzero(core):
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(y) and weak[j] and sign[j] == sign[i]:
                flagged[j] = True
                j += step
    incident = np.zeros(len(y), dtype=int)  # runs of consecutive flagged periods in one direction
    k = 0
    for i in np.flatnonzero(flagged):
        if i == 0 or not flagged[i - 1] or sign[i - 1] != sign[i]:
            k += 1
        incident[i] = k
    out = pd.DataFrame({"period": y.index, "actual": y.values, "expected": expected.values, "resid": resid.values,
                        "z": zv, "incident": incident})[flagged]
    by_incident = out.groupby("incident")["z"]
    out["peak"] = by_incident.transform(lambda s: float(s.abs().max()))
    out["incident_len"] = by_incident.transform("size").astype(int)
    return out.sort_values(["peak", "period"], ascending=[False, True])


def choose_metrics(profile: DatasetProfile) -> list[tuple[str | None, str, str]]:
    """(measure, agg, label) triples to scan."""
    metrics: list[tuple[str | None, str, str]] = []
    pm = profile.primary_measure
    if pm:
        metrics.append((pm, "sum", f"total {pm}"))
    metrics.append((None, "count", "number of records"))
    for flag in profile.flags[:3]:
        metrics.append((flag, "mean", f"rate of {flag}"))
    rel_inputs = {i for r in profile.relationships if r.target == pm for i in r.inputs}
    for col in profile.measures:
        if col == pm or col in rel_inputs or len(metrics) >= 9:
            continue
        cp = profile.column(col)
        if cp and cp.n_unique > 2:
            metrics.append((col, "mean", f"average {col}"))
    return metrics


# --------------------------------------------------------------------------- explanations

def _period_expr(profile: DatasetProfile) -> str:
    return f"date_trunc('{FREQ_TRUNC[profile.analysis_freq]}', {quote_ident(profile.time_column)})"  # type: ignore[index]


def baseline_periods(index: pd.DatetimeIndex, period: pd.Timestamp, m: int, exclude: set[pd.Timestamp]) -> list[pd.Timestamp]:
    pos = index.get_loc(period)
    step = m if m > 1 else 1
    out = []
    for k in range(1, 9):
        j = pos - k * step
        if j < 0:
            break
        if index[j] not in exclude:
            out.append(index[j])
        if len(out) >= 4:
            break
    if not out:  # fall back to the following periods
        for k in range(1, 5):
            j = pos + k * step
            if j < len(index) and index[j] not in exclude:
                out.append(index[j])
    return out


_MISSING = "\x00missing"  # stands for "no value" while segments are compared; drivers report it as None


def seg_label(value: Any) -> str:
    return "(missing)" if value is None else str(value)


def explain_drivers(query: Query, profile: DatasetProfile, measure: str | None, agg: str, period: pd.Timestamp,
                    base_periods: list[pd.Timestamp], max_dims: int = 4) -> list[Driver]:
    dims = [d for d in profile.dimensions if 2 <= (profile.column(d).n_unique if profile.column(d) else 0) <= 60]
    dims = dims[:max_dims]
    if not dims or not base_periods:
        return []
    pe = _period_expr(profile)
    periods_sql = ", ".join(sql_literal(p) for p in [period, *base_periods])
    if measure is None or agg == "count":
        val = "COUNT(*)"
    elif agg == "mean":
        val = f"AVG(CAST({quote_ident(measure)} AS DOUBLE))"
    else:
        val = f"SUM(CAST({quote_ident(measure)} AS DOUBLE))"
    best: list[Driver] = []
    best_power = -1.0
    for dim in dims:
        sql = (f"SELECT {quote_ident(dim)} AS seg, {pe} AS period, {val} AS v, COUNT(*) AS n "
               f"FROM {quote_ident(profile.table)} WHERE {pe} IN ({periods_sql}) GROUP BY 1, 2")
        try:
            df = query(sql)
        except Exception:
            continue
        if df.empty:
            continue
        df["period"] = pd.to_datetime(df["period"])
        # Rows with no value form a segment of their own. `seg == None` is never true, so without the sentinel
        # that segment's baseline would always be 0 and its whole value would count as change.
        df["seg"] = df["seg"].astype(object).where(df["seg"].notna(), _MISSING)
        if df.groupby("period")["seg"].nunique().max() <= 1:
            # one value per period (a year column, one sheet per year): the dimension changes with time, so its
            # "contribution" is the whole change by construction and explains nothing
            continue
        cur = df[df["period"] == period].set_index("seg")
        base = df[df["period"] != period]
        segs = sorted(set(cur.index) | set(base["seg"]), key=str)
        rows = []
        n_cur_total = float(cur["n"].sum()) if not cur.empty else 0.0
        for seg in segs:
            a = float(cur.loc[seg, "v"]) if seg in cur.index and pd.notna(cur.loc[seg, "v"]) else 0.0
            b_vals = base[base["seg"] == seg]
            if agg in ("sum", "count") or measure is None:
                e = float(b_vals["v"].sum() / len(base_periods)) if len(b_vals) else 0.0
                contrib = a - e
            else:
                e = float(b_vals["v"].mean()) if len(b_vals) else a
                weight = float(cur.loc[seg, "n"]) / n_cur_total if seg in cur.index and n_cur_total else 0.0
                contrib = (a - e) * weight
            rows.append((seg, a, e, contrib))
        total = sum(r[3] for r in rows)
        if abs(total) < 1e-12:
            continue
        drivers = [Driver(dim, None if seg == _MISSING else seg, a, e, c, c / total * 100) for seg, a, e, c in rows]
        tot_e = sum(abs(d.expected) for d in drivers) or 1e-9
        for d in drivers:
            d.baseline_share_pct = abs(d.expected) / tot_e * 100
        drivers.sort(key=lambda d: -d.share_pct)
        power = drivers[0].share_pct / 100 if drivers else 0.0
        # a driver explains well when one segment carries most of the change and is not just a big segment
        size_share = drivers[0].expected / max(1e-9, sum(abs(d.expected) for d in drivers))
        power = power - 0.5 * size_share
        if power > best_power:
            best_power, best = power, drivers[:3]
    return best


def volume_value_split(query: Query, profile: DatasetProfile, measure: str, period: pd.Timestamp,
                       base_periods: list[pd.Timestamp]) -> dict[str, float] | None:
    pe = _period_expr(profile)
    periods_sql = ", ".join(sql_literal(p) for p in [period, *base_periods])
    sql = (f"SELECT {pe} AS period, SUM(CAST({quote_ident(measure)} AS DOUBLE)) AS s, COUNT(*) AS n "
           f"FROM {quote_ident(profile.table)} WHERE {pe} IN ({periods_sql}) GROUP BY 1")
    df = query(sql)
    if df.empty:
        return None
    df["period"] = pd.to_datetime(df["period"])
    cur = df[df["period"] == period]
    base = df[df["period"] != period]
    if cur.empty or base.empty:
        return None
    s1, n1 = float(cur["s"].iloc[0]), float(cur["n"].iloc[0])
    s0, n0 = float(base["s"].mean()), float(base["n"].mean())
    if n0 == 0 or n1 == 0 or s1 == s0:
        return None
    avg0, avg1 = s0 / n0, s1 / n1
    volume = (n1 - n0) * avg0
    value = n1 * (avg1 - avg0)
    total = volume + value
    return {"volume_share_pct": volume / total * 100, "value_share_pct": value / total * 100,
            "records_change_pct": (n1 - n0) / n0 * 100, "avg_value_change_pct": (avg1 - avg0) / abs(avg0) * 100
            if avg0 else 0.0}


def data_checks(query: Query, profile: DatasetProfile, period: pd.Timestamp, counts: pd.Series) -> list[str]:
    notes = []
    typical = float(counts.median()) if len(counts) else 0.0
    n = float(counts.get(period, 0.0))
    if typical and n < 0.3 * typical:
        notes.append(f"only {n:,.0f} records vs a typical {typical:,.0f}: possible data-collection gap")
    pe = _period_expr(profile)
    tbl = quote_ident(profile.table)
    try:
        dup = query(f"SELECT COALESCE(SUM(c - 1), 0) AS d FROM (SELECT COUNT(*) AS c, * FROM {tbl} "
                    f"WHERE {pe} = {sql_literal(period)} GROUP BY ALL)")
        d = float(dup.iloc[0, 0] or 0)
        if n and d / n > 0.02:
            notes.append(f"{d:,.0f} duplicate rows in this period ({d / n:.1%}): check for double loading")
    except Exception:
        pass
    if profile.primary_measure:
        pm = quote_ident(profile.primary_measure)
        try:
            miss = query(f"SELECT AVG(CASE WHEN {pm} IS NULL THEN 1.0 ELSE 0.0 END) AS r FROM {tbl} "
                         f"WHERE {pe} = {sql_literal(period)}")
            r = float(miss.iloc[0, 0] or 0)
            if r > 0.05:
                notes.append(f"{r:.0%} of {profile.primary_measure} values missing in this period")
        except Exception:
            pass
    return notes


def difference_unit(unit: str | None) -> str | None:
    """Unit of actual - expected: two rates of a yes/no flag differ by percentage points."""
    return "pp" if unit == "fraction" else None


def _signed(value: float, unit: str | None) -> str:
    return ("+" if value > 0 else "") + format_value(value, unit)


def _explain_text(a: TimeAnomaly, freq_label: str) -> str:
    if a.deviation_pct is not None:
        dev = f"{a.deviation_pct:+.1f}%"
    else:  # no meaningful base for a percentage: the difference in the metric's own units
        dev = f"{_signed(a.actual - a.expected, difference_unit(a.unit))} vs expected"
    z = f"z = {a.z_score:.1f}" if a.zero_share is not None else f"robust z = {a.z_score:.1f}"
    parts = [f"{a.metric} on {a.period[:10]} was {format_value(a.actual, a.unit)} vs an expected "
             f"{format_value(a.expected, a.unit)} ({dev}, {z})."]
    if a.incident_periods > 1:
        parts.append(f"It is part of a run of {a.incident_periods} consecutive periods that all deviate the same way.")
    if a.zero_share is not None:
        parts.append(f"{a.metric[:1].upper()}{a.metric[1:]} is zero in {a.zero_share:.0%} of periods, so it is "
                     "compared with its average and standard deviation, and the change is given in its own units "
                     "rather than as a percentage.")
    if a.also_flagged:
        parts.append("Also unusual in the same period: " + ", ".join(a.also_flagged) + ".")
    if a.data_checks:
        parts.append("Possible data issue: " + "; ".join(a.data_checks) + ".")
    if a.drivers:
        d = a.drivers[0]
        if d.baseline_share_pct and d.share_pct < 1.5 * d.baseline_share_pct:
            parts.append(f"The change was broad-based: every {d.dimension} moved roughly in proportion to its usual "
                         f"size (largest, {seg_label(d.value)}, carried {d.share_pct:.0f}% of the change and is "
                         f"normally {d.baseline_share_pct:.0f}% of the total).")
        else:
            parts.append(f"Largest contributor: {d.dimension} = {seg_label(d.value)} ({d.share_pct:.0f}% of the change while "
                         f"normally {d.baseline_share_pct:.0f}% of the total; {format_value(d.actual)} vs "
                         f"{format_value(d.expected)} expected).")
    if a.decomposition:
        dv = a.decomposition
        vs, ws = dv["volume_share_pct"], dv["value_share_pct"]
        if 0 <= vs <= 100:
            parts.append(f"About {vs:.0f}% of the change came from the number of records and {ws:.0f}% from the "
                         "average value per record.")
        elif vs < 0:
            parts.append("The change came from the average value per record; the number of records moved the "
                         "other way.")
        else:
            parts.append("The change came from the number of records; the average value per record moved the "
                         "other way.")
    return " ".join(parts)


# --------------------------------------------------------------------------- row anomalies

def detect_rows(df: pd.DataFrame, profile: DatasetProfile, top_n: int = 25, info: dict[str, Any] | None = None,
                explain: bool = True) -> list[RowAnomaly]:
    """The most anomalous rows with their reasons. With explain, each row also gets the measures that push its score
    up (exact Shapley values) and `info` receives how they were computed."""
    cols = [c for c in profile.measures if df[c].notna().mean() > 0.5][:12]
    if len(cols) < 1 or len(df) < 50:
        return []
    from sklearn.ensemble import IsolationForest

    X = df[cols].astype(float)
    X = X.fillna(X.median())
    # robust scaling so no feature dominates
    med = X.median()
    mad = (X - med).abs().median().replace(0, np.nan)
    Z = (0.6745 * (X - med) / mad).fillna(0.0).clip(-50, 50)
    fit_rows = Z.sample(min(len(Z), 100_000), random_state=0)
    model = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(fit_rows.values)
    iso = -model.score_samples(Z.values)
    maxz = Z.abs().max(axis=1).to_numpy()
    # Isolation scores saturate: a row 10 robust SDs out and one 50 SDs out are both isolated in a split or two, so
    # an ordinary large order could outrank a 50-SD one. Averaging the isolation rank with the rank of the largest
    # robust deviation (a standard outlier-ensemble step) puts the most extreme rows first and still keeps rows
    # that are only unusual as a combination of values.
    from scipy.stats import rankdata

    scores = (rankdata(iso) + rankdata(maxz)) / (2 * len(Z))
    order = np.argsort(-scores, kind="stable")[:top_n]
    xai = None
    if explain:
        try:
            xai = explain_rows(model, Z, iso, maxz, order)
        except Exception as e:  # pragma: no cover - defensive: the robust-z reasons still stand
            log.warning("row XAI failed: %s", e)
    context_cols = [c for c in [profile.time_column, *profile.dimensions[:3]] if c]
    out = []
    for k, i in enumerate(order):
        reasons = []
        zrow = Z.iloc[i]
        for c in zrow.abs().sort_values(ascending=False).index[:3]:
            z = float(zrow[c])
            if abs(z) < 3:
                break
            sds = "more than 50" if abs(z) >= 50 else f"{abs(z):.1f}"  # z is capped at 50
            reasons.append(f"{c} = {format_value(df[c].iloc[i])} is {sds} robust SDs "
                           f"{'above' if z > 0 else 'below'} typical ({format_value(float(med[c]))})")
        if not reasons:
            reasons.append("unusual combination of values across measures")
        ctx = {c: (str(df[c].iloc[i]) if c == profile.time_column else df[c].iloc[i]) for c in context_cols}
        out.append(RowAnomaly(row=int(df.index[i]), score=float(scores[i]), context=to_jsonable(ctx), reasons=reasons,
                              xai=xai["per_row"][k] if xai else []))
    if xai is not None and info is not None:
        info.update({key: v for key, v in xai.items() if key != "per_row"})
    return out


def _xai_facts(facts: FactRegistry, a: TimeAnomaly, x: dict[str, Any], profile: DatasetProfile) -> None:
    """Facts for the numbers the XAI sentence states: the AUC (recomputed from the stored out-of-fold predictions), the
    attribution shares (re-derived from the stored SHAP attributions) and the data behind the leading columns (computed
    in pandas, recomputed in SQL)."""
    key, date = f"{a.period[:10]}_{a.measure or 'count'}", a.period[:10]
    ids = {"auc": facts.add(f"xai_auc_{key}", x["auc"], agent=AGENT, method="model",
                            evidence={"kind": "auc", **x.pop("_eval")},
                            description=f"how well the XAI model tells the records behind {a.metric} on {date} from "
                                        f"those of {x['base_name']} (out-of-fold AUC; 0.5 is chance)").id}
    if x["clear"]:
        for rank, f in enumerate(stated_features(x)):
            c, numeric = f["column"], f["kind"] == "numeric"
            ids[f"share_{rank}"] = facts.add(
                f"xai_share_{key}_{c}", f["share_pct"], unit="%", agent=AGENT, method="model",
                evidence={"kind": "attribution_share", "values": x["attribution"], "key": c},
                description=f"share of the XAI model's SHAP attribution for {a.metric} on {date} that falls on "
                            f"{f['label']}").id
            for side in ("period", "base"):
                where = f"on {date}" if side == "period" else f"in {x['base_name']}"
                ids[f"{side}_{rank}"] = facts.add(
                    f"xai_{side}_{key}_{c}", f[f"{side}_avg" if numeric else f"{side}_pct"],
                    unit=("fraction" if f.get("flag") else None) if numeric else "%", agent=AGENT, method="pandas",
                    table=profile.table,
                    verify_sql=segment_sql(profile, x, side, f),
                    description=(f"average {c} of the {x['mass_label']} {where}, weighted by what the metric counts"
                                 if numeric else
                                 f"share of the {x['mass_label']} {where} with {f['label']} = {f['value_label']}")).id
    d = unnamed_driver(x)
    if d is not None:  # the rule-based contributor the data does not back: its share, both sides
        for side in ("period", "base"):
            where = f"on {date}" if side == "period" else f"in {x['base_name']}"
            ids[f"driver_{side}"] = facts.add(
                f"xai_driver_{side}_{key}", d[f"{side}_pct"], unit="%", agent=AGENT, method="pandas",
                table=profile.table, verify_sql=segment_sql(profile, x, side, d),
                description=f"share of the {x['mass_label']} {where} with {d['label']} = {d['value_label']}").id
    r = x.get("record")
    if r:  # (record - typical) / (actual - expected): a chain of facts, each recomputed on its own
        window = [Filter(profile.time_column, ">=", pd.Timestamp(a.period)),  # type: ignore[arg-type]
                  Filter(profile.time_column, "<", pd.Timestamp(r["period_end"]))]  # type: ignore[arg-type]
        spec = MetricSpec(r["agg"], a.measure, window)
        top = facts.add(f"xai_record_{key}", r["value"], agent=AGENT, method="duckdb", spec=spec, table=profile.table,
                        sql=spec.to_sql(profile.table),
                        description=f"the {'largest' if r['agg'] == 'max' else 'smallest'} {a.measure} on {date}")
        typ = facts.add(f"xai_typical_{key}", r["typical"], agent=AGENT, method="pandas", table=profile.table,
                        verify_sql=typical_sql(profile, x),
                        description=f"{'median' if x['mass'] == 'value' else 'average'} {a.measure} per record in "
                                    f"{x['base_name']}")
        part = facts.add_derived(f"xai_record_excess_{key}", "diff", [top.id, typ.id], agent=AGENT,
                                 description=f"how far that record lies from a typical one")
        if x["mass"] == "excess":  # one record moves an average by its excess divided by the number of records
            n = MetricSpec("count", a.measure, window)
            cnt = facts.add(f"xai_records_{key}", r["n_period"], agent=AGENT, method="duckdb", spec=n,
                            table=profile.table, sql=n.to_sql(profile.table), unit="count",
                            description=f"records with a {a.measure} on {date}")
            part = facts.add_derived(f"xai_record_effect_{key}", "ratio", [part.id, cnt.id], agent=AGENT,
                                     description=f"how far that record moves the average {a.measure}")
        change = facts.add_derived(f"xai_change_{key}", "diff", [a.fact_ids["actual"], a.fact_ids["expected"]],
                                   agent=AGENT, description=f"{a.metric} minus its expected value on {date}")
        ids["record"], ids["typical"] = top.id, typ.id
        ids["record_share"] = facts.add_derived(
            f"xai_record_share_{key}", "share", [part.id, change.id], unit="%", agent=AGENT,
            description=f"share of the {date} change in {a.metric} that one record covers on its own").id
    x["fact_ids"] = ids


# --------------------------------------------------------------------------- orchestration

def run_anomaly_detection(query: Query, df: pd.DataFrame, profile: DatasetProfile, facts: FactRegistry | None = None,
                          z_threshold: float = 3.5, max_report: int = 16, per_metric: int = 10,
                          max_incidents: int = 8, xai: bool = True) -> AnomalyReport:
    facts = facts if facts is not None else FactRegistry()
    report = AnomalyReport(time_anomalies=[], row_anomalies=[], metrics_scanned=[])
    if profile.time_column and profile.analysis_freq:
        found: list[tuple[float, TimeAnomaly, Series, tuple[str, int]]] = []
        for measure, agg, label in choose_metrics(profile):
            series = build_series(query, profile, measure, agg)
            if series is None or len(series.values) < 10:
                continue
            report.metrics_scanned.append(label)
            flagged = detect_in_series(series.values, series.season_length, z_threshold, counts=series.counts,
                                       rate=agg == "mean" and measure in profile.flags)
            report.series[label] = {"dates": [d.isoformat() for d in series.values.index],
                                    "values": [float(v) for v in series.values],
                                    "flagged": [pd.Timestamp(p).isoformat() for p in flagged["period"]]}
            level = float(series.values.abs().median())
            zeros = zero_share(series.values) if is_intermittent(series.values) else None
            for _, row in flagged.head(per_metric).iterrows():
                exp = float(row["expected"])
                found.append((float(row["peak"]), TimeAnomaly(
                    metric=label, measure=measure, agg=agg, period=pd.Timestamp(row["period"]).isoformat(),
                    actual=float(row["actual"]), expected=exp,
                    deviation_pct=deviation_pct(float(row["actual"]), exp, level), z_score=float(row["z"]),
                    direction="spike" if row["resid"] > 0 else "drop", zero_share=zeros,
                    incident_periods=int(row["incident_len"])),
                    series, (label, int(row["incident"]))))
        # The strongest incidents first, each with all its periods, up to max_incidents. A period that several metrics
        # flag in the same direction is reported once, under the metric of its strongest incident, with the others
        # listed in also_flagged.
        found.sort(key=lambda t: (-t[0], t[1].period))
        kept: list[tuple[float, TimeAnomaly, Series]] = []
        by_key: dict[tuple[str, str], TimeAnomaly] = {}
        incidents: list[tuple[str, int]] = []
        for peak, a, series, inc in found:
            first = by_key.get((a.period, a.direction))
            if first is not None:
                first.also_flagged.append(a.metric)
                continue
            if inc not in incidents:
                if len(incidents) >= max_incidents:
                    continue
                incidents.append(inc)
            by_key[(a.period, a.direction)] = a
            kept.append((peak, a, series))
        flagged_periods = {pd.Timestamp(a.period) for _, a, _, _ in found}
        freq_label = profile.analysis_freq or ""
        for _, a, series in kept[:max_report]:
            period = pd.Timestamp(a.period)
            idx = series.values.index
            base = baseline_periods(idx, period, series.season_length, flagged_periods)
            a.drivers = explain_drivers(query, profile, a.measure, a.agg, period, base)
            if a.measure and a.agg == "sum":
                a.decomposition = volume_value_split(query, profile, a.measure, period, base)
            a.data_checks = data_checks(query, profile, period, series.counts)
            nxt = idx[idx.get_loc(period) + 1] if idx.get_loc(period) + 1 < len(idx) else \
                period + pd.tseries.frequencies.to_offset(profile.analysis_freq)
            window = [Filter(profile.time_column, ">=", period), Filter(profile.time_column, "<", nxt)]  # type: ignore[arg-type]
            spec = MetricSpec("count" if a.agg == "count" or a.measure is None else a.agg, a.measure, window)
            if a.agg == "mean" and a.measure in profile.flags:
                a.unit = "fraction"
            f_act = facts.add(f"anomaly_actual_{a.period[:10]}_{a.measure or 'count'}", a.actual, agent=AGENT,
                              method="duckdb", spec=spec, table=profile.table, sql=spec.to_sql(profile.table),
                              unit="count" if spec.agg == "count" else a.unit,
                              description=f"{a.metric} in the period starting {a.period[:10]}")
            mostly_zero = a.zero_share is not None
            f_exp = facts.add(f"anomaly_expected_{a.period[:10]}_{a.measure or 'count'}", a.expected, agent=AGENT,
                              method="model", unit=a.unit,
                              evidence={"kind": "stl_expected", "measure": a.measure, "agg": a.agg,
                                        "period": a.period, "z_threshold": z_threshold},
                              description=f"expected {a.metric} for {a.period[:10]} "
                                          + ("(average for this point in the season; the metric is zero in most "
                                             "periods)" if mostly_zero else "(trend + seasonality)"))
            f_z = facts.add(f"anomaly_z_{a.period[:10]}_{a.measure or 'count'}", a.z_score, agent=AGENT,
                            method="model",
                            evidence={"kind": "stl_z", "measure": a.measure, "agg": a.agg, "period": a.period,
                                      "rate": a.agg == "mean" and a.measure in profile.flags},
                            description=(f"z-score of {a.metric} on {a.period[:10]} (standard deviations from its "
                                         f"average; flagged above {z_threshold:g}" if mostly_zero else
                                         f"robust z-score of {a.metric} on {a.period[:10]} (flagged above "
                                         f"{z_threshold:g}") + (f", or as part of a {a.incident_periods}-period "
                                                                "incident)" if a.incident_periods > 1 else ")"))
            a.fact_ids = {"actual": f_act.id, "expected": f_exp.id, "z": f_z.id}
            if a.deviation_pct is not None:
                a.fact_ids["deviation"] = facts.add_derived(
                    f"anomaly_deviation_{a.period[:10]}", "pct_change", [f_exp.id, f_act.id], unit="%", agent=AGENT,
                    description=f"deviation of {a.metric} from expected on {a.period[:10]}").id
            else:  # no meaningful base for a percentage: the difference, verified from the same two facts
                a.fact_ids["difference"] = facts.add_derived(
                    f"anomaly_difference_{a.period[:10]}_{a.measure or 'count'}", "diff", [f_act.id, f_exp.id],
                    unit=difference_unit(a.unit), agent=AGENT,
                    description=f"{a.metric} minus its expected value on {a.period[:10]} (no percentage: the "
                                "expected value is too close to zero)").id
            if a.drivers:
                d = a.drivers[0]
                if a.agg in ("sum", "count") or a.measure is None:
                    seg = Filter(d.dimension, "is_null") if d.value is None else Filter(d.dimension, "=", d.value)
                    dspec = MetricSpec("count" if a.measure is None or a.agg == "count" else "sum", a.measure,
                                       [*window, seg])
                    f_d = facts.add(f"driver_{a.period[:10]}_{d.dimension}", d.actual, agent=AGENT, method="duckdb",
                                    spec=dspec, table=profile.table, sql=dspec.to_sql(profile.table),
                                    description=f"{a.metric} for {d.dimension} = {seg_label(d.value)} on {a.period[:10]}")
                    d.fact_id = f_d.id
                f_s = facts.add(f"driver_share_{a.period[:10]}_{d.dimension}", d.share_pct, unit="%", agent=AGENT,
                                method="model",
                                evidence={"kind": "driver_share", "measure": a.measure, "agg": a.agg,
                                          "period": a.period, "base_periods": [b.isoformat() for b in base],
                                          "dimension": d.dimension, "value": d.value},
                                description=f"share of the {a.period[:10]} change explained by {d.dimension} = "
                                            f"{seg_label(d.value)}")
                a.fact_ids["driver_share"] = f_s.id
            if a.decomposition:
                for key in ("volume_share_pct", "value_share_pct"):
                    a.fact_ids[key] = facts.add(
                        f"{key}_{a.period[:10]}", a.decomposition[key], unit="%", agent=AGENT, method="model",
                        evidence={"kind": "volume_value_split", "key": key, "measure": a.measure, "period": a.period,
                                  "base_periods": [b.isoformat() for b in base]},
                        description=f"share of the {a.period[:10]} change in {a.metric} from "
                                    f"{'the number of records' if key.startswith('volume') else 'value per record'}").id
            if xai:
                try:
                    a.xai = explain_period(query, profile, a.measure, a.agg, a.direction, period, idx,
                                           series.season_length, flagged_periods, a.actual, a.expected,
                                           driver=(a.drivers[0].dimension, a.drivers[0].value) if a.drivers else None)
                except Exception as e:  # pragma: no cover - defensive: the rule-based explanation still stands
                    log.warning("XAI explanation failed for %s on %s: %s", a.metric, a.period[:10], e)
                if a.xai and not a.xai.get("skipped"):
                    if a.xai.get("record"):
                        a.xai["record"]["period_end"] = nxt.isoformat()
                    _xai_facts(facts, a, a.xai, profile)
            a.explanation = _explain_text(a, freq_label)
            report.time_anomalies.append(a)
    else:
        report.notes.append("No time column: time-based anomaly detection skipped")
    try:
        info: dict[str, Any] = {}
        report.row_anomalies = detect_rows(df, profile, info=info, explain=xai)
        if report.row_anomalies:
            facts.add("row_anomalies_flagged", len(report.row_anomalies), agent=AGENT, method="model", unit="rows",
                      evidence={"kind": "count", "values": [r.row for r in report.row_anomalies]},
                      description="most anomalous rows reported by the Isolation Forest")
        if report.row_anomalies and info:
            report.row_xai = info
    except Exception as e:  # pragma: no cover - defensive
        report.notes.append(f"row-level detection failed: {e}")
    return report
