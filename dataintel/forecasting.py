"""Predictive analytics with honest evaluation.

Models compared on rolling-origin backtests against a seasonal-naive baseline:
  * seasonal_naive  - baseline (repeat the last season)
  * ets             - Holt-Winters exponential smoothing, configuration chosen by AIC
  * xgboost         - gradient boosting on lags + calendar features (CUDA for long series; a daily series of a
                      few hundred points trains 4x faster on the CPU, where GPU launch overhead dominates)
  * chronos2        - Amazon Chronos-2, a pretrained time-series foundation model, zero-shot on the GPU
  * ensemble        - mean of the two best models
Metrics: MAE, RMSE, sMAPE, MASE and skill versus the baseline.
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .config import Settings
from .facts import FactRegistry, Filter, MetricSpec, to_jsonable
from .gpu import load_chronos, xgb_device
from .profiling import DatasetProfile, period_word
from .timeseries import Series, mann_kendall

log = logging.getLogger(__name__)
AGENT = "predictive_analytics"
HORIZON = {"h": 48, "D": 28, "W-MON": 12, "MS": 6, "QS": 4, "YS": 2}


# --------------------------------------------------------------------------- metrics

def mae(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(p, float))))


def rmse(a: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(p, float)) ** 2)))


def smape(a: np.ndarray, p: np.ndarray) -> float:
    a, p = np.asarray(a, float), np.asarray(p, float)
    denom = np.abs(a) + np.abs(p)
    mask = denom > 0
    return float(np.mean(2 * np.abs(a - p)[mask] / denom[mask]) * 100) if mask.any() else 0.0


def mase_scale(train: np.ndarray, m: int) -> float:
    train = np.asarray(train, float)
    lag = m if m > 1 and len(train) > m else 1
    diffs = np.abs(train[lag:] - train[:-lag])
    scale = float(np.mean(diffs)) if len(diffs) else 0.0
    return scale if scale > 0 else 1.0


# --------------------------------------------------------------------------- models

def seasonal_naive(y: np.ndarray, dates: pd.DatetimeIndex, h: int, m: int) -> np.ndarray:
    if m > 1 and len(y) >= m:
        last = y[-m:]
        return np.array([last[i % m] for i in range(h)], dtype=float)
    return np.repeat(float(y[-1]), h)


ETS_CONFIGS = [("add", True, "add"), (None, False, "add"), ("add", True, None), (None, False, None)]


def make_ets(max_obs: int = 2000) -> Callable[[np.ndarray, pd.DatetimeIndex, int, int], np.ndarray]:
    """Holt-Winters ETS. The configuration (trend / damping / seasonality) is chosen by AIC on the
    first call (the earliest backtest fold) and reused, so later folds and the final fit are 4x cheaper
    and no information from later data leaks into the choice."""
    chosen: dict[str, Any] = {}

    def ets(y: np.ndarray, dates: pd.DatetimeIndex, h: int, m: int) -> np.ndarray:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = y[-max_obs:]
        seasonal_ok = m > 1 and len(y) >= 2 * m + 2
        configs = [chosen["cfg"]] if "cfg" in chosen else ETS_CONFIGS
        best, best_aic, best_cfg = None, math.inf, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for trend, damped, seasonal in configs:
                if seasonal and not seasonal_ok:
                    continue
                try:
                    model = ExponentialSmoothing(y, trend=trend, damped_trend=damped if trend else False,
                                                 seasonal=seasonal, seasonal_periods=m if seasonal else None,
                                                 initialization_method="estimated").fit(optimized=True)
                    aic = model.aic if np.isfinite(model.aic) else math.inf
                    if aic < best_aic or best is None:
                        best, best_aic, best_cfg = model, aic, (trend, damped, seasonal)
                except Exception:
                    continue
        if best is None:
            return seasonal_naive(y, dates, h, m)
        chosen.setdefault("cfg", best_cfg)
        return np.asarray(best.forecast(h), dtype=float)

    return ets


def ets_forecast(y: np.ndarray, dates: pd.DatetimeIndex, h: int, m: int) -> np.ndarray:
    return make_ets()(y, dates, h, m)


def _calendar(dates: pd.DatetimeIndex, freq: str) -> np.ndarray:
    cols = [dates.month.values]
    if freq in ("h",):
        cols += [dates.hour.values, dates.dayofweek.values]
    if freq in ("D",):
        cols += [dates.dayofweek.values, dates.day.values]
    if freq in ("W-MON",):
        cols += [dates.isocalendar().week.values.astype(int)]
    return np.column_stack(cols).astype(float)


def make_xgb(device: str) -> Callable[[np.ndarray, pd.DatetimeIndex, int, int], np.ndarray]:
    def xgb_forecast(y: np.ndarray, dates: pd.DatetimeIndex, h: int, m: int) -> np.ndarray:
        import xgboost as xgb

        freq = pd.infer_freq(dates) or "D"
        freq = "W-MON" if freq.startswith("W") else ("MS" if freq.startswith("M") else freq)
        lags = sorted({1, 2, 3, *range(1, min(m, 14) + 1), m, 2 * m})
        lags = [lag for lag in lags if lag < len(y) // 3]
        L = max([*lags, m if m > 1 else 1])  # the rolling seasonal mean needs m past values too
        if not lags or len(y) < L + 20:
            return seasonal_naive(y, dates, h, m)
        level = float(np.mean(np.abs(y))) or 1.0
        ys = y / level
        cal = _calendar(dates, freq)
        X, T = [], []
        for t in range(L, len(ys)):
            X.append(np.concatenate([[ys[t - lag] for lag in lags], [ys[t - m:t].mean() if m > 1 else ys[t - 1]], cal[t]]))
            T.append(ys[t])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                                     colsample_bytree=0.9, tree_method="hist", device=device, random_state=0)
            model.fit(np.asarray(X), np.asarray(T))
            future_dates = pd.date_range(dates[-1], periods=h + 1, freq=freq)[1:]
            fcal = _calendar(future_dates, freq)
            hist = list(ys)
            out = []
            for k in range(h):
                t = len(hist)
                row = np.concatenate([[hist[t - lag] for lag in lags],
                                      [np.mean(hist[t - m:t]) if m > 1 else hist[t - 1]], fcal[k]])
                pred = float(model.predict(row.reshape(1, -1))[0])
                hist.append(pred)
                out.append(pred)
        return np.asarray(out) * level

    return xgb_forecast


def make_chronos(pipeline: Any) -> Callable[..., np.ndarray]:
    def chronos_forecast(y: np.ndarray, dates: pd.DatetimeIndex, h: int, m: int,
                         return_quantiles: bool = False) -> Any:
        q, _ = pipeline.predict_quantiles([np.asarray(y, dtype=np.float32)], prediction_length=h,
                                          quantile_levels=[0.1, 0.5, 0.9])
        arr = q[0].detach().float().cpu().numpy() if hasattr(q[0], "detach") else np.asarray(q[0])
        arr = arr.reshape(-1, h, 3)[0]
        if return_quantiles:
            return arr[:, 1], arr[:, 0], arr[:, 2]
        return arr[:, 1]

    return chronos_forecast


# --------------------------------------------------------------------------- results

@dataclass
class ModelScore:
    model: str
    mae: float | None = None
    rmse: float | None = None
    smape: float | None = None
    mase: float | None = None
    skill_vs_baseline_pct: float | None = None
    status: str = "ok"
    error: str | None = None
    fact_ids: dict[str, str] = field(default_factory=dict)


@dataclass
class ForecastResult:
    metric: str
    measure: str | None
    freq: str
    horizon: int
    history_dates: list[str]
    history: list[float]
    leaderboard: list[ModelScore]
    best_model: str
    baseline: str
    forecast_dates: list[str]
    forecast: list[float]
    lower: list[float]
    upper: list[float]
    trend: dict[str, Any]
    backtest_folds: int
    notes: list[str] = field(default_factory=list)
    fact_ids: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return to_jsonable(d)


def _horizon(freq: str, n: int) -> int:
    return max(1, min(HORIZON.get(freq, 12), n // 5))


def run_forecast(series: Series, profile: DatasetProfile, settings: Settings, facts: FactRegistry | None = None,
                 horizon: int | None = None, folds: int | None = None, use_chronos: bool = True) -> ForecastResult:
    facts = facts if facts is not None else FactRegistry()
    y = series.values.to_numpy(dtype=float)
    dates = series.values.index
    m = series.season_length
    n = len(y)
    h = horizon or _horizon(series.freq, n)
    folds = folds or settings.forecast_folds
    notes: list[str] = []
    if series.trimmed:
        notes.append(f"Dropped incomplete periods at the edges: {', '.join(series.trimmed)}")

    models: dict[str, Callable[..., np.ndarray]] = {
        "seasonal_naive": seasonal_naive,
        "ets": make_ets(),
        "xgboost": make_xgb(xgb_device(settings, n)),
    }
    chronos_pipe = load_chronos(settings) if use_chronos else None
    if chronos_pipe is not None:
        models["chronos2"] = make_chronos(chronos_pipe)
    else:
        notes.append("Chronos-2 foundation model not available; compared baseline, ETS and XGBoost")

    min_train = max(2 * m + 2, 24)
    cuts = [n - h * k for k in range(folds, 0, -1) if n - h * k >= min_train]
    if not cuts:
        h = max(1, (n - min_train) // max(1, folds))
        cuts = [n - h * k for k in range(folds, 0, -1) if n - h * k >= min_train]
    if not cuts:
        raise ValueError(f"series too short for backtesting ({n} periods)")

    preds: dict[str, list[np.ndarray]] = {k: [] for k in models}
    actuals: list[np.ndarray] = []
    errors: dict[str, str] = {}
    for cut in cuts:
        train, test = y[:cut], y[cut:cut + h]
        actuals.append(test)
        for name, fn in models.items():
            if name in errors:
                continue
            try:
                p = np.asarray(fn(train, dates[:cut], len(test), m), dtype=float)
                if not np.all(np.isfinite(p)):
                    raise ValueError("non-finite forecast")
                preds[name].append(p)
            except Exception as e:  # one model failing must not stop the others
                errors[name] = f"{type(e).__name__}: {str(e)[:160]}"
                log.warning("model %s failed: %s", name, errors[name])
    actual = np.concatenate(actuals)
    scale = mase_scale(y[:cuts[0]], m)
    stacked = {k: np.concatenate(v) for k, v in preds.items() if k not in errors and len(v) == len(cuts)}

    ranked = sorted((k for k in stacked if k != "seasonal_naive"), key=lambda k: mae(actual, stacked[k]))
    if len(ranked) >= 2:
        stacked["ensemble"] = (stacked[ranked[0]] + stacked[ranked[1]]) / 2

    base_mae = mae(actual, stacked["seasonal_naive"])
    metric_label = series.metric
    board: list[ModelScore] = []
    for name, p in stacked.items():
        score = ModelScore(model=name, mae=mae(actual, p), rmse=rmse(actual, p), smape=smape(actual, p),
                           mase=mae(actual, p) / scale)
        score.skill_vs_baseline_pct = (1 - score.mae / base_mae) * 100 if base_mae > 0 else 0.0
        ev = {"kind": "metric", "actual": actual.tolist(), "pred": p.tolist()}
        f_mae = facts.add(f"mae_{name}", score.mae, unit=None, agent=AGENT, method="model",
                          description=f"backtest MAE of {name} forecasting {metric_label}",
                          evidence={**ev, "metric": "mae"})
        f_rmse = facts.add(f"rmse_{name}", score.rmse, agent=AGENT, method="model",
                           description=f"backtest RMSE of {name} forecasting {metric_label}",
                           evidence={**ev, "metric": "rmse"})
        score.fact_ids = {"mae": f_mae.id, "rmse": f_rmse.id}
        board.append(score)
    base_fact = next(s for s in board if s.model == "seasonal_naive").fact_ids["mae"]
    for s in board:
        if s.model != "seasonal_naive":
            f = facts.add_derived(f"skill_{s.model}", "skill", [s.fact_ids["mae"], base_fact], unit="%",
                                  agent=AGENT, description=f"MAE improvement of {s.model} over the seasonal-naive "
                                                           "baseline")
            s.fact_ids["skill"] = f.id
    for name, err in errors.items():
        board.append(ModelScore(model=name, status="failed", error=err))
    board.sort(key=lambda s: (s.status != "ok", s.mae if s.mae is not None else math.inf))
    best = board[0].model

    # final forecast with the winning model on the full history
    future = pd.date_range(dates[-1], periods=h + 1, freq=series.freq)[1:]
    residuals = actual - stacked[best]
    sigma = float(np.std(residuals)) if len(residuals) > 1 else 0.0
    if best == "ensemble":
        a, b = ranked[0], ranked[1]
        point = (np.asarray(models[a](y, dates, h, m)) + np.asarray(models[b](y, dates, h, m))) / 2
        lo, hi = point - 1.2816 * sigma, point + 1.2816 * sigma
    elif best == "chronos2":
        point, lo, hi = models["chronos2"](y, dates, h, m, return_quantiles=True)
    else:
        point = np.asarray(models[best](y, dates, h, m), dtype=float)
        lo, hi = point - 1.2816 * sigma, point + 1.2816 * sigma
    if series.agg in ("sum", "count") and np.nanmin(y) >= 0:
        point, lo, hi = np.maximum(point, 0), np.maximum(lo, 0), np.maximum(hi, 0)

    trend = mann_kendall(y)
    ids: dict[str, str] = {}
    ids["best_model"] = facts.add("best_forecast_model", best, agent=AGENT, method="model",
                                  evidence={"kind": "argmin", "scores": {s.model: s.mae for s in board
                                                                          if s.status == "ok"}},
                                  description=f"model with the lowest backtest MAE for {metric_label}").id
    pw = period_word(series.freq)
    ids["forecast_total"] = facts.add("forecast_total", float(np.sum(point)), agent=AGENT, method="model",
                                      description=f"forecast {metric_label} over the next {h} {pw}",
                                      evidence={"kind": "sum", "values": [float(v) for v in point]}).id
    window_start = dates[-h] if h <= len(dates) else dates[0]
    if series.measure is not None and series.agg == "sum":
        # The window ends where the series ends (the start of the first forecast period), not at the last record: a
        # partial final period that build_series trimmed is not part of y[-h:], so the SQL must not count it either.
        spec = MetricSpec("sum", series.measure,
                          [Filter(profile.time_column, ">=", pd.Timestamp(window_start)),
                           Filter(profile.time_column, "<", pd.Timestamp(future[0]))])
        last = facts.add("last_window_total", float(np.sum(y[-h:])), agent=AGENT, method="duckdb", spec=spec,
                         table=profile.table, sql=spec.to_sql(profile.table),
                         description=f"actual {metric_label} over the last {h} {pw}")
    else:
        last = facts.add("last_window_total", float(np.sum(y[-h:])), agent=AGENT, method="model",
                         evidence={"kind": "sum", "values": [float(v) for v in y[-h:]]},
                         description=f"actual {metric_label} over the last {h} {pw}")
    ids["last_window_total"] = last.id
    ids["forecast_change"] = facts.add_derived("forecast_change_pct", "pct_change", [last.id, ids["forecast_total"]],
                                               unit="%", agent=AGENT,
                                               description=f"forecast change in {metric_label}, next {h} {pw} vs "
                                                           f"last {h} {pw}").id
    ids["trend_direction"] = facts.add("trend_direction", trend.direction, agent=AGENT, method="model",
                                       description=f"Mann-Kendall trend of {metric_label}",
                                       evidence={"kind": "mann_kendall", "values": [float(v) for v in y]}).id
    ids["trend_p"] = facts.add("trend_p_value", trend.p_value, agent=AGENT, method="model",
                               description=f"Mann-Kendall p-value for the trend in {metric_label}",
                               evidence={"kind": "mann_kendall_p", "values": [float(v) for v in y]}).id
    return ForecastResult(
        metric=metric_label, measure=series.measure, freq=series.freq, horizon=h,
        history_dates=[d.isoformat() for d in dates], history=[float(v) for v in y], leaderboard=board,
        best_model=best, baseline="seasonal_naive", forecast_dates=[d.isoformat() for d in future],
        forecast=[float(v) for v in point], lower=[float(v) for v in lo], upper=[float(v) for v in hi],
        trend=asdict(trend), backtest_folds=len(cuts), notes=notes, fact_ids=ids,
    )
