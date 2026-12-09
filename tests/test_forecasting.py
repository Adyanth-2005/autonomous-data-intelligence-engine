"""Forecasting: metrics, baseline, rolling-origin backtests and facts that re-check."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dataintel import forecasting
from dataintel.facts import FactRegistry
from dataintel.forecasting import mae, make_ets, make_xgb, mase_scale, rmse, run_forecast, seasonal_naive, smape
from dataintel.timeseries import build_series
from dataintel.validation import verify_facts


def test_error_metrics():
    a, p = np.array([1.0, 2, 3]), np.array([1.0, 2, 5])
    assert mae(a, p) == pytest.approx(2 / 3) and rmse(a, p) == pytest.approx(np.sqrt(4 / 3))
    assert smape([100], [110]) == pytest.approx(200 * 10 / 210) and smape([0, 0], [0, 0]) == 0.0
    assert mase_scale(np.arange(10.0), 1) == 1.0 and mase_scale(np.ones(10), 1) == 1.0  # zero scale is guarded
    assert mase_scale(np.tile([0.0, 0, 6], 5), 3) == 1.0 and mase_scale(np.arange(10.0) * 2, 3) == 6.0


def test_seasonal_naive_repeats_the_last_season():
    y = np.arange(1.0, 15)
    assert seasonal_naive(y, None, 10, 7).tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9, 10]
    assert seasonal_naive(y, None, 3, 1).tolist() == [14, 14, 14]


def test_ets_and_xgboost_learn_trend_and_season():
    t = np.arange(200)
    y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 7)
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    truth = 100 + 0.5 * np.arange(200, 214) + 10 * np.sin(2 * np.pi * np.arange(200, 214) / 7)
    naive = mae(truth, seasonal_naive(y, dates, 14, 7))
    assert mae(truth, make_ets()(y, dates, 14, 7)) < naive / 5
    assert mae(truth, make_xgb("cpu")(y, dates, 14, 7)) < naive
    assert make_xgb("cpu")(y[:20], dates[:20], 3, 7).tolist() == seasonal_naive(y[:20], dates, 3, 7).tolist()


@pytest.fixture(scope="module")
def daily_forecast(query, profile, settings):
    series = build_series(query, profile, "revenue", "sum")
    facts = FactRegistry()
    return series, facts, run_forecast(series, profile, settings, facts)


def test_models_are_backtested_against_the_baseline(daily_forecast):
    series, _, res = daily_forecast
    board = {s.model: s for s in res.leaderboard}
    assert {"seasonal_naive", "ets", "xgboost", "ensemble"} <= set(board) and res.baseline == "seasonal_naive"
    assert res.best_model == min((s for s in res.leaderboard if s.status == "ok"), key=lambda s: s.mae).model
    assert board["ets"].skill_vs_baseline_pct == pytest.approx((1 - board["ets"].mae / board["seasonal_naive"].mae) * 100)
    assert res.horizon == 28 and res.backtest_folds == 3 and len(res.forecast) == 28
    assert res.forecast_dates[0] == (series.values.index[-1] + pd.Timedelta(1, "D")).isoformat()
    assert all(lo <= p <= hi for lo, p, hi in zip(res.lower, res.forecast, res.upper)) and min(res.lower) >= 0
    assert any("Chronos-2" in n for n in res.notes)  # disabled in the offline profile


def test_every_forecast_fact_re_checks(daily_forecast, df, query, profile):
    _, facts, res = daily_forecast
    summary = verify_facts(facts, df, query, profile)
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]
    assert facts.get(res.fact_ids["last_window_total"]).verified is True
    assert facts.get(res.fact_ids["best_model"]).value == res.best_model


def test_last_window_total_ends_where_a_trimmed_series_ends(query, profile, settings, df):
    """Regression: when a partial last period is trimmed, the SQL check must stop at the trimmed period too."""
    series = build_series(query, profile, "revenue", "sum")
    series.values, series.counts = series.values.iloc[:-1], series.counts.iloc[:-1]
    series.trimmed = [str(series.values.index[-1].date())]
    facts = FactRegistry()
    res = run_forecast(series, profile, settings, facts, horizon=7, folds=1)
    fact = facts.get(res.fact_ids["last_window_total"])
    assert fact.value == pytest.approx(series.values.iloc[-7:].sum())
    verify_facts(facts, df, query, profile)
    assert fact.verified is True and any("Dropped incomplete" in n for n in res.notes)


def test_a_failing_model_is_reported_and_the_rest_continue(monkeypatch, query, profile, settings):
    def broken(device):
        def fn(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")
        return fn

    monkeypatch.setattr(forecasting, "make_xgb", broken)
    res = run_forecast(build_series(query, profile, "revenue", "sum"), profile, settings, FactRegistry(), folds=1)
    failed = [s for s in res.leaderboard if s.status == "failed"]
    assert [s.model for s in failed] == ["xgboost"] and "CUDA out of memory" in failed[0].error
    assert res.leaderboard[-1].status == "failed" and res.best_model != "xgboost"


def test_too_short_series_are_refused(query, profile, settings):
    series = build_series(query, profile, "revenue", "sum")
    series.values, series.counts = series.values.iloc[:20], series.counts.iloc[:20]
    with pytest.raises(ValueError, match="too short"):
        run_forecast(series, profile, settings)
