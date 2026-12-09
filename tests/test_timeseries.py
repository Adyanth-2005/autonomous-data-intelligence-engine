"""Regular time series from a table (DuckDB) and the Mann-Kendall trend test."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from conftest import N_CLEAN, N_DAYS, PER_DAY
from dataintel.facts import Filter
from dataintel.timeseries import build_series, mann_kendall, series_sql


def test_daily_revenue_series_matches_pandas(query, profile, df):
    s = build_series(query, profile, "revenue", "sum")
    assert (s.freq, s.season_length, s.metric, s.trimmed) == ("D", 7, "total revenue", [])
    assert len(s.values) == N_DAYS and s.counts.sum() == len(df) == N_CLEAN
    daily = df.groupby(df["order_date"].dt.floor("D"))["revenue"].sum()
    assert np.allclose(s.values.loc[daily.index].to_numpy(), daily.to_numpy())
    assert "date_trunc('day', \"order_date\")" in s.sql


def test_count_and_mean_series(query, profile, df):
    cnt = build_series(query, profile, None, "count")
    assert cnt.metric == "number of records" and (cnt.values == PER_DAY).all()
    avg = build_series(query, profile, "unit_price", "mean")
    assert avg.metric == "average unit_price"
    first = df[df["order_date"] == df["order_date"].min()]["unit_price"].mean()
    assert avg.values.iloc[0] == pytest.approx(first)


def test_filters_restrict_the_series_and_gaps_count_as_zero(query, profile, df):
    s = build_series(query, profile, "revenue", "sum", filters=[Filter("region", "=", "North")], trim_partial=False)
    assert s.values.sum() == pytest.approx(df.loc[df["region"] == "North", "revenue"].sum())
    assert len(s.values) == N_DAYS and not s.values.isna().any()
    assert "\"region\" = 'North'" in series_sql(profile, "revenue", "sum", [Filter("region", "=", "North")])


def test_a_partly_covered_last_period_is_trimmed(query, profile):
    monthly = dataclasses.replace(profile, analysis_freq="MS", time_end="2024-12-03")
    s = build_series(query, monthly, "revenue", "sum")
    assert s.trimmed == ["2024-12-01"] and s.values.index[-1] == pd.Timestamp("2024-11-01")
    assert s.season_length == 12 and s.values.index[0] == pd.Timestamp("2023-01-01")
    full = build_series(query, monthly, "revenue", "sum", trim_partial=False)
    assert full.values.index[-1] == pd.Timestamp("2024-12-01") and full.trimmed == []


def test_no_time_column_means_no_series(query, profile):
    assert build_series(query, dataclasses.replace(profile, time_column=None), "revenue") is None


def test_mann_kendall_detects_direction_and_slope():
    t = np.arange(30.0)
    up = mann_kendall(2 * t + np.sin(t))
    assert up.direction == "increasing" and up.p_value < 0.001 and up.sens_slope == pytest.approx(2.0, rel=0.2)
    down = mann_kendall(-t)
    assert down.direction == "decreasing" and down.sens_slope == pytest.approx(-1.0) and down.z < 0


def test_mann_kendall_without_a_trend():
    assert mann_kendall(np.ones(30)).p_value == 1.0  # all ties: no variance
    assert mann_kendall(np.tile([0.0, 1.0], 100)).direction == "no significant trend"
    short = mann_kendall([1, 2, 3])
    assert short.n == 3 and short.direction == "no significant trend"
    assert mann_kendall([1.0, np.nan, 2, 3, 4, 5, 6, 7, 8]).n == 8  # missing values dropped


def test_mann_kendall_buckets_long_series():
    long = mann_kendall(np.arange(5000.0))
    assert long.n == 1500 and long.direction == "increasing"
