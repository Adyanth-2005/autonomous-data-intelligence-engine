"""Chart recommendations: chosen from column roles, linted, and backed by SQL that runs read-only."""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from dataintel.sql_guard import check_sql
from dataintel.viz import ChartSpec, chart_data, lint_chart, recommend_charts, recommend_for_result


def test_retail_charts_start_with_the_trend_and_every_query_runs(profile, query):
    charts = recommend_charts(profile)
    assert charts[0].chart_type == "line" and charts[0].x == "period" and "per day" in charts[0].title
    kinds = {c.chart_type for c in charts}
    assert {"line", "stacked_area", "bar", "histogram"} <= kinds and len(charts) <= 8
    assert [c.score for c in charts] == sorted((c.score for c in charts), reverse=True)
    allowed = {profile.table: {c.name for c in profile.columns}}
    for c in charts:
        data = chart_data(query, c)
        assert not data.empty, c.title
        guard = check_sql(c.sql, allowed)
        assert guard.ok or guard.code == "parse_error", (c.title, guard.reason)  # USING SAMPLE is DuckDB-only syntax


def test_flag_rate_chart_is_a_percentage(profile, query, df):
    chart = next(c for c in recommend_charts(profile, max_charts=20) if c.title.startswith("returned rate"))
    data = chart_data(query, chart)
    assert data["value"].mean() == pytest.approx(df["returned"].mean() * 100, rel=0.05)


def test_lint_rules(profile):
    many = dataclasses.replace(profile, columns=[dataclasses.replace(c, n_unique=40) if c.name == "region" else c
                                                 for c in profile.columns])
    assert "ordered (time) x-axis" in lint_chart(ChartSpec("line", "t", "region", "value", "SELECT 1"), profile)[0]
    assert "too many colours" in lint_chart(ChartSpec("stacked_area", "t", "period", "value", "SELECT 1",
                                                      color="region"), many)[0]
    assert "top 15 of 40" in lint_chart(ChartSpec("bar", "t", "region", "value", "SELECT 1"), many)[0]
    skewed = dataclasses.replace(profile, columns=[
        dataclasses.replace(c, stats={**c.stats, "skew": 5.0}) if c.name == "revenue" else c for c in profile.columns])
    assert "log axis" in lint_chart(ChartSpec("histogram", "t", "revenue", "revenue", "SELECT 1"), skewed)[0]
    assert lint_chart(ChartSpec("histogram", "t", "revenue", "revenue", "SELECT 1", log_y=True), skewed) == []


def test_a_table_without_time_gets_bars_and_no_trend(profile):
    charts = recommend_charts(dataclasses.replace(profile, time_column=None, analysis_freq=None))
    assert "line" not in {c.chart_type for c in charts} and charts[0].chart_type == "bar"


@pytest.mark.parametrize("frame,chart", [
    (pd.DataFrame(), "table"),
    (pd.DataFrame({"total": [5.0]}), "kpi"),
    (pd.DataFrame({"d": pd.to_datetime(["2024-01-01", "2024-02-01"]), "v": [1, 2]}), "line"),
    (pd.DataFrame({"region": ["N", "S"], "v": [1, 2]}), "bar"),
    (pd.DataFrame({"city": [f"c{i}" for i in range(12)], "v": range(12)}), "hbar"),
    (pd.DataFrame({"a": [1, 2], "b": [3, 4]}), "scatter"),
    (pd.DataFrame({"a": [1, 2, 3]}), "histogram"),
    (pd.DataFrame({"name": ["x", "y"], "ok": [True, False]}), "table"),
])
def test_charts_for_query_results(frame, chart):
    assert recommend_for_result(frame)["chart_type"] == chart


def test_histogram_is_binned_in_sql_over_every_row(profile, query, df):
    chart = next(c for c in recommend_charts(profile, max_charts=20) if c.chart_type == "histogram")
    bins = chart_data(query, chart)
    values = df[chart.x].dropna().astype(float)
    assert list(bins.columns) == ["bin_start", "bin_end", "count"] and 1 <= len(bins) <= 60
    assert int(bins["count"].sum()) == len(values)  # every row, not a sample
    assert bins["bin_start"].iloc[0] == pytest.approx(values.min())
    assert bins["bin_end"].iloc[-1] == pytest.approx(values.max())
    assert (bins["bin_start"].diff().dropna() > 0).all() and (bins["bin_end"] > bins["bin_start"]).all()


def test_box_summaries_are_computed_in_sql_over_every_row(profile, query, df):
    chart = next(c for c in recommend_charts(profile, max_charts=20) if c.chart_type == "box")
    stats = chart_data(query, chart).set_index(chart.x)
    for group, values in df.dropna(subset=[chart.x, chart.y]).groupby(chart.x)[chart.y]:
        row, v = stats.loc[group], values.astype(float)
        assert row["n"] == len(v) and row["median"] == pytest.approx(v.median())
        assert row["q1"] == pytest.approx(v.quantile(0.25)) and row["q3"] == pytest.approx(v.quantile(0.75))
        iqr = row["q3"] - row["q1"]
        inside = v[(v >= row["q1"] - 1.5 * iqr) & (v <= row["q3"] + 1.5 * iqr)]
        assert row["lower_fence"] == pytest.approx(inside.min()) and row["upper_fence"] == pytest.approx(inside.max())
        assert row["outliers"] == len(v) - len(inside)


def test_a_constant_measure_gives_one_bin(profile):
    import duckdb

    spec = next(c for c in recommend_charts(profile, max_charts=20) if c.chart_type == "histogram")
    con = duckdb.connect()  # the same table and column names, holding one value only
    con.execute(f'CREATE TABLE "{profile.table}" AS SELECT 5.0 AS "{spec.x}" FROM range(10)')
    assert con.execute(spec.sql).df().to_dict("records") == [{"bin_start": 5.0, "bin_end": 5.0, "count": 10}]
