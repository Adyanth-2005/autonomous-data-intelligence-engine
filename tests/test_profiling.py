"""Profiling: types, roles, time grain, formulas and domain, with no column names assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import N_CLEAN
from dataintel.profiling import (DatasetProfile, choose_analysis_freq, infer_column, infer_native_freq, parse_datetime,
                                 parse_numeric, period_word, profile_dataframe)


# --------------------------------------------------------------------------- the retail fixture

def test_retail_roles_time_and_domain(profile):
    assert (profile.time_column, profile.time_native_freq, profile.analysis_freq) == ("order_date", "D", "D")
    assert set(profile.dimensions) == {"region", "product", "channel"}
    assert set(profile.measures) == {"quantity", "unit_price", "discount", "revenue"}
    assert profile.flags == ["returned"] and profile.identifiers == ["order_id"]
    assert profile.primary_measure == "revenue" and profile.domain.startswith("retail")
    assert profile.n_rows == N_CLEAN and profile.time_start.startswith("2023-01-01") and profile.season_length == 7
    assert profile.column("order_id").original_name == "Order ID"


def test_the_revenue_formula_is_discovered_and_holds(profile, df):
    (rel,) = [r for r in profile.relationships if r.target == "revenue"]
    assert rel.kind == "product_discount" and set(rel.inputs) == {"quantity", "unit_price", "discount"}
    assert rel.match_pct >= 99 and np.allclose(rel.evaluate(df), df["revenue"], atol=0.011)


def test_profile_round_trips_and_summarises(profile):
    assert DatasetProfile.from_dict(profile.to_dict()).to_dict() == profile.to_dict()
    text = profile.summary_text()
    assert "Time column `order_date`" in text and "Exact relationships:" in text and "Primary measure: `revenue`" in text


# --------------------------------------------------------------------------- one column at a time

N = 60


@pytest.mark.parametrize("values,semantic,role", [
    ([f"${v:,.2f}" for v in np.linspace(10, 2500, N)], "currency", "measure"),
    ([f"{v:.1f}%" for v in np.linspace(1, 40, N)], "percent", "measure"),
    (["yes", "no", "Yes", "NO"] * (N // 4), "boolean", "flag"),
    ([0, 1, 1, 0] * (N // 4), "boolean", "flag"),
    ([2019, 2020, 2021, 2022, 2023, 2024] * (N // 6), "year", "dimension"),
    ([2023.0, 2024.0] * (N // 2), "year", "dimension"),  # merged sheets give float years
    (list(range(1000, 1000 + N)), "identifier", "identifier"),
    ([f"{i:05d}" for i in [123, 456, 789]] * (N // 3), "category", "dimension"),  # leading zeros: codes, not numbers
    ([f"{d:%d/%m/%Y}" for d in pd.date_range("2024-01-13", periods=N)], "datetime", "time"),
    ([f"user{i}@example.com" for i in range(N)], "email", "identifier"),
    (["same"] * N, "text", "constant"),
    ([None] * N, "empty", "empty"),
    ([f"A long free-text comment number {i} that describes what happened in detail" for i in range(N)], "text", "text"),
    ([1.5, 2.25, 3.0, 4.75] * (N // 4), "number", "measure"),
    ([3, 1, 4, 1, 5, 9, 2, 6] * 7 + [5, 3, 5, 8], "count", "measure"),
])
def test_infer_column(values, semantic, role):
    s = pd.Series(values, dtype=object if values and isinstance(values[0], str) else None)
    out, cp = infer_column(s, "col", "Col", len(s))
    assert (cp.semantic_type, cp.role) == (semantic, role), cp
    assert len(out) == len(s)


def test_year_columns_are_stored_as_integers():
    out, cp = infer_column(pd.Series([2023.0, 2024.0, None] * 20), "source_sheet", "source_sheet", 60)
    assert str(out.dtype) == "Int64" and cp.sample_values == [2023, 2024] and all(type(v) is int for v in cp.sample_values)


def test_soft_missing_tokens_and_failed_conversions_are_reported():
    values = ["1", "2", "n/a", "-", "4"] * 12
    values[4] = "five"
    out, cp = infer_column(pd.Series(values, dtype=object), "qty", "qty", 60)
    assert cp.role == "measure" and cp.n_missing == 25  # 12 n/a, 12 "-", and the unparseable "five"
    assert cp.conversion["failed_count"] == 1 and cp.conversion["failed_examples"] == ["five"]
    words, cp = infer_column(pd.Series(["1", "2", "four", "five"] * 15, dtype=object), "c", "c", 60)
    assert cp.role == "dimension" and cp.conversion is None  # half words: not a numeric column


def test_parse_numeric_handles_money_parentheses_and_decimal_commas():
    num, info = parse_numeric(pd.Series(["$1,200.50", "(300)", "€45", "12%"]))
    assert num.tolist() == [1200.5, -300.0, 45.0, 12.0] and info["currency_pct"] == 50.0
    eu, info = parse_numeric(pd.Series(["1.234,5", "2,25", "3,75"]))
    assert eu.tolist() == [1234.5, 2.25, 3.75] and info["decimal_comma"]


def test_parse_datetime_picks_the_format_that_parses_everything():
    parsed, fmt = parse_datetime(pd.Series(["13/01/2024", "01/02/2024", "28/02/2024"]))
    assert fmt == "%d/%m/%Y" and parsed.iloc[1] == pd.Timestamp("2024-02-01")
    iso, fmt = parse_datetime(pd.Series(["2024-01-01T10:00:00+02:00", "2024-01-02T00:00:00Z"]))
    assert fmt == "ISO8601" and iso.iloc[0] == pd.Timestamp("2024-01-01 08:00") and iso.dt.tz is None
    none, fmt = parse_datetime(pd.Series(["apple", "pear"]))
    assert fmt is None and none.isna().all()


# --------------------------------------------------------------------------- time grain

@pytest.mark.parametrize("freq,expected", [("h", "h"), ("D", "D"), ("7D", "W-MON"), ("MS", "MS"), ("QS", "QS"),
                                           ("YS", "YS")])
def test_native_frequency(freq, expected):
    assert infer_native_freq(pd.Series(pd.date_range("2020-01-01", periods=30, freq=freq))) == expected


def test_native_frequency_needs_three_distinct_times():
    assert infer_native_freq(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]))) is None


@pytest.mark.parametrize("native,span,expected", [
    ("h", 10, "h"), ("h", 100, "D"), ("h", 2000, "W-MON"), ("D", 500, "D"), ("D", 2000, "W-MON"), ("D", 5000, "MS"),
    ("W-MON", 100, "W-MON"), ("W-MON", 5000, "MS"), ("MS", 100, "MS"), (None, 5, None),
])
def test_analysis_frequency(native, span, expected):
    assert choose_analysis_freq(native, span) == expected


def test_period_word():
    assert (period_word("D"), period_word("MS"), period_word(None)) == ("days", "months", "periods")


def test_a_table_without_time_or_numbers_still_profiles():
    df = pd.DataFrame({"name": [f"item {i}" for i in range(90)], "colour": ["red", "blue", "green"] * 30})
    tdf, prof = profile_dataframe(df, "items")
    assert prof.time_column is None and prof.analysis_freq is None and prof.primary_measure is None
    assert prof.dimensions == ["colour"] and prof.identifiers == ["name"] and len(tdf) == 90
