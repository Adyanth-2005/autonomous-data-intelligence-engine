"""Fact registry, SQL literals, filters and metric specs (the two engines must agree)."""
from __future__ import annotations

import datetime as dt
import math
import threading

import duckdb
import numpy as np
import pandas as pd
import pytest

from dataintel.facts import (AGGS, FactRegistry, Filter, MetricSpec, as_float, compute_derived, format_value,
                             quote_ident, sql_literal, to_jsonable, values_match)


@pytest.fixture
def small() -> pd.DataFrame:
    return pd.DataFrame({
        "region": ["North", "South", None, "North", "East"],
        "amount": [10.0, None, 5.0, -2.0, 7.5],
        "ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", None, "2024-02-01"]),
        "flag": [True, False, True, False, True],
    })


def duck(df: pd.DataFrame, sql_where: str | None = None, select: str = "COUNT(*)") -> object:
    con = duckdb.connect()
    con.register("t", df)
    return con.execute(f"SELECT {select} FROM t" + (f" WHERE {sql_where}" if sql_where else "")).fetchone()[0]


# --------------------------------------------------------------------------- literals and identifiers

def test_quote_ident_escapes_embedded_quotes():
    assert quote_ident('we"ird name') == '"we""ird name"'


@pytest.mark.parametrize("value,expected", [
    (None, "NULL"), (True, "TRUE"), (np.bool_(False), "FALSE"), (3, "3"), (np.int64(7), "7"), (2.5, "2.5"),
    ("O'Brien", "'O''Brien'"), (pd.Timestamp("2024-03-01 10:30"), "TIMESTAMP '2024-03-01 10:30:00'"),
    (dt.date(2024, 3, 1), "TIMESTAMP '2024-03-01 00:00:00'"),
])
def test_sql_literal(value, expected):
    assert sql_literal(value) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float64("-inf")])
def test_sql_literal_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        sql_literal(bad)


def test_sql_literal_keeps_injection_inside_the_string():
    lit = sql_literal("x'; DROP TABLE t; --")
    assert lit == "'x''; DROP TABLE t; --'"
    assert duck(pd.DataFrame({"a": [1]}), select=lit) == "x'; DROP TABLE t; --"


def test_as_float_treats_booleans_as_numbers():
    assert as_float(pd.Series([True, False, True])).tolist() == [1.0, 0.0, 1.0]
    assert as_float(pd.Series([True, None, False], dtype=object)).tolist()[::2] == [1.0, 0.0]
    out = as_float(pd.Series(["3", "x", None]))
    assert out.iloc[0] == 3.0 and math.isnan(out.iloc[1])


# --------------------------------------------------------------------------- filters: SQL and pandas agree

@pytest.mark.parametrize("flt", [
    Filter("region", "=", "North"), Filter("region", "!=", "North"), Filter("amount", ">", 0),
    Filter("amount", ">=", 5), Filter("amount", "<", 5), Filter("amount", "<=", 5),
    Filter("region", "in", ["North", "South"]), Filter("region", "in", []), Filter("region", "is_null"),
    Filter("amount", "not_null"), Filter("ts", ">=", "2024-01-02"), Filter("flag", "=", True),
], ids=lambda f: f"{f.column}{f.op}{f.value}")
def test_filter_sql_and_pandas_mask_select_the_same_rows(small, flt):
    assert duck(small, flt.to_sql()) == int(flt.mask(small).sum())


def test_empty_in_list_is_false():
    assert Filter("region", "in", []).to_sql() == "FALSE"


def test_unsupported_filter_operator_is_rejected(small):
    with pytest.raises(ValueError, match="unsupported operator"):
        Filter("amount", "~", 1).mask(small)


# --------------------------------------------------------------------------- metric specs

@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("filters", [[], [Filter("region", "=", "North")], [Filter("amount", "is_null")]],
                         ids=["all", "north", "only-nulls"])
def test_metric_spec_duckdb_and_pandas_agree(small, agg, filters):
    spec = MetricSpec(agg, "amount", filters)
    con = duckdb.connect()
    con.register("t", small)
    via_sql = con.execute(spec.to_sql("t")).fetchone()[0]
    assert values_match(via_sql, spec.eval_pandas(small)), (agg, via_sql, spec.eval_pandas(small))


def test_count_without_column_counts_rows(small):
    spec = MetricSpec("count", None, [Filter("region", "=", "North")])
    assert spec.eval_pandas(small) == 2
    assert spec.to_sql("t") == 'SELECT COUNT(*) AS value FROM "t" WHERE "region" = \'North\''


@pytest.mark.parametrize("spec,message", [
    (MetricSpec("avg", "amount"), "unknown aggregation"),
    (MetricSpec("sum", None), "needs a column"),
    (MetricSpec("sum", "nope"), "unknown column"),
    (MetricSpec("sum", "amount", [Filter("nope", "=", 1)]), "unknown filter column"),
    (MetricSpec("sum", "amount", [Filter("region", "LIKE", "N%")]), "unknown filter operator"),
])
def test_metric_spec_validation(spec, message):
    with pytest.raises(ValueError, match=message):
        spec.validate(["region", "amount"])


def test_metric_spec_round_trips_through_dict():
    spec = MetricSpec("mean", "amount", [Filter("region", "in", ["North"]), Filter("amount", ">", 0)])
    assert MetricSpec.from_dict(spec.to_dict()) == spec


# --------------------------------------------------------------------------- registry

def test_registry_ids_numpy_cleaning_and_lookup():
    reg = FactRegistry()
    a = reg.add("rows", np.int64(5), unit="rows", agent="quality")
    b = reg.add("mean", np.float32(2.5), agent="bi")
    c = reg.add("flag", np.bool_(True), agent="bi")
    assert (a.id, b.id, c.id) == ("F1", "F2", "F3")
    assert type(a.value) is int and type(b.value) is float and type(c.value) is bool
    assert "F2" in reg and "F9" not in reg and len(reg) == 3
    assert [f.id for f in reg.by_agent("bi")] == ["F2", "F3"]
    assert reg.prompt_table(["F1"]) == "F1 | rows | 5"


def test_render_formats_values_and_reports_unknown_ids():
    reg = FactRegistry()
    reg.add("total", 1234567, description="total revenue")
    reg.add("share", 12.345, unit="%")
    text, unknown = reg.render("Revenue {{F1}} ({{ F2 }} of all), see {{F9}}.")
    assert text == "Revenue 1,234,567 (12.3% of all), see [unknown F9]."
    assert unknown == ["F9"]


def test_derived_facts_and_round_trip_keep_the_counter():
    reg = FactRegistry()
    reg.add("old", 100.0)
    reg.add("new", 125.0)
    d = reg.add_derived("growth", "pct_change", ["F1", "F2"], unit="%")
    assert d.value == 25.0 and d.method == "derived" and d.derived == {"op": "pct_change", "args": ["F1", "F2"]}
    again = FactRegistry.from_dict(reg.to_dict())
    assert again.get("F3").value == 25.0 and again.add("next", 1).id == "F4"


def test_registry_is_thread_safe():
    reg = FactRegistry()

    def work() -> None:
        for i in range(200):
            reg.add("x", i)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(reg) == 1600 and len({f.id for f in reg.all()}) == 1600


@pytest.mark.parametrize("op,values,expected", [
    ("pct_change", [100, 125], 25.0), ("pct_change", [-100, -50], 50.0), ("pct_change", [0, 5], None),
    ("ratio", [10, 4], 2.5), ("ratio", [1, 0], None), ("share", [25, 200], 12.5), ("diff", [5, 7], -2.0),
    ("skill", [80, 100], 20.0), ("sum", [1, 2, 3], 6.0), ("ratio", [None, 2], None),
])
def test_compute_derived(op, values, expected):
    got = compute_derived(op, values)
    assert got is None if expected is None else got == pytest.approx(expected)


def test_compute_derived_rejects_unknown_op():
    with pytest.raises(ValueError):
        compute_derived("power", [1, 2])


@pytest.mark.parametrize("a,b,match", [
    (1.0, 1.0 + 1e-9, True), (1.0, 1.01, False), (None, None, True), (None, 0, False),
    (float("nan"), float("nan"), True), ("North", "North", True), (pd.Timestamp("2024-01-01"), "2024-01-01", True),
    (dt.date(2024, 1, 2), pd.Timestamp("2024-01-01"), False),
])
def test_values_match(a, b, match):
    assert values_match(a, b) is match


@pytest.mark.parametrize("value,unit,text", [
    (None, None, "n/a"), (1234567, None, "1,234,567"), (12, "%", "12%"), (12.345, "%", "12.3%"),
    (0.1347, "fraction", "13.5%"), (0.004, "fraction", "0.40%"), (1234.5678, "currency", "1,234.57"),
    (2500.4, None, "2,500"), (3.14159, None, "3.14"), (0.5, None, "0.5"), (0.0, None, "0.00"),
    (0.01234, None, "0.01234"), (float("nan"), None, "n/a"), (True, None, "yes"),
    (pd.Timestamp("2024-03-01"), None, "2024-03-01"), (pd.Timestamp("2024-03-01 10:30"), None, "2024-03-01 10:30"),
    (5.0, "rows", "5"), ("text", None, "text"), (0.535, "pp", "53.5 pp"), (-0.004, "pp", "-0.40 pp"),
])
def test_format_value(value, unit, text):
    assert format_value(value, unit) == text


def test_to_jsonable_cleans_nested_numpy_and_dates():
    out = to_jsonable({"a": np.int64(1), "b": [np.float64("nan"), np.bool_(True)], "c": pd.Timestamp("2024-01-01"),
                       1: np.array([1.5, 2.5])})
    assert out == {"a": 1, "b": [None, True], "c": "2024-01-01T00:00:00", "1": [1.5, 2.5]}
