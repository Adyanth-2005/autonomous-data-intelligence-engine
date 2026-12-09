"""KPIs: rule-based plus LLM proposals that are validated against the real schema and values before use."""
from __future__ import annotations

import pandas as pd
import pytest

from dataintel.facts import FactRegistry, MetricSpec
from dataintel.kpi import (KPI_SCHEMA, _coerce_filter_value, _same_number, compute_kpi, period_comparisons,
                           rule_based_kpis, run_bi, segment_breakdown, validate_llm_kpi)
from dataintel.llm import ScriptedLLM
from dataintel.validation import verify_facts


def kp(name, agg, col, fcol="", fval="", kind="value", den=("none", "")) -> dict:
    return {"name": name, "description": name, "why": "test", "kind": kind, "numerator_agg": agg,
            "numerator_column": col, "filter_column": fcol, "filter_value": fval, "denominator_agg": den[0],
            "denominator_column": den[1]}


PROPOSALS = [
    kp("Online revenue", "sum", "revenue", "channel", "online"),  # accepted: the value is matched case-insensitively
    kp("Revenue per unit", "sum", "revenue", kind="ratio", den=("sum", "quantity")),  # accepted ratio
    kp("Profit", "sum", "profit"),  # no such column
    kp("Martian revenue", "sum", "revenue", "region", "Mars"),  # value not in the data
    kp("Sum of regions", "sum", "region"),  # not numeric
    kp("Total sales", "sum", "revenue"),  # same formula as the rule KPI "Total revenue"
    kp("Orders", "count_distinct", "order_id"),  # same number as "Records"
    kp("Return share", "mean", "returned"),  # 0.06 is the same number as the 6% "returned rate"
]


def test_rule_based_kpis_follow_the_column_roles(profile):
    names = [k.name for k in rule_based_kpis(profile)]
    assert names[:3] == ["Records", "Total revenue", "Average revenue per record"]
    assert "returned rate" in names and "Average discount" in names
    assert not any(n.startswith("Distinct order_id") for n in names)  # unique per row: not a customer-like key


async def test_llm_kpis_are_validated_deduplicated_and_computed(query, df, profile):
    llm = ScriptedLLM(lambda messages, schema: {"kpis": PROPOSALS})
    facts = FactRegistry()
    bi = await run_bi(query, df, profile, facts, llm)
    assert bi.llm_used and llm.calls[0]["schema"] == KPI_SCHEMA
    assert "Business domain" in llm.calls[0]["messages"][1]["content"]
    by_name = {k.spec.name: k for k in bi.kpis}
    online = by_name["Online revenue"]
    assert online.spec.source == "llm" and online.spec.numerator.filters[0].value == "Online"
    assert online.value == pytest.approx(df.loc[df["channel"] == "Online", "revenue"].sum())
    assert by_name["Revenue per unit"].value == pytest.approx(df["revenue"].sum() / df["quantity"].sum())
    reasons = {r["kpi"]: r["reason"] for r in bi.rejected_llm_kpis}
    assert "does not exist" in reasons["Profit"] and "does not occur" in reasons["Martian revenue"]
    assert "non-numeric" in reasons["Sum of regions"] and "duplicate" in reasons["Total sales"]
    assert "same value as the KPI 'Records'" in reasons["Orders"]
    assert "same value as the KPI 'returned rate'" in reasons["Return share"]
    summary = verify_facts(facts, df, query, profile)
    assert summary.failed == 0 and summary.verified == len(facts)


async def test_without_an_llm_only_rule_kpis_are_used(query, df, profile):
    bi = await run_bi(query, df, profile, FactRegistry(), ScriptedLLM(is_available=False))
    assert not bi.llm_used and all(k.spec.source == "rule" for k in bi.kpis)
    broken = await run_bi(query, df, profile, FactRegistry(), ScriptedLLM(lambda m, s: RuntimeError("model crashed")))
    assert not broken.llm_used and len(broken.kpis) == len(bi.kpis)  # an LLM failure never loses the rule KPIs


def test_kpi_display_units(query, df, profile):
    facts = FactRegistry()
    spec, _ = validate_llm_kpi(kp("Return rate", "mean", "returned"), df, profile)
    assert spec.unit == "fraction"  # the mean of a yes/no column is shown as a percentage
    res = compute_kpi(spec, query, profile, facts)
    assert res.value == pytest.approx(df["returned"].mean())
    mislabelled, _ = validate_llm_kpi(kp("Revenue", "sum", "revenue", kind="ratio"), df, profile)
    assert mislabelled.kind == "value"  # a ratio without a denominator is a plain aggregate


def test_segments_and_shares(query, df, profile):
    facts = FactRegistry()
    segs = segment_breakdown(query, profile, facts)
    region = segs["region"]
    assert len(region) == 4 and sum(s.share_pct for s in region) == pytest.approx(100)
    assert region[0].amount == pytest.approx(df.groupby("region")["revenue"].sum().max())
    assert verify_facts(facts, df, query, profile).failed == 0


def test_period_comparisons_use_the_last_complete_month(query, df, profile):
    facts = FactRegistry()
    comps = {c["comparison"]: c for c in period_comparisons(query, profile, facts)}
    mom, yoy = comps["month over month"], comps["year over year"]
    assert (mom["current_period"], mom["previous_period"], yoy["previous_period"]) == ("2024-11", "2024-10", "2023-11")
    month = df["order_date"].dt.to_period("M").astype(str)
    cur, prev = df.loc[month == "2024-11", "revenue"].sum(), df.loc[month == "2024-10", "revenue"].sum()
    assert mom["change_pct"] == pytest.approx((cur - prev) / prev * 100)
    assert verify_facts(facts, df, query, profile).failed == 0


def test_filter_values_are_coerced_to_the_column_type():
    df = pd.DataFrame({"b": pd.array([True, False], dtype="boolean"), "n": [1.0, 2.0],
                       "t": pd.to_datetime(["2024-01-01", "2024-01-02"]), "s": ["North", "South"]})
    assert _coerce_filter_value(df, "b", "Yes") == (True, True)
    assert _coerce_filter_value(df, "n", "2") == (2.0, True) and _coerce_filter_value(df, "n", "two") == (None, False)
    assert _coerce_filter_value(df, "t", "2024-01-02") == (pd.Timestamp("2024-01-02"), True)
    assert _coerce_filter_value(df, "t", "someday") == (None, False)
    assert _coerce_filter_value(df, "s", "north") == ("North", True) and _coerce_filter_value(df, "s", "x")[1] is False


def test_same_number_treats_rates_and_percentages_alike():
    assert _same_number(0.06, 6.0) and _same_number(5, 5.0) and not _same_number(5, 6)
    assert not _same_number("a", 1) and not _same_number(float("nan"), float("nan"))
    assert MetricSpec("count").to_sql("t").startswith("SELECT COUNT(*)")
