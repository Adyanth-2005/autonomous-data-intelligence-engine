"""Independent validation: every fact recomputed another way, and LLM prose checked number by number."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from dataintel.facts import FactRegistry, Filter, MetricSpec
from dataintel.validation import (DOWN, NUM_RE, UP, _precision, _to_number, check_narrative, collapse_value_refs,
                                  publish, recompute, verify_facts, NotVerifiable)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({"region": ["North", "South", "North", "West"], "revenue": [100.0, 50.0, 25.0, 5.0]})


@pytest.fixture
def query(frame):
    con = duckdb.connect()
    con.register("sales", frame)
    return lambda sql: con.execute(sql).df()


# --------------------------------------------------------------------------- fact verification

def test_every_recomputation_path(frame, query):
    reg = FactRegistry()
    spec = MetricSpec("sum", "revenue", [Filter("region", "=", "North")])
    ok_duck = reg.add("north", 125.0, method="duckdb", spec=spec, table="sales")
    ok_pandas = reg.add("total", 180.0, method="pandas", spec=MetricSpec("sum", "revenue"), table="sales")
    ok_vsql = reg.add("max", 100.0, method="pandas", verify_sql="SELECT MAX(revenue) AS value FROM sales")
    cell = reg.add("cell", 50.0, method="duckdb", sql="SELECT region, revenue FROM sales ORDER BY revenue DESC",
                   evidence={"kind": "sql_cell", "row": 1, "column": "revenue"})
    mae = reg.add("mae", 1.0, method="model", evidence={"kind": "metric", "metric": "mae", "actual": [1, 2, 3],
                                                       "pred": [2, 3, 4]})
    s = reg.add("sum", 6.0, method="model", evidence={"kind": "sum", "values": [1, 2, 3]})
    med = reg.add("median", 2.0, method="model", evidence={"kind": "median", "values": [1, 2, 9]})
    cnt = reg.add("count", 3, method="model", evidence={"kind": "count", "values": [7, 8, 9]})
    best = reg.add("best", "ets", method="model", evidence={"kind": "argmin", "scores": {"ets": 1.0, "naive": 2.0,
                                                                                         "bad": None}})
    r2 = reg.add("r2", 1 - 2 / 2, method="model", evidence={"kind": "r2", "actual": [1, 2, 3], "pred": [2, 2, 2]})
    ws = reg.add("score", 2.5, method="model", evidence={"kind": "weighted_sum", "weights": [0.5, 1], "values": [1, 2]})
    share = reg.add_derived("north_share", "share", [ok_duck.id, ok_pandas.id], unit="%")
    summary = verify_facts(reg, frame, query)
    assert summary.failed == 0 and summary.not_verifiable == 0
    assert summary.verified == summary.checked == len(reg) and summary.numeric_accuracy_pct == 100.0
    assert all(f.verified for f in (ok_duck, ok_pandas, ok_vsql, cell, mae, s, med, cnt, best, r2, ws, share))
    assert "pandas" in ok_duck.verification_note and "DuckDB" in ok_pandas.verification_note


def test_wrong_value_fails_and_its_derived_children_fail_too(frame, query):
    reg = FactRegistry()
    wrong = reg.add("north", 130.0, method="duckdb", spec=MetricSpec("sum", "revenue", [Filter("region", "=", "North")]),
                    table="sales")
    total = reg.add("total", 180.0, method="duckdb", spec=MetricSpec("sum", "revenue"), table="sales")
    child = reg.add_derived("share", "share", [wrong.id, total.id], unit="%")
    summary = verify_facts(reg, frame, query)
    assert (summary.verified, summary.failed) == (1, 2)
    assert wrong.verified is False and child.verified is False and total.verified is True
    assert summary.numeric_accuracy_pct == pytest.approx(100 / 3, abs=1e-3)
    assert {c.fact_id for c in summary.failures} == {wrong.id, child.id}


def test_unverifiable_and_erroring_facts_are_counted_separately(frame, query):
    reg = FactRegistry()
    reg.add("opinion", 3.0, method="model")  # no evidence: cannot be recomputed
    reg.add("broken", 1.0, method="pandas", verify_sql="SELECT nope FROM sales")
    summary = verify_facts(reg, frame, query)
    assert summary.not_verifiable == 1 and summary.failed == 1
    assert "recomputation error" in summary.failures[0].note
    assert summary.coverage_pct == 50.0


def test_recompute_raises_not_verifiable_for_missing_inputs(frame, query):
    reg = FactRegistry()
    f = reg.add("orphan", 1.0, method="derived", derived={"op": "sum", "args": ["F99"]})
    with pytest.raises(NotVerifiable):
        recompute(f, reg, frame, query, None)


def test_update_false_leaves_facts_untouched(frame, query):
    reg = FactRegistry()
    f = reg.add("total", 180.0, method="duckdb", spec=MetricSpec("sum", "revenue"), table="sales")
    verify_facts(reg, frame, query, update=False)
    assert f.verified is None


# --------------------------------------------------------------------------- reading numbers in prose

@pytest.mark.parametrize("token,step", [
    ("203.73", 0.01), ("25.8M", 1e5), ("26M", 1e6), ("25,770,000", 1e4), ("5090", 10), ("380", 1), ("1,000", 1),
    ("$1.2bn", 1e8), ("86.5%", 0.1),
])
def test_precision_is_the_rounding_step_of_the_written_number(token, step):
    assert _precision(token) == pytest.approx(step)


@pytest.mark.parametrize("token,value", [("-$25.8M", -25.8e6), ("3 thousand", 3000.0), ("−7", -7.0), ("12.5%", 12.5),
                                         ("1,234", 1234.0)])
def test_to_number(token, value):
    assert _to_number(token) == pytest.approx(value)


def test_number_regex_skips_identifiers():
    assert NUM_RE.findall("model qwen3.6:27b on x86_64 saw 1,234 rows") == ["1,234"]


@pytest.mark.parametrize("text,up,down", [
    ("revenue is up 12%", True, False), ("deviations up to 92%", False, False), ("a follow-up review", False, False),
    ("set up alerts", False, False), ("drill down by region", False, False), ("sales went down", False, True),
    ("orders fell sharply", False, True), ("costs rose", True, False),
])
def test_direction_words(text, up, down):
    assert (bool(UP.search(text)), bool(DOWN.search(text))) == (up, down)


# --------------------------------------------------------------------------- value references

@pytest.fixture
def ref_facts() -> FactRegistry:
    reg = FactRegistry()
    reg.add("share", 101.84, unit="%")
    reg.add("total", 92437.0)
    return reg


@pytest.mark.parametrize("text,expected", [
    ("Share was 101.8% [F1].", "Share was {{F1}}."),
    ("Share was 101.8% {{F1}}.", "Share was {{F1}}."),
    ("Total reached {{F2}} [F2].", "Total reached {{F2}}."),
    ("Total reached [F2].", "Total reached {{F2}}."),
    ("Sales spiked in March [F2].", "Sales spiked in March."),
    ("Share was 55.0% [F1].", "Share was 55.0%."),
])
def test_collapse_value_refs(ref_facts, text, expected):
    assert collapse_value_refs(text, ref_facts) == expected


# --------------------------------------------------------------------------- narrative checks

@pytest.fixture
def facts() -> FactRegistry:
    reg = FactRegistry()
    reg.add("revenue", 25_769_773.0, unit="currency")
    reg.add("revenue_change_pct", -12.34, unit="%", description="revenue change vs last year")
    reg.add("return_rate", 0.1347, unit="fraction")
    reg.add("orders", 5057)
    return reg


def test_rounded_numbers_written_by_the_model_are_matched_to_facts(facts):
    chk = check_narrative("Revenue was $25.8M and the return rate 13.5%.", facts)
    assert (chk.numeric_claims, chk.untagged_supported, chk.unsupported) == (2, 2, 0)
    assert "{{F1}}" in chk.text and "{{F3}}" in chk.text


def test_wrongly_rounded_or_invented_numbers_are_unsupported(facts):
    chk = check_narrative("Revenue was $25.7M from 5090 orders.", facts)
    assert chk.unsupported == 2 and chk.unsupported_rate == 1.0
    assert chk.text.count("[unverified]") == 2
    assert {i["type"] for i in chk.issues} == {"unsupported_number"}


def test_sign_must_match_the_wording(facts):
    assert check_narrative("Revenue fell 12.3% year on year.", facts).unsupported == 0
    bad = check_narrative("Revenue grew 12.3% year on year.", facts)
    assert bad.unsupported == 1 and any(i["type"] == "direction_mismatch" for i in bad.issues)
    tagged = check_narrative("Revenue increased by {{F2}} this year.", facts)
    assert any(i["type"] == "direction_mismatch" for i in tagged.issues)


def test_unknown_placeholders_are_replaced(facts):
    chk = check_narrative("Margin hit {{F99}}.", facts)
    assert "[unverified]" in chk.text and chk.issues[0]["type"] == "unknown_fact"


def test_dates_years_quarters_and_small_counts_are_not_claims(facts):
    chk = check_narrative("In Q3 2024, on 2024-03-15, the top 5 regions led; 7,777 is allowed.", facts,
                          allowed_numbers={7777.0})
    assert chk.numeric_claims == 0 and not chk.issues


def test_causal_and_overclaiming_language_is_softened(facts):
    chk = check_narrative("Sales dropped because of the outage and will definitely recover.", facts)
    assert "because of" not in chk.text and "will definitely" not in chk.text and "is expected to" in chk.text
    assert {"causal_language", "overclaim"} <= {i["type"] for i in chk.issues}


def test_a_fact_used_twice_in_one_sentence_is_flagged(facts):
    chk = check_narrative("Orders were {{F4}} versus {{F4}} last year.", facts)
    assert any(i["type"] == "repeated_fact" for i in chk.issues)


def test_publish_renders_placeholders(facts):
    assert publish("Orders: {{F4}}.", facts) == "Orders: 5,057."


def test_loosely_written_references_are_normalised(facts):
    chk = check_narrative("Orders were {F4}. Revenue was {{ f1 }}.", facts)
    assert "{{F4}}" in chk.text and "{{F1}}" in chk.text and chk.supported == 2
    assert [i["type"] for i in chk.issues] == ["malformed_reference", "malformed_reference"]


def test_a_number_written_inside_braces_is_checked_like_any_typed_number(facts):
    # seen in a real run: "{{F28.3%}}" is neither a placeholder nor visible to the number scan
    ok = check_narrative("Returns were {{F13.5%}} of orders.", facts)
    assert "{{F3}}" in ok.text and (ok.untagged_supported, ok.unsupported) == (1, 0)
    bad = check_narrative("The spike was {{F28.3%}} above normal.", facts)
    assert bad.unsupported == 1 and "[unverified]" in bad.text and "{" not in bad.text
    signed = check_narrative("Revenue changed by {{F-12.3%}}.", facts)
    assert "{{F2}}" in signed.text and signed.unsupported == 0


def test_publish_never_leaks_reference_syntax(facts):
    out = publish("Margin was {{F28.3%}} and {{x9}}; orders {{F4}}.", facts)
    assert out == "Margin was [unverified] and [unverified]; orders 5,057."
