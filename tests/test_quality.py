"""Data quality: every planted problem is found, counted once, and its count re-checks against the data."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from dataintel.facts import FactRegistry
from dataintel.profiling import profile_dataframe
from dataintel.quality import assess_quality, robust_z
from dataintel.validation import verify_facts


def issue(rep, kind: str, column: str | None = None):
    return next((i for i in rep.issues if i.type == kind and (column is None or i.column == column)), None)


def make_messy(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    qty = rng.integers(1, 10, n)
    price = np.round(rng.uniform(5, 50, n), 2)
    df = pd.DataFrame({
        "order_id": [f"ORD-{i:05d}" for i in range(n)],
        "order_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "quantity": qty, "unit_price": price, "revenue": np.round(qty * price, 2),
        "discount_pct": [f"{v}%" for v in rng.integers(0, 30, n)],
        "segment": rng.choice(["Retail", "Wholesale"], n),
        "source": "web",
        "notes": None,
    })
    df.loc[3, "order_id"] = df.loc[4, "order_id"]  # a repeated identifier
    df.loc[5, "revenue"] = 9999.0  # breaks revenue = quantity x unit_price
    df.loc[6, "order_date"] = "2031-01-01"  # in the future
    df.loc[7, "order_date"] = "not a date"  # cannot be parsed
    df.loc[8, "discount_pct"] = "150%"  # out of range
    df.loc[[10, 11], "segment"] = "retail "  # a spelling variant (cleaning is not run here)
    return df


@pytest.fixture(scope="module")
def messy():
    tdf, profile = profile_dataframe(make_messy(), "t")
    facts = FactRegistry()
    rep = assess_quality(tdf, profile, facts, now=pd.Timestamp("2025-01-01"))
    con = duckdb.connect()
    con.register("t", tdf)
    return tdf, profile, facts, rep, (lambda sql: con.execute(sql).df())


def test_every_planted_problem_is_reported_once(messy):
    _, _, _, rep, _ = messy
    assert issue(rep, "duplicate_identifier", "order_id").count == 1
    assert issue(rep, "formula_violation", "revenue").count == 1
    assert issue(rep, "future_dates", "order_date").count == 1
    assert issue(rep, "unparseable_values", "order_date").examples == ["not a date"]
    assert issue(rep, "out_of_range", "discount_pct").count == 1
    assert issue(rep, "inconsistent_labels", "segment").count == 2
    assert issue(rep, "constant_column", "source") and issue(rep, "empty_column", "notes")
    assert issue(rep, "duplicate_rows") is None and issue(rep, "unexpected_negatives") is None


def test_score_and_ordering(messy):
    _, _, facts, rep, _ = messy
    assert set(rep.dimensions) == {"completeness", "uniqueness", "validity", "consistency"}
    weights = dict(zip(rep.dimensions, [0.3, 0.2, 0.25, 0.25]))
    assert rep.score == pytest.approx(sum(weights[k] * v for k, v in rep.dimensions.items())) and 0 < rep.score < 100
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    assert [order[i.severity] for i in rep.issues] == sorted(order[i.severity] for i in rep.issues)
    assert rep.to_dict()["score"] == round(rep.score, 2)


def test_quality_facts_re_check_against_sql(messy):
    tdf, profile, facts, _, query = messy
    summary = verify_facts(facts, tdf, query, profile)
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]
    assert summary.verified >= 5


def test_retail_quality_counts_the_planted_problems(engine, ds_id, df, profile, query):
    facts = FactRegistry()
    rep = assess_quality(df, profile, facts, cleaning=engine.cleaning(ds_id))
    assert issue(rep, "unexpected_negatives", "quantity").count == 1
    assert issue(rep, "unexpected_negatives", "revenue").count == 1
    assert issue(rep, "duplicate_rows_removed").count == 6
    assert issue(rep, "inconsistent_labels_fixed", "region").count == 5
    assert issue(rep, "inconsistent_labels") is None  # merged at ingestion, not reported twice
    assert issue(rep, "missing_values", "channel").count == profile.column("channel").n_missing > 0
    assert rep.dimensions["uniqueness"] < 100  # duplicates removed at ingestion still describe the source
    summary = verify_facts(facts, df, query, profile)  # cleaning counts re-check against the raw table
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]


def test_robust_z_falls_back_to_the_standard_score():
    assert robust_z(pd.Series([1.0, 1, 1, 1, 10])).iloc[-1] == pytest.approx(2.0)  # MAD is 0
    assert (robust_z(pd.Series([3.0] * 5)) == 0).all()
    assert robust_z(pd.Series([1.0, 2, 3, 4, 100])).iloc[-1] > 3.5
