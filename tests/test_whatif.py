"""What-if: exact formula propagation when the data has one, otherwise a driver model with a band."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dataintel.facts import FactRegistry, Filter
from dataintel.profiling import Relationship, profile_dataframe
from dataintel.validation import verify_facts
from dataintel.whatif import Change, _formula_sql, default_scenarios, find_formula, simulate


def formula_revenue(df: pd.DataFrame, qty: float = 1.0, price: float = 1.0, disc: float = 1.0,
                    mask: pd.Series | None = None) -> float:
    m = pd.Series(True, index=df.index) if mask is None else mask
    q = df["quantity"] * np.where(m, qty, 1.0)
    p = df["unit_price"] * np.where(m, price, 1.0)
    d = df["discount"] * np.where(m, disc, 1.0)
    return float((q * p * (1 - d)).sum())


def test_a_price_change_moves_revenue_by_exactly_that_much(df, profile, settings, query):
    facts = FactRegistry()
    res = simulate(df, profile, [Change("unit_price", 10.0)], settings, facts=facts)
    assert res.method == "formula" and res.delta_pct == pytest.approx(10.0) and res.elasticity == pytest.approx(1.0)
    assert res.baseline_total == pytest.approx(formula_revenue(df))
    assert verify_facts(facts, df, query, profile).failed == 0  # both totals re-computed in DuckDB SQL


def test_filtered_and_combined_changes(df, profile, settings, query):
    facts = FactRegistry()
    north = df["region"] == "North"
    res = simulate(df, profile, [Change("quantity", 20.0), Change("discount", -50.0)], settings,
                   filters=[Filter("region", "=", "North")], facts=facts)
    expected = formula_revenue(df, qty=1.2, disc=0.5, mask=north)
    assert res.scenario_total == pytest.approx(expected) and res.elasticity is None
    assert verify_facts(facts, df, query, profile).failed == 0


def make_drivers(n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1, x2 = rng.uniform(10, 20, n), rng.uniform(0, 5, n)
    return pd.DataFrame({"ad_spend": x1.round(2), "visits": x2.round(2),
                         "store": rng.choice(["A", "B", "C"], n),
                         "sales": (3 * x1 + 2 * x2 + rng.normal(0, 1, n)).round(2)})


@pytest.fixture(scope="module")
def drivers():
    tdf, prof = profile_dataframe(make_drivers(), "drivers")
    return tdf, prof


def test_without_a_formula_a_driver_model_estimates_the_change(drivers, settings):
    tdf, prof = drivers
    assert find_formula(prof, "sales", ["ad_spend"]) is None
    facts = FactRegistry()
    res = simulate(tdf, prof, [Change("ad_spend", 10.0)], settings, target="sales", facts=facts, n_boot=3)
    true_pct = 3 * 0.1 * tdf["ad_spend"].sum() / tdf["sales"].sum() * 100
    assert res.method == "model" and res.delta_pct == pytest.approx(true_pct, rel=0.25)
    assert res.interval_pct[0] <= res.delta_pct <= res.interval_pct[1] and res.model_quality["holdout_r2"] > 0.8
    assert res.caveat and "not proven causal" in res.caveat and res.sensitivity[0]["column"] == "ad_spend"
    query = lambda sql: (_ for _ in ()).throw(AssertionError("model facts must not need SQL"))  # noqa: E731
    assert verify_facts(facts, tdf, query, prof).failed == 0  # R² and the median re-computed from the evidence


def test_far_out_of_range_changes_carry_a_warning(drivers, settings):
    tdf, prof = drivers
    res = simulate(tdf, prof, [Change("ad_spend", 400.0)], settings, target="sales", n_boot=1)
    assert any("extrapolating" in w for w in res.warnings)


@pytest.mark.parametrize("changes,target,message", [
    ([Change("nope", 5)], None, "unknown column"),
    ([Change("revenue", 5)], None, "not the target"),
    ([Change("quantity", 900)], None, "500%"),
])
def test_bad_scenarios_are_refused(df, profile, settings, changes, target, message):
    with pytest.raises(ValueError, match=message):
        simulate(df, profile, changes, settings, target=target)


def test_a_change_the_model_cannot_use_is_refused(drivers, settings):
    tdf, prof = drivers
    with pytest.raises(ValueError, match="not usable as a driver"):
        simulate(tdf, prof, [Change("store", 10)], settings, target="sales")


def test_default_scenarios_and_formula_lookup(profile):
    scenarios = default_scenarios(profile)
    rel = find_formula(profile, "revenue", ["quantity"])
    assert len(scenarios) == 2 and all(t == "revenue" and c[0].column in rel.inputs for t, c in scenarios)
    assert find_formula(profile, "revenue", ["quantity", "region"]) is None
    with pytest.raises(ValueError, match="unsupported"):
        _formula_sql(Relationship("y", "ratio", ["a", "b"], "y = a / b", 100.0), {})
