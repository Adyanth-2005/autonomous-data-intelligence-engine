"""Anomaly detection: incidents in one series, explanations (drivers, volume/value, data checks), verifiable facts."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

from conftest import SPIKE_DAY
from dataintel.agents.specialists import _deviation_text
from dataintel.anomaly import (Driver, TimeAnomaly, _explain_text, _resid_z, baseline_periods, choose_metrics,
                               data_checks, detect_in_series, detect_rows, deviation_pct, expected_values,
                               explain_drivers, is_intermittent, position_noise_ratios, run_anomaly_detection,
                               seg_label, series_z, volume_value_split, zero_share)
from dataintel.rag.corpus import build_corpus
from dataintel.facts import FactRegistry, format_value
from dataintel.validation import verify_facts

NULL_SPIKE = "2024-03-14"


def daily(n: int = 140, level: float = 100.0, amp: float = 10.0) -> pd.Series:
    """Weekly seasonality plus an alternating +-0.5 wiggle, so the residual spread is known (MAD ~ 0.5)."""
    t = np.arange(n)
    wiggle = np.where(t % 2 == 0, 0.5, -0.5)
    return pd.Series(level + amp * np.sin(2 * np.pi * t / 7) + wiggle,
                     index=pd.date_range("2024-01-01", periods=n, freq="D"))


# --------------------------------------------------------------------------- one series

def test_a_clean_seasonal_series_has_no_anomalies():
    assert detect_in_series(daily(), 7).empty


def test_a_spike_is_flagged_with_its_direction_and_size():
    y = daily()
    y.iloc[70] += 40
    out = detect_in_series(y, 7)
    assert list(out["period"]) == [y.index[70]]
    row = out.iloc[0]
    assert row["z"] > 3.5 and row["resid"] == pytest.approx(40, abs=4) and row["incident"] == 1


def test_an_incident_extends_to_weaker_neighbours_in_the_same_direction():
    y = daily()
    y.iloc[69] -= 3.5  # adjacent but the other way: not part of the incident
    y.iloc[[70, 73]] += 4  # weak (z 3-4 but under 5% of the level): only flagged next to a strong day
    y.iloc[[71, 72]] += 15  # strong
    y.iloc[100] += 4  # weak and isolated: never flagged
    out = detect_in_series(y, 7)
    assert sorted(out["period"]) == list(y.index[70:74])
    assert set(out["incident"]) == {1} and out["peak"].nunique() == 1


def test_incidents_are_ranked_by_their_strongest_period():
    y = daily()
    y.iloc[30] += 12
    y.iloc[90] -= 30
    out = detect_in_series(y, 7)
    assert list(out["period"]) == [y.index[90], y.index[30]]
    assert out.iloc[0]["resid"] < 0 < out.iloc[1]["resid"]


def test_a_near_perfect_fit_cannot_produce_absurd_z_scores():
    resid = pd.Series([0.0] * 20 + [10.0])
    z = _resid_z(resid, level=1000.0)  # MAD is 0: the spread is floored at 0.2% of the level
    assert z.iloc[-1] == pytest.approx(0.6745 * 10 / 2.0) and z.iloc[0] == 0
    growth = pd.Series(1000 * 1.02 ** np.arange(47), index=pd.date_range("2020-01-01", periods=47, freq="MS"))
    growth.iloc[30] *= 1.15
    out = detect_in_series(growth, 12)
    assert list(out["period"]) == [growth.index[30]] and out["z"].abs().max() < 1000


def weekly_noise(seed: int, n: int = 730) -> pd.Series:
    """A weekly pattern, a gentle trend and Gaussian noise: nothing to find."""
    rng = np.random.default_rng(seed)
    return pd.Series(500 + 60 * np.sin(2 * np.pi * np.arange(n) / 7) + np.linspace(0, 80, n) + rng.normal(0, 30, n),
                     index=pd.date_range("2023-01-01", periods=n, freq="D"))


def test_pure_noise_is_rarely_flagged():
    # Robust STL with its default 7-cycle seasonal window over-fits noise: it rejects 7-13% of ordinary days, fits
    # the rest too tightly, and the shrunken spread turned 2 years of pure noise into 11-25 "anomalies" per series.
    flags = [len(detect_in_series(weekly_noise(seed), 7)) for seed in range(100, 106)]
    assert sum(flags) <= 6, flags
    months = pd.date_range("2021-01-01", periods=48, freq="MS")
    for seed in range(200, 203):  # 4 values per calendar month: robust STL collapsed (spread 2-16 vs noise 40)
        rng = np.random.default_rng(seed)
        y = pd.Series(1000 + 150 * np.sin(2 * np.pi * np.arange(48) / 12) + rng.normal(0, 40, 48), index=months)
        assert len(detect_in_series(y, 12)) <= 1


def test_closed_days_do_not_shrink_the_spread():
    """Closed every Sunday: the exact zeros used to shrink the robust spread (23-52 false flags a year)."""
    for seed in range(400, 403):
        rng = np.random.default_rng(seed)
        days = pd.date_range("2024-01-01", periods=364, freq="D")
        y = pd.Series(np.where(days.dayofweek == 6, 0.0, 500 + 100 * (days.dayofweek == 5) + rng.normal(0, 30, 364)),
                      index=days)
        planted = {days[100]: 0.6, days[200]: 1.5, days[250]: 0.7}
        for day, factor in planted.items():
            y[day] *= factor
        sunday = days[days.dayofweek == 6][40]
        y[sunday] = 350.0  # trade on a day that is always closed
        got = set(detect_in_series(y, 7)["period"])
        assert set(planted) | {sunday} <= got and len(got) <= 4 + 3, sorted(got - set(planted) - {sunday})


def test_open_hours_do_not_shrink_the_spread():
    """A shop open 08-22: 215-238 false flags in 60 days before, from the zeros of the closed hours."""
    rng = np.random.default_rng(500)
    hours = pd.date_range("2024-03-01", periods=24 * 60, freq="h")
    shape = 100 + 40 * np.exp(-((hours.hour - 13) ** 2) / 8)
    y = pd.Series(np.where((hours.hour >= 8) & (hours.hour < 22), shape + rng.normal(0, 8, len(hours)), 0.0),
                  index=hours)
    outage, night_sale, rush = (pd.Timestamp("2024-04-10 12:00"), pd.Timestamp("2024-03-31 03:00"),
                                pd.Timestamp("2024-03-21 15:00"))
    y[outage], y[night_sale] = 0.0, 90.0
    y[rush] *= 1.6
    got = set(detect_in_series(y, 24)["period"])
    assert {outage, night_sale, rush} <= got and len(got) <= 3 + 3, sorted(got)


def busy_weekends(seed: int, n: int = 730) -> pd.Series:
    """Weekend sales twice the weekday level and twice as variable (noise in proportion to the level)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", periods=n, freq="D")
    return pd.Series(np.where(days.dayofweek >= 5, 2.0, 1.0) * (500 + rng.normal(0, 40, n)), index=days)


def test_busy_weekends_are_not_anomalies():
    """One spread for every day gave these six series 4-16 false flags each, nearly all ordinary weekends."""
    flags = [len(detect_in_series(busy_weekends(seed), 7)) for seed in range(810, 816)]
    assert sum(flags) <= 6 and max(flags) <= 2, flags
    y = busy_weekends(810)
    wednesday, sunday = y.index[304], y.index[455]
    y[wednesday] *= 0.5
    y[sunday] *= 1.6
    assert set(detect_in_series(y, 7)["period"]) == {wednesday, sunday}


def test_a_season_position_gets_its_own_noise_level_only_when_it_clearly_differs():
    rng = np.random.default_rng(5)
    days = pd.date_range("2023-01-01", periods=730, freq="D")
    weekend, every_day = days.dayofweek >= 5, np.ones(730, dtype=bool)
    busy = position_noise_ratios(rng.normal(0, 1, 730) * np.where(weekend, 2.0, 1.0), every_day, 7)
    assert 1.8 < busy[weekend].mean() / busy[~weekend].mean() < 2.2
    assert np.all(position_noise_ratios(rng.normal(0, 1, 730), every_day, 7) == 1.0)  # even noise: one spread
    closed_sundays = position_noise_ratios(rng.normal(0, 1, 730), days.dayofweek != 6, 7)
    assert np.all(closed_sundays[days.dayofweek == 6] == 1.0)  # a closed day is scored against the common spread
    exact_sundays = rng.normal(0, 1, 730) * (days.dayofweek != 6)  # no noise to measure on Sundays: common spread
    assert np.all(position_noise_ratios(exact_sundays, every_day, 7)[days.dayofweek == 6] == 1.0)
    december = np.where(np.arange(48) % 12 == 11, 3.0, 1.0)  # four years of months: four values per month
    assert np.all(position_noise_ratios(rng.normal(0, 1, 48) * december, np.ones(48, dtype=bool), 12) == 1.0)


def test_a_sustained_moderate_shift_is_flagged_whole():
    """A week at -20% on about 6% daily noise: each day is roughly 3 standard deviations low, so few days pass the
    threshold alone, but together the moderate days are significant and the week is one incident."""
    for seed in range(300, 304):
        y = weekly_noise(seed)
        week = set(y.index[600:607])
        y[list(week)] *= 0.8
        got = set(detect_in_series(y, 7)["period"])
        assert len(got & week) >= 6 and len(got - week) <= 1, (seed, sorted(got))


def test_a_run_does_not_pull_in_ordinary_neighbours():
    """Days next to a strong incident that deviate the same way only a little (z about 1-2) stay out of it: an
    incident grows by the weaker-neighbour rule or by its moderate days' own combined evidence, not by riding on
    its strong days."""
    y = daily()
    y.iloc[60:67] += 40
    y.iloc[[59, 67]] += 1.5
    out = detect_in_series(y, 7)
    assert sorted(out["period"]) == list(y.index[60:67]) and set(out["incident_len"]) == {7}
    a = TimeAnomaly(metric="number of records", measure=None, agg="count", period="2024-03-01T00:00:00",
                    actual=140.0, expected=100.0, deviation_pct=40.0, z_score=37.6, direction="spike",
                    incident_periods=7)
    assert "part of a run of 7 consecutive periods" in _explain_text(a, "D")


SAAS_CHURN = [0.0157, 0.0247, 0.0218, 0.0144, 0.0182, 0.0098, 0.0145, 0.0063, 0.0103, 0.0137, 0.0126, 0.0100,
              0.0120, 0.0139, 0.0213, 0.0130, 0.0140, 0.0149, 0.0093, 0.0126, 0.0111, 0.0149, 0.0119, 0.0151,
              0.0158, 0.0139, 0.0150, 0.0149, 0.0128, 0.0278, 0.0160, 0.0157, 0.0165, 0.0124, 0.0127, 0.0137,
              0.0116, 0.0162, 0.0111, 0.0120, 0.0166, 0.0138, 0.0145, 0.0145, 0.0150, 0.0146, 0.0124]


def test_a_spike_in_four_years_of_monthly_rates_is_found():
    """Monthly churn of the saas sample, with its planted spike in June 2023. Four values per calendar month: with a
    13-season window robust STL switched to the plain fit (which absorbs a third of the spike), so the default window
    is kept below six seasons."""
    y = pd.Series(SAAS_CHURN, index=pd.date_range("2021-01-01", periods=47, freq="MS"))
    counts = pd.Series(np.linspace(1500, 3200, 47).round(), index=y.index)
    out = detect_in_series(y, 12, counts=counts, rate=True)
    assert list(out["period"]) == [pd.Timestamp("2023-06-01")]


def test_short_series_use_a_rolling_median():
    y = pd.Series([10.0, 11, 9, 10, 50, 10, 11, 9, 10, 10, 11, 9])
    exp = expected_values(y, 7)  # needs 15 points for STL with a weekly season
    assert exp.iloc[4] == pytest.approx(10.0)
    assert detect_in_series(y.iloc[:9], 7).empty  # under 10 periods: nothing is judged


def test_flag_rates_need_enough_records_to_count():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=120, freq="D")
    rate = pd.Series(0.1 + rng.normal(0, 0.005, 120), index=idx)
    counts = pd.Series(200.0, index=idx)
    rate.iloc[60], counts.iloc[60] = 0.5, 2  # 1 of 2 records: no evidence
    rate.iloc[90] = 0.3  # 60 of 200 records: real
    with_counts = set(detect_in_series(rate, 7, counts=counts, rate=True)["period"])
    assert idx[90] in with_counts and idx[60] not in with_counts
    assert idx[60] in set(detect_in_series(rate, 7)["period"])  # the plain robust z alone would flag it


# --------------------------------------------------------------------------- helpers on the retail fixture

def test_baseline_periods_use_the_same_season_position_and_skip_other_anomalies():
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    assert baseline_periods(idx, idx[40], 7, set()) == [idx[33], idx[26], idx[19], idx[12]]
    assert baseline_periods(idx, idx[40], 7, {idx[33]}) == [idx[26], idx[19], idx[12], idx[5]]
    assert baseline_periods(idx, idx[2], 7, set()) == [idx[9], idx[16], idx[23], idx[30]]  # nothing earlier


def test_metrics_scanned_skip_formula_inputs(profile):
    metrics = choose_metrics(profile)
    assert metrics[0] == ("revenue", "sum", "total revenue")
    assert (None, "count", "number of records") in metrics and ("returned", "mean", "rate of returned") in metrics
    assert not {"quantity", "unit_price", "discount"} & {m for m, _, _ in metrics}  # inputs of revenue's formula


def test_volume_value_split_attributes_the_retail_spike_to_value_per_order(query, profile):
    period = pd.Timestamp(SPIKE_DAY)
    base = [period - pd.Timedelta(7 * k, "D") for k in range(1, 5)]
    split = volume_value_split(query, profile, "revenue", period, base)
    assert split["volume_share_pct"] == pytest.approx(0, abs=1e-9)
    assert split["value_share_pct"] == pytest.approx(100) and split["records_change_pct"] == 0
    assert split["avg_value_change_pct"] > 100


def test_data_checks_flag_a_collection_gap(query, profile):
    idx = pd.date_range("2023-03-01", periods=10, freq="D")
    counts = pd.Series(5.0, index=idx)
    counts.iloc[5] = 1.0
    assert any("data-collection gap" in n for n in data_checks(query, profile, idx[5], counts))
    assert data_checks(query, profile, idx[4], counts) == []


def test_row_anomalies_come_with_reasons(df, profile):
    rows = detect_rows(df, profile)
    assert 0 < len(rows) <= 25 and all(r.reasons for r in rows)
    assert rows == sorted(rows, key=lambda r: -r.score)
    assert all(0 < r.score <= 1 for r in rows)
    top = df.loc[rows[0].row]  # the most extreme order: one of the 8x orders on the planted spike day
    assert str(top["order_date"].date()) == SPIKE_DAY and "robust SDs above typical" in rows[0].reasons[0]
    assert detect_rows(df.head(40), profile) == []


def test_without_a_time_column_only_rows_are_scanned(query, df, profile):
    rep = run_anomaly_detection(query, df, dataclasses.replace(profile, time_column=None))
    assert rep.time_anomalies == [] and "No time column" in rep.notes[0] and rep.row_anomalies


def test_the_planted_retail_spike_is_found_and_its_facts_verify(report):
    anomalies = report["anomalies"]["time_anomalies"]
    spike = [a for a in anomalies if a["period"].startswith(SPIKE_DAY)]
    assert len(spike) == 1 and spike[0]["direction"] == "spike" and spike[0]["deviation_pct"] > 100
    checked = [report["facts"][i] for i in spike[0]["fact_ids"].values()]
    assert len(checked) >= 3 and all(f["verified"] is True for f in checked), checked


# --------------------------------------------------------------------------- missing-value drivers, time-aliased dims

def make_null_driver() -> pd.DataFrame:
    """13 orders a day; on NULL_SPIKE 40 extra orders arrive without a channel. `weekday` is one value per day."""
    rng = np.random.default_rng(1)
    rows = []
    for day in pd.date_range("2024-01-01", periods=120, freq="D"):
        mix = [("Online", 5), ("Store", 4), ("Phone", 3), (None, 1)]
        if str(day.date()) == NULL_SPIKE:
            mix.append((None, 40))
        for channel, n in mix:
            for _ in range(n):
                rows.append({"date": day.strftime("%Y-%m-%d"), "weekday": day.day_name(), "channel": channel,
                             "amount": round(100 + rng.normal(0, 5), 2)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def null_case(engine):
    ds = engine.ingest_bytes(make_null_driver().to_csv(index=False).encode(), "null_driver.csv")["dataset_id"]
    profile, df, query = engine.profile(ds), engine.dataframe(ds), engine.query_fn(ds, 30)
    facts = FactRegistry()
    return profile, df, query, facts, run_anomaly_detection(query, df, profile, facts)


def test_rows_without_a_value_form_their_own_driver_and_its_facts_verify(null_case):
    profile, df, query, facts, rep = null_case
    hits = [a for a in rep.time_anomalies if a.period.startswith(NULL_SPIKE)]
    assert len(hits) == 1, [a.period for a in rep.time_anomalies]  # both metrics flag it: reported once
    a = hits[0]
    assert a.direction == "spike" and a.also_flagged
    d = a.drivers[0]
    assert (d.dimension, d.value) == ("channel", None) and d.share_pct > 90 and d.expected > 0
    assert "channel = (missing)" in a.explanation and "None" not in a.explanation
    summary = verify_facts(facts, df, query, profile)
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]
    assert facts.get(d.fact_id).verified is True and facts.get(a.fact_ids["driver_share"]).verified is True


def test_a_dimension_that_changes_with_time_never_explains_a_change(null_case):
    profile, df, query, facts, rep = null_case
    assert "weekday" in profile.dimensions
    assert all(d.dimension != "weekday" for a in rep.time_anomalies for d in a.drivers)
    only_weekday = copy.deepcopy(profile)
    for c in only_weekday.columns:
        if c.name == "channel":
            c.role = "attribute"
    period = pd.Timestamp(NULL_SPIKE)
    base = [period - pd.Timedelta(7 * k, "D") for k in range(1, 5)]
    assert explain_drivers(query, only_weekday, None, "count", period, base) == []


# --------------------------------------------------------------------------- explanation text

def anomaly(**kw) -> TimeAnomaly:
    base = dict(metric="total revenue", measure="revenue", agg="sum", period="2024-06-15T00:00:00", actual=500.0,
                expected=100.0, deviation_pct=400.0, z_score=12.34, direction="spike")
    return TimeAnomaly(**{**base, **kw})


def test_explanations_cover_every_part():
    text = _explain_text(anomaly(
        also_flagged=["number of records"], data_checks=["only 1 records vs a typical 5: possible data-collection gap"],
        drivers=[Driver("region", "North", 450, 50, 400, 100.0, baseline_share_pct=25.0)],
        decomposition={"volume_share_pct": 20.0, "value_share_pct": 80.0}), "D")
    assert text.startswith("total revenue on 2024-06-15 was ") and "(+400.0%, robust z = 12.3)" in text
    assert "Also unusual in the same period: number of records." in text and "Possible data issue:" in text
    assert "Largest contributor: region = North (100% of the change while normally 25% of the total" in text
    assert "About 20% of the change came from the number of records and 80% from the average value" in text


def test_explanations_for_broad_moves_and_offsetting_parts():
    broad = _explain_text(anomaly(drivers=[Driver("region", None, 130, 100, 30, 30.0, baseline_share_pct=25.0)],
                                  decomposition={"volume_share_pct": -10.0, "value_share_pct": 110.0}), "D")
    assert "broad-based" in broad and "(missing)" in broad and "number of records moved the other way" in broad
    vol = _explain_text(anomaly(deviation_pct=None, decomposition={"volume_share_pct": 130.0, "value_share_pct": -30.0}),
                        "D")
    assert "(+400.00 vs expected, robust z = 12.3)" in vol and "average value per record moved the other way" in vol
    assert seg_label(None) == "(missing)" and seg_label(3) == "3"


def test_explanations_for_mostly_zero_metrics_give_the_difference_in_their_own_units():
    disc = _explain_text(anomaly(metric="average discount_pct", measure="discount_pct", agg="mean", actual=25.0,
                                 expected=0.68, deviation_pct=None, z_score=15.94, zero_share=0.98), "D")
    assert "was 25.00 vs an expected 0.68 (+24.32 vs expected, z = 15.9)." in disc and "%," not in disc
    assert "Average discount_pct is zero in 98% of periods, so it is compared with its average" in disc
    rate = _explain_text(anomaly(metric="rate of returned", measure="returned", agg="mean", unit="fraction",
                                 actual=0.6, expected=0.065, deviation_pct=None, z_score=4.8, zero_share=0.73), "D")
    assert "was 60.0% vs an expected 6.5% (+53.5 pp vs expected, z = 4.8)." in rate  # points, not a relative change
    drop = _explain_text(anomaly(actual=0.0, expected=0.39, deviation_pct=None, z_score=-4.0), "D")
    assert "(-0.39 vs expected, robust z = -4.0)" in drop and "is zero in" not in drop


# --------------------------------------------------------------------------- series that are zero in most periods

def test_percentages_need_a_meaningful_base():
    assert deviation_pct(150.0, 100.0, level=100.0) == pytest.approx(50.0)
    assert deviation_pct(-50.0, -100.0, level=100.0) == pytest.approx(50.0)  # the base is |expected|
    assert deviation_pct(25.0, 0.0255, level=100.0) is None  # expected far below the typical level: +98,000%
    assert deviation_pct(25.0, 0.68, level=0.0) is None  # the series is zero in most periods
    assert deviation_pct(5.0, 0.0, level=10.0) is None


def promo_discounts(n: int = 300, flash: int = 200) -> pd.Series:
    """Average discount per day: zero except three promo days and one flash sale (the shape that once showed
    +98,014% and, after the flash sale leaked into STL, eight ordinary days as drops of -100%)."""
    y = pd.Series(0.0, index=pd.date_range("2025-01-01", periods=n, freq="D"))
    y.iloc[[41, 66, 226]] = [2.5, 1.75, 1.25]
    y.iloc[flash] = 25.0
    return y


def test_a_mostly_zero_series_is_compared_with_its_seasonal_average():
    y = promo_discounts()
    assert is_intermittent(y) and zero_share(y) == pytest.approx(296 / 300)
    exp, z = series_z(y, 7)
    same_weekday = y.iloc[200 % 7::7]
    assert exp.iloc[200] == pytest.approx(same_weekday.mean()) and exp.iloc[1] == 0.0  # a weekday with no promo
    resid = y - exp
    assert z.iloc[200] == pytest.approx(resid.iloc[200] / resid.std(ddof=0))  # a plain z: there is no robust spread
    out = detect_in_series(y, 7)
    assert list(out["period"]) == [y.index[200]]  # the flash sale only: no ordinary zero day is a "drop"
    assert out.iloc[0]["expected"] < 1 and out.iloc[0]["z"] > 10


def test_short_mostly_zero_series_use_their_overall_average():
    y = pd.Series([0.0] * 10 + [4.0, 0.0], index=pd.date_range("2025-01-01", periods=12, freq="D"))
    exp = expected_values(y, 7)  # fewer than two full weeks: no seasonal average
    assert np.allclose(exp, 4.0 / 12)
    assert not is_intermittent(daily()) and expected_values(daily(), 7).std() > 1  # ordinary series keep STL


def test_sparse_counts_rare_rates_and_on_off_series_flag_only_real_events():
    rng = np.random.default_rng(7)
    counts = pd.Series(rng.poisson(0.4, 400).astype(float), index=pd.date_range("2024-01-01", periods=400, freq="D"))
    counts.iloc[250] = 9.0
    out = detect_in_series(counts, 7)
    assert out.iloc[0]["period"] == counts.index[250] and len(out) <= 3
    assert (out["actual"] >= 3).all()  # never a day with 0-2 sales (the STL path flagged zero days as drops)

    days = pd.date_range("2023-01-01", periods=730, freq="D")
    rate = pd.Series([float(np.mean(rng.random(5) < 0.06)) for _ in days], index=days)
    out = detect_in_series(rate, 7, counts=pd.Series(5.0, index=days), rate=True)
    assert len(out) <= 4 and (out["actual"] >= 0.6).all()  # 3+ of 5 records: about 1 day in 500 by chance
    assert out["expected"].between(0.03, 0.1).all()  # the expected rate is the average (6%), never 0%

    weekends = pd.Series(np.where(days.dayofweek >= 5, rng.normal(50, 4, len(days)).round(1), 0.0), index=days)
    wednesday, saturday = pd.Timestamp("2023-04-12"), pd.Timestamp("2024-02-03")
    assert wednesday.dayofweek == 2 and saturday.dayofweek == 5
    weekends[wednesday], weekends[saturday] = 48.0, 0.0
    assert sorted(detect_in_series(weekends, 7)["period"]) == [wednesday, saturday]  # the STL path flagged 47 days


def make_promo_shop() -> pd.DataFrame:
    """12 sales a day for 150 days; discounts only on three promo days and one flash sale (day 100)."""
    rng = np.random.default_rng(3)
    rows = []
    for i, day in enumerate(pd.date_range("2025-01-01", periods=150, freq="D")):
        for _ in range(12):
            units = int(rng.integers(1, 6)) * (2 if day.dayofweek >= 5 else 1)
            price = round(float(rng.choice([80.0, 120.0, 250.0])) * (1 + rng.normal(0, 0.03)), 2)
            disc = 25.0 if i == 100 else float(rng.choice([10.0, 15.0, 20.0])) if i in (20, 55, 130) and rng.random() < 0.3 else 0.0
            rows.append({"sale_date": day.strftime("%Y-%m-%d"), "store": str(rng.choice(["North", "South", "East"])),
                         "units": units, "unit_price": price, "revenue": round(units * price, 2), "discount_pct": disc})
    return pd.DataFrame(rows)


def test_a_mostly_zero_metric_reports_a_verified_difference_not_a_percentage(engine):
    ds = engine.ingest_bytes(make_promo_shop().to_csv(index=False).encode(), "promo_shop.csv")["dataset_id"]
    profile, df, query = engine.profile(ds), engine.dataframe(ds), engine.query_fn(ds, 30)
    facts = FactRegistry()
    rep = run_anomaly_detection(query, df, profile, facts)
    assert "average discount_pct" in rep.metrics_scanned
    disc = [a for a in rep.time_anomalies if a.metric == "average discount_pct"]
    assert disc[0].period[:10] == "2025-04-11" and disc[0].actual == 25.0  # the flash sale is the strongest
    # No zero day is flagged; a promo day may be (2025-05-11, discounts on a third of its sales)
    assert {a.period[:10] for a in disc} <= {"2025-04-11", "2025-05-11"} and all(a.actual > 0 for a in disc)
    # Weekend sales are twice as big and as variable; one spread for every day flagged six ordinary weekends
    assert not [a for a in rep.time_anomalies if a.metric == "total revenue"]
    a = disc[0]
    assert a.deviation_pct is None and a.zero_share > 0.95 and "deviation" not in a.fact_ids
    diff = facts.get(a.fact_ids["difference"])
    assert diff.derived["op"] == "diff" and diff.value == pytest.approx(a.actual - a.expected)
    assert "vs expected, z = " in a.explanation and "is zero in 9" in a.explanation
    summary = verify_facts(facts, df, query, profile)
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]
    assert all(facts.get(i).verified is True for i in a.fact_ids.values())  # expected, z, difference: recomputed

    found = {"anomalies": rep.to_dict(), "facts": facts.to_dict()}
    item = found["anomalies"]["time_anomalies"][[x.metric for x in rep.time_anomalies].index(a.metric)]
    assert _deviation_text(item) == (f" (difference {{{{{diff.id}}}}}; no percentage because the metric is zero in "
                                     "most periods)")
    assert _deviation_text({"fact_ids": {"deviation": "F3"}}) == " (deviation {{F3}})" and _deviation_text({}) == ""
    text = " ".join(c.text for c in build_corpus(found) if "discount_pct" in c.text and "anomaly:" in c.text)
    assert f"(difference {format_value(diff.value)} [{diff.id}], z " in text and "is zero in 9" in text
    assert "deviation n/a" not in text and "robust z" not in text
