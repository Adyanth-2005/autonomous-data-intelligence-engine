"""The XAI model behind the anomalies: contrastive TreeSHAP for periods, exact Shapley values for records.

A synthetic shop with planted causes, one per day: a count spike carried by one region, a fraud-rate spike in one
channel, one huge order, a broad-based rise in order value and a region that drops out. Every stated number must be a
verified fact.
"""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from dataintel.anomaly import detect_in_series, detect_rows, expected_values, run_anomaly_detection
from dataintel.anomaly_xai import (comparable_periods, critical_z, explain_period, explain_rows, mass_weights,
                                   period_test, sentence, stated_features, unnamed_driver, weighted_auc)
from dataintel.facts import FactRegistry, to_jsonable
from dataintel.rag.corpus import build_corpus
from dataintel.timeseries import build_series
from dataintel.validation import verify_facts

SEG_DAY, FRAUD_DAY, BIG_DAY, BROAD_DAY, DROP_DAY = "2024-03-04", "2024-03-20", "2024-04-09", "2024-04-25", "2024-05-08"
REGIONS, CHANNELS = ["North", "South", "East", "West"], ["Online", "Store", "Phone"]


def make_shop(seed: int = 0, days: int = 140, per_day: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    def add(day: pd.Timestamp, region: str, scale: float = 1.0) -> None:
        channel = str(rng.choice(CHANNELS))
        fraud_p = 0.6 if str(day.date()) == FRAUD_DAY and channel == "Online" else 0.01
        ts = day.to_pydatetime() + timedelta(minutes=int(rng.integers(8 * 60, 22 * 60)))
        rows.append({"order_id": f"O{len(rows) + 1:07d}", "ts": ts.strftime("%Y-%m-%d %H:%M:%S"), "region": region,
                     "channel": channel, "amount": round(float(rng.lognormal(3.6, 0.5)) * scale, 2),
                     "items": int(rng.integers(1, 6)), "is_fraud": int(rng.random() < fraud_p)})

    for day in pd.date_range("2024-01-01", periods=days, freq="D"):
        d = str(day.date())
        for _ in range(int(rng.poisson(per_day))):
            region = str(rng.choice(REGIONS))
            if d == DROP_DAY and region == "East":
                continue
            add(day, region, 3.0 if d == BROAD_DAY else 1.0)
        if d == SEG_DAY:
            for _ in range(150):
                add(day, "West")
        if d == BIG_DAY:
            add(day, str(rng.choice(REGIONS)), 600.0)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def shop(engine):
    ds = engine.ingest_bytes(make_shop().to_csv(index=False).encode(), "xai_shop.csv")["dataset_id"]
    return engine.profile(ds), engine.dataframe(ds), engine.query_fn(ds, 60)


def explain(shop, day: str, measure: str | None, agg: str, direction: str = "spike", **kw) -> dict:
    profile, _, query = shop
    series = build_series(query, profile, measure, agg)
    flagged = {pd.Timestamp(d) for d in (SEG_DAY, FRAUD_DAY, BIG_DAY, BROAD_DAY, DROP_DAY)}
    t = pd.Timestamp(day)
    expected = float(expected_values(series.values, series.season_length).loc[t])
    x = explain_period(query, profile, measure, agg, direction, t, series.values.index, series.season_length, flagged,
                       float(series.values.loc[t]), expected, **kw)
    assert x is not None and not x.get("skipped"), x
    return x


def named(x: dict) -> list[tuple[str, object]]:
    return [(f["column"], f.get("value", f.get("direction"))) for f in stated_features(x)]


# --------------------------------------------------------------------------- periods

def test_a_count_spike_carried_by_one_region_names_that_region(shop):
    x = explain(shop, SEG_DAY, None, "count")
    assert x["clear"] and named(x)[0] == ("region", "West")
    f = stated_features(x)[0]
    assert f["period_pct"] > 60 and f["base_pct"] < 35 and f["share_pct"] >= 5
    assert x["auc"] > 0.6 and x["shap_additivity_error"] < 1e-3 and x["base"]["mode"] == "same_season"
    assert "region = West" in x["sentence"] and "SHAP" in x["sentence"]


def test_a_fraud_spike_in_one_channel_compares_the_cases_and_names_the_channel(shop):
    x = explain(shop, FRAUD_DAY, "is_fraud", "mean")
    assert x["mass"] == "cases" and x["mass_label"] == "is_fraud cases"
    assert x["base"]["mode"] == "all_unflagged"  # a few cases a day: every ordinary day is compared
    assert x["clear"] and named(x)[0] == ("channel", "Online")
    assert stated_features(x)[0]["period_pct"] > 80


def test_one_huge_order_is_named_as_that_record_not_as_its_region(shop):
    x = explain(shop, BIG_DAY, "amount", "sum")
    r = x["record"]
    assert r is not None and r["share_pct"] > 90 and r["agg"] == "max" and r["value"] > 5000
    # the record's own region, channel and hour carry more of the total only because of it
    assert not x["clear"] and all(f.get("echo_of") == "record" for f in x["features"] if f["significant"])
    assert "a single record" in x["sentence"] and "no pattern" in x["sentence"]


def test_a_broad_based_rise_names_no_segment(shop):
    x = explain(shop, BROAD_DAY, "amount", "sum")
    assert not x["clear"] and x["record"] is None and not stated_features(x)
    assert "across the board" in x["sentence"]


def test_a_region_that_drops_out_is_named_for_a_dip(shop):
    x = explain(shop, DROP_DAY, None, "count", "drop")
    assert x["clear"] and named(x)[0] == ("region", "East")
    assert stated_features(x)[0]["period_pct"] == 0.0


def test_the_rule_based_largest_contributor_faces_the_same_test(shop):
    # every region tripled: the rules still rank one region first, the data shows it is an ordinary share
    x = explain(shop, BROAD_DAY, "amount", "sum", driver=("region", "North"))
    d = unnamed_driver(x)
    assert d is not None and d["value"] == "North" and not d["significant"] and abs(d["period_pct"] - d["base_pct"]) < 10
    assert not x["clear"] and "The largest contributor above, region = North, made up" in x["sentence"]
    # a contributor the data backs is named like any column the model picked, with no note
    y = explain(shop, SEG_DAY, None, "count", driver=("region", "West"))
    assert named(y)[0] == ("region", "West") and unnamed_driver(y) is None and "largest contributor" not in y["sentence"]
    assert sum(f["column"] == "region" for f in y["features"]) == 1  # tested once, flagged as the rules' pick
    assert next(f for f in y["features"] if f["column"] == "region").get("from_driver")


def test_the_whole_run_registers_facts_that_verify(shop):
    profile, df, query = shop
    facts = FactRegistry()
    rep = run_anomaly_detection(query, df, profile, facts)
    days = {a.period[:10]: a for a in rep.time_anomalies}
    assert {SEG_DAY, FRAUD_DAY, BIG_DAY, BROAD_DAY} <= set(days), sorted(days)
    summary = verify_facts(facts, df, query, profile)
    assert summary.failed == 0, [(c.name, c.value, c.recomputed, c.note) for c in summary.failures]
    explained = [a for a in rep.time_anomalies if a.xai and not a.xai.get("skipped")]
    assert explained and all("_eval" not in a.xai for a in explained)
    for a in explained:
        ids = a.xai["fact_ids"]
        assert "auc" in ids and all(facts.get(i).verified is True for i in ids.values()), (a.period, ids)
        assert facts.get(ids["auc"]).value == pytest.approx(a.xai["auc"])
    seg = days[SEG_DAY].xai
    assert {"share_0", "period_0", "base_0"} <= set(seg["fact_ids"])
    big = [a for a in rep.time_anomalies if a.period.startswith(BIG_DAY) and a.measure == "amount"][0].xai
    assert {"record", "typical", "record_share"} <= set(big["fact_ids"])
    broad = [a for a in rep.time_anomalies if a.period.startswith(BROAD_DAY) and a.measure == "amount"][0].xai
    assert unnamed_driver(broad) is not None and {"driver_period", "driver_base"} <= set(broad["fact_ids"])
    # the report stores as JSON, and the search text cites every number the explanation states
    found = to_jsonable({"anomalies": rep.to_dict(), "facts": facts.to_dict()})
    json.dumps(found)
    text = " ".join(c.text for c in build_corpus(found) if c.kind == "anomaly")
    assert "XAI model: what sets this period's records apart" in text and "region = West" in text
    assert f"[{seg['fact_ids']['period_0']}]" in text and f"[{seg['fact_ids']['auc']}]" in text
    assert "The largest contributor above" in text and f"[{broad['fact_ids']['driver_base']}]" in text
    assert "(XAI: " in text and "exact Shapley values" in text


def test_xai_can_be_switched_off(shop):
    profile, df, query = shop
    rep = run_anomaly_detection(query, df, profile, FactRegistry(), xai=False)
    assert rep.time_anomalies and all(a.xai is None for a in rep.time_anomalies)
    assert rep.row_xai is None and all(r.xai == [] for r in rep.row_anomalies)


# --------------------------------------------------------------------------- records

def test_row_shapley_values_add_up_and_split_redundant_measures_evenly():
    from sklearn.ensemble import IsolationForest

    rng = np.random.default_rng(0)
    Z = pd.DataFrame(rng.normal(size=(300, 3)), columns=["amount", "net_amount", "age"])
    Z.iloc[0] = [25.0, 25.0, 0.0]  # extreme in two measures that move together
    model = IsolationForest(n_estimators=100, random_state=0).fit(Z.values)
    iso, maxz = -model.score_samples(Z.values), Z.abs().max(axis=1).to_numpy()
    out = explain_rows(model, Z, iso, maxz, np.array([0, 1]))
    assert out["efficiency_gap"] < 1e-9 and out["n_features"] == 3
    shares = {f["feature"]: f["share_pct"] for f in out["per_row"][0]}
    assert set(shares) == {"amount", "net_amount"} and abs(shares["amount"] - shares["net_amount"]) < 15
    assert explain_rows(model, Z.iloc[:, :1], iso, maxz, np.array([0])) is None  # one measure: nothing to split


def test_detect_rows_explains_each_record_and_caps_extreme_deviations(df, profile):
    info: dict = {}
    rows = detect_rows(df, profile, info=info)
    assert rows and info["method"] == "exact Shapley values of the outlier score" and info["efficiency_gap"] < 1e-9
    assert all(isinstance(r.xai, list) for r in rows) and any(r.xai for r in rows)
    assert all(0 < f["share_pct"] <= 100 for r in rows for f in r.xai)
    big = df.copy()
    big.loc[big.index[0], profile.primary_measure] = 1e9
    hit = [r for r in detect_rows(big, profile) if r.row == int(big.index[0])]
    assert hit and "is more than 50 robust SDs above" in "; ".join(hit[0].reasons)  # z is capped at 50
    assert hit[0].xai[0]["feature"] == profile.primary_measure and hit[0].xai[0]["share_pct"] > 50


# --------------------------------------------------------------------------- building blocks

def test_weighted_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y * 0.8, 1)  # rounded: plenty of ties
    w = rng.uniform(0.1, 5, 500)
    assert weighted_auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)


def test_comparable_periods_use_the_same_season_position_and_skip_flags():
    idx = pd.date_range("2024-01-01", periods=200, freq="D")
    got = comparable_periods(idx, idx[150], 7, {idx[143]})
    assert len(got) == 12 and idx[143] not in got and all((idx[150] - g).days % 7 == 0 for g in got)
    assert got[0] == idx[136]  # most recent first
    early = comparable_periods(idx, idx[8], 7, set())
    assert idx[1] in early and idx[15] in early  # too few earlier ones: later ones join


def test_mass_weights_follow_the_metric():
    x = np.array([0.0, 1.0, 1.0, 5.0, np.nan])
    assert list(mass_weights(x, "records", "spike", None, 5)) == [1.0] * 5
    assert list(mass_weights(x, "value", "spike", None, 5)) == [0, 1, 1, 5, 0]
    assert list(mass_weights(x, "cases", "spike", None, 5)) == [0, 1, 1, 0, 0]
    assert list(mass_weights(x, "cases", "drop", None, 5)) == [1, 0, 0, 0, 0]
    assert list(mass_weights(x, "excess", "spike", 1.0, 5)) == [0, 0, 0, 4, 0]
    assert list(mass_weights(x, "excess", "drop", 1.0, 5)) == [1, 0, 0, 0, 0]


def _periods(shares: list[float], n: int = 300, seed: int = 0, fixed: bool = False):
    """Records of several periods with a yes/no column at the given share per period (the last one is tested)."""
    rng = np.random.default_rng(seed)
    hit, codes = [], []
    for k, p in enumerate(shares):
        h = (np.arange(n) < round(p * n)) if fixed else (rng.random(n) < p)
        hit.append(h)
        codes.append(np.full(n, k))
    hit, codes = np.concatenate(hit), np.concatenate(codes)
    side1 = codes == len(shares) - 1
    return np.ones(len(hit)), codes, side1, ~side1, hit


def test_the_period_test_allows_for_drift_between_ordinary_periods():
    rng = np.random.default_rng(3)
    drifting = list(np.clip(rng.normal(0.3, 0.08, 12), 0.05, 0.9)) + [0.45]
    z, effect = period_test(*_periods(drifting)[:4], hit=_periods(drifting)[4])
    assert abs(z) < critical_z(20) and effect > 0.1  # a big gap, but ordinary days differ that much too
    steady = [0.3] * 12 + [0.45]
    z, _ = period_test(*_periods(steady)[:4], hit=_periods(steady)[4])
    assert z > critical_z(20)
    fixed = [0.25] * 12 + [0.3]  # 5 points: random records would hide it, a fixed mix does not
    w, codes, s1, s0, hit = _periods(fixed, fixed=True)
    assert period_test(w, codes, s1, s0, hit=hit)[0] > critical_z(20)


def test_the_threshold_grows_with_the_number_of_inputs_searched():
    assert critical_z(1) == pytest.approx(1.95996, abs=1e-4)
    assert critical_z(50) == pytest.approx(3.2905, abs=1e-3) and critical_z(50) < critical_z(200)


# --------------------------------------------------------------------------- the explanation in words

def xai(**kw) -> dict:
    seg = {"column": "carrier", "label": "carrier", "kind": "category", "value": "FastFreight",
           "value_label": "FastFreight", "period_pct": 61.0, "base_pct": 24.5, "share_pct": 38.0, "z": 5.2,
           "significant": True, "stated": True}
    num = {"column": "delivery_days", "label": "delivery_days", "kind": "numeric", "period_avg": 6.1, "base_avg": 3.2,
           "share_pct": 21.0, "flag": False, "direction": "higher", "z": 4.1, "significant": True, "stated": True}
    base = dict(clear=True, auc=0.83, base_name="the 12 comparable days", mass_label="records without on_time",
                measure="on_time", freq="D", features=[seg, num], record=None, z_crit=3.05,
                fact_ids={"auc": "F1", "share_0": "F2", "period_0": "F3", "base_0": "F4", "period_1": "F5",
                          "base_1": "F6"})
    return {**base, **kw}


def test_the_sentence_leads_with_the_segment_and_cites_its_facts():
    x = xai()
    text = sentence(x)
    assert text.startswith("XAI model: what sets this period's records without on_time apart from the 12 comparable "
                           "days is carrier = FastFreight: it made up 61% of")
    assert "These records also had higher delivery_days (6.10 vs 3.20 on average)." in text and "AUC 0.83" in text
    cited = sentence(x, cite=lambda fid: f"<{fid}>")
    assert all(f"<F{i}>" in cited for i in range(1, 7))


def test_the_sentence_for_numbers_only_a_lone_record_and_nothing_clear():
    num = xai()["features"][1]
    assert "no segment sets this period's" in sentence(xai(features=[num]))
    rec = {"value": 323744.27, "typical": 1272.86, "share_pct": 101.07, "context": {"channel": "Online"}}
    lone = sentence(xai(clear=False, features=[], record=rec, measure="net_amount", auc=0.47))
    assert ("the change comes from a single record (channel = Online) with net_amount = 323,744, where a typical "
            "record has 1,273") in lone
    assert "covers 101% of the change" in lone
    drift = {**num, "stated": False, "significant": False, "z": 1.2, "label": "temperature_c"}
    broad = sentence(xai(clear=False, features=[drift], auc=0.92))
    assert "across the board" in broad and "mostly by temperature_c, but temperature_c varies as much" in broad
    weak = sentence(xai(auc=0.47))
    assert "tells the period apart only weakly" in weak


def test_the_sentence_says_when_the_rules_largest_contributor_is_ordinary():
    drv = {"column": "account_type", "label": "account_type", "kind": "category", "value": "Credit",
           "value_label": "Credit", "period_pct": 53.0, "base_pct": 50.2, "share_pct": 2.0, "z": 0.8,
           "significant": False, "stated": False, "from_driver": True}
    x = xai(clear=False, features=[drv], auc=0.5, mass_label="records",
            fact_ids={"auc": "F1", "driver_period": "F7", "driver_base": "F8"})
    assert ("across the board, not in one kind of record. The largest contributor above, account_type = Credit, made "
            "up 53% of the records vs 50% in the 12 comparable days: within the usual variation.") in sentence(x)
    cited = sentence(x, cite=lambda fid: f"<{fid}>")
    assert "made up <F7> of the records vs <F8> in" in cited and "<F1>" in cited
    small = sentence(xai(clear=False, features=[{**drv, "z": 4.0}], auc=0.5))
    assert "a difference too small to matter" in small
    rec = {"value": 5000.0, "typical": 40.0, "share_pct": 95.0, "context": {}}
    assert unnamed_driver(xai(clear=False, features=[drv], record=rec)) is None  # the record says it all
    assert unnamed_driver(xai(features=[{**drv, "significant": True, "stated": True}])) is None


def test_the_ui_block_dims_what_the_data_does_not_back():
    from ui import look

    x = xai(attribution={"carrier": 3.0, "delivery_days": 2.0, "temperature_c": 5.0}, sentence="XAI model: test <b>")
    x["features"].append({"column": "temperature_c", "label": "temperature_c", "kind": "numeric", "period_avg": 30.0,
                          "base_avg": 20.0, "direction": "higher", "z": 1.0, "significant": False, "stated": False})
    html = look.xai_block(x)
    assert html.count('class="lx-mrow"') == 2 and html.count('class="lx-mrow dim"') == 1
    assert "clear pattern · AUC 0.83" in html and "&lt;b&gt;" in html and "<b>" not in html.split("</p>")[0]
    assert "varies as much from one ordinary day" in html
    assert "skipped" in look.xai_block({"skipped": "too few records"}) and look.xai_block(None) == ""
    assert look.row_xai({"xai": [{"feature": "net_amount", "share_pct": 51.2}]}) == "Net amount 51%"
