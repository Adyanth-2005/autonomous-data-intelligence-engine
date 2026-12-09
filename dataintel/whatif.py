"""What-if analysis: change business variables and predict the impact on a target.

Two engines, chosen automatically:
  * formula - when the target is an exact function of its inputs (found during profiling,
              e.g. revenue = quantity × unit_price × (1 − discount)) the scenario is
              recomputed exactly, and the total is verified independently in DuckDB SQL.
  * model   - otherwise a gradient-boosted driver model (XGBoost on CUDA) learns the target
              from the other columns; five bootstrap models give an uncertainty band.
              Results carry an extrapolation warning and are labelled as associations,
              not proven causes.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings
from .facts import FactRegistry, Filter, MetricSpec, quote_ident, to_jsonable
from .gpu import xgb_device
from .profiling import DatasetProfile, Relationship

log = logging.getLogger(__name__)
AGENT = "what_if"
CAVEAT = ("Model-based scenarios show associations learned from historical data, not proven causal effects; "
          "treat them as estimates.")


@dataclass
class Change:
    column: str
    pct: float


@dataclass
class WhatIfResult:
    target: str
    changes: list[Change]
    method: str
    baseline_total: float
    scenario_total: float
    delta: float
    delta_pct: float
    interval_pct: list[float] | None = None
    elasticity: float | None = None
    model_quality: dict[str, float] | None = None
    sensitivity: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    explanation: str = ""
    caveat: str = ""
    fact_ids: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


def _mask(df: pd.DataFrame, filters: list[Filter] | None) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for f in filters or []:
        m &= f.mask(df)
    return m


def find_formula(profile: DatasetProfile, target: str, changed: list[str]) -> Relationship | None:
    for rel in profile.relationships:
        if rel.target == target and set(changed) <= set(rel.inputs):
            return rel
    return None


def _formula_sql(rel: Relationship, factors: dict[str, float]) -> str:
    def col(c: str) -> str:
        base = f"CAST({quote_ident(c)} AS DOUBLE)"
        return f"({base} * {factors[c]!r})" if c in factors else base

    a = [col(c) for c in rel.inputs]
    if rel.kind == "product":
        expr = f"{a[0]} * {a[1]}"
    elif rel.kind == "sum":
        expr = f"{a[0]} + {a[1]}"
    elif rel.kind == "difference":
        expr = f"{a[0]} - {a[1]}"
    elif rel.kind == "product_discount":
        expr = f"{a[0]} * {a[1]} * (1 - {a[2]})"
    else:
        raise ValueError(f"unsupported relationship {rel.kind}")
    return f"COALESCE({expr}, CAST({quote_ident(rel.target)} AS DOUBLE))"


def simulate_formula(df: pd.DataFrame, profile: DatasetProfile, rel: Relationship, changes: list[Change],
                     filters: list[Filter] | None, facts: FactRegistry) -> WhatIfResult:
    mask = _mask(df, filters)
    base_vals = rel.evaluate(df).fillna(df[rel.target].astype(float))
    mod = df.copy()
    for ch in changes:
        mod[ch.column] = mod[ch.column].astype(float)
        mod.loc[mask, ch.column] = mod.loc[mask, ch.column] * (1 + ch.pct / 100)
    scen_vals = rel.evaluate(mod).fillna(df[rel.target].astype(float))
    base, scen = float(base_vals.sum()), float(scen_vals.sum())
    delta = scen - base
    delta_pct = delta / abs(base) * 100 if base else 0.0
    table = quote_ident(profile.table)
    where = " AND ".join(f.to_sql() for f in filters or []) or "TRUE"
    factors = {c.column: 1 + c.pct / 100 for c in changes}
    base_sql = f"SELECT SUM({_formula_sql(rel, {})}) AS value FROM {table}"
    scen_sql = (f"SELECT SUM(CASE WHEN {where} THEN {_formula_sql(rel, factors)} ELSE {_formula_sql(rel, {})} END) "
                f"AS value FROM {table}")
    label = ", ".join(f"{c.column} {c.pct:+g}%" for c in changes)
    f_base = facts.add(f"whatif_baseline_{rel.target}", base, agent=AGENT, method="pandas", verify_sql=base_sql,
                       sql=base_sql, table=profile.table, description=f"baseline total {rel.target} ({rel.formula})")
    f_scen = facts.add(f"whatif_scenario_{rel.target}", scen, agent=AGENT, method="pandas", verify_sql=scen_sql,
                       sql=scen_sql, table=profile.table, description=f"total {rel.target} if {label}")
    f_pct = facts.add_derived(f"whatif_delta_pct_{rel.target}", "pct_change", [f_base.id, f_scen.id], unit="%",
                              agent=AGENT, description=f"change in {rel.target} if {label}")
    pct_in = changes[0].pct if len(changes) == 1 else None
    res = WhatIfResult(target=rel.target, changes=changes, method="formula", baseline_total=base, scenario_total=scen,
                       delta=delta, delta_pct=delta_pct,
                       elasticity=(delta_pct / pct_in) if pct_in else None,
                       fact_ids={"baseline": f_base.id, "scenario": f_scen.id, "delta_pct": f_pct.id},
                       caveat="Exact: computed from the formula found in the data, holding the other inputs fixed.")
    res.explanation = (f"Using the exact relationship {rel.formula}, changing {label} moves total {rel.target} from "
                       f"{base:,.2f} to {scen:,.2f} ({delta_pct:+.2f}%).")
    return res


def _features(df: pd.DataFrame, profile: DatasetProfile, target: str) -> tuple[pd.DataFrame, list[str]]:
    leak: set[str] = set()
    for rel in profile.relationships:
        cols = {rel.target, *rel.inputs}
        if target in cols:
            leak |= cols - {target}
    numeric = [c for c in profile.measures + profile.flags if c != target and c not in leak]
    dims = [c for c in profile.dimensions if 2 <= (profile.column(c).n_unique if profile.column(c) else 0) <= 30]
    X = pd.DataFrame(index=df.index)
    for c in numeric:
        X[c] = pd.to_numeric(df[c].map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v)
                             if df[c].dtype == object else df[c], errors="coerce").astype(float)
    for c in dims:
        top = df[c].value_counts().index[:30]
        for v in top:
            X[f"{c}={v}"] = (df[c] == v).astype(float)
    if profile.time_column:
        ts = pd.to_datetime(df[profile.time_column], errors="coerce")
        X["_month"] = ts.dt.month.astype(float)
        X["_dayofweek"] = ts.dt.dayofweek.astype(float)
        if profile.time_native_freq == "h":
            X["_hour"] = ts.dt.hour.astype(float)
    return X, numeric


def _fit(X: np.ndarray, y: np.ndarray, device: str, seed: int) -> Any:
    import xgboost as xgb

    model = xgb.XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.06, subsample=0.85,
                             colsample_bytree=0.85, tree_method="hist", device=device, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    if device != "cpu":
        # predict() always receives NumPy arrays in host memory. A CUDA booster would copy them to the GPU through
        # XGBoost's slower DMatrix fallback (and log a device-mismatch warning); predicting on the CPU is as fast.
        model.set_params(device="cpu")
    return model


def _predict(model: Any, X: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.predict(X)


def simulate_model(df: pd.DataFrame, profile: DatasetProfile, target: str, changes: list[Change],
                   filters: list[Filter] | None, settings: Settings, facts: FactRegistry, n_boot: int = 5,
                   sensitivity: bool = True) -> WhatIfResult:
    data = df[df[target].notna()]
    if len(data) > 200_000:
        data = data.sample(200_000, random_state=0)
    X, numeric = _features(data, profile, target)
    missing = [c.column for c in changes if c.column not in X.columns]
    if missing:
        raise ValueError(f"cannot simulate {missing}: not usable as a driver of {target}")
    y = pd.to_numeric(data[target].map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v)
                      if data[target].dtype == object else data[target], errors="coerce").astype(float).to_numpy()
    device = xgb_device(settings, len(X))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    n_test = max(1, int(0.2 * len(X)))
    test, train = idx[:n_test], idx[n_test:]
    Xv = X.to_numpy(dtype=np.float32)
    main = _fit(Xv[train], y[train], device, 0)
    pred_test = _predict(main, Xv[test])
    # R² is measured on the holdout rows kept as evidence (the first 5,000 of a random permutation, so still a random
    # holdout sample): the Validation Agent then recomputes exactly the published value from the evidence.
    n_ev = min(len(test), 5000)
    y_ev, p_ev = y[test][:n_ev], pred_test[:n_ev].astype(float)
    ss_res = float(np.sum((y_ev - p_ev) ** 2))
    ss_tot = float(np.sum((y_ev - y_ev.mean()) ** 2)) or 1.0
    r2 = 1 - ss_res / ss_tot
    mask = _mask(data, filters).to_numpy()
    Xmod = X.copy()
    warns: list[str] = []
    for ch in changes:
        col = X[ch.column]
        new = col.where(~mask, col * (1 + ch.pct / 100))
        lo, hi = np.nanpercentile(col, 0.5), np.nanpercentile(col, 99.5)
        outside = float(((new < lo) | (new > hi)).mean() * 100)
        if outside > 5:
            warns.append(f"{outside:.0f}% of the changed {ch.column} values fall outside the range seen in the data; "
                         "the model is extrapolating")
        Xmod[ch.column] = new
    Xmv = Xmod.to_numpy(dtype=np.float32)
    deltas = []
    base_sum = scen_sum = 0.0
    for b in range(n_boot):
        if b == 0:
            model = main
        else:
            boot = rng.choice(train, len(train), replace=True)
            model = _fit(Xv[boot], y[boot], device, b)
        pb, ps = float(np.sum(_predict(model, Xv))), float(np.sum(_predict(model, Xmv)))
        if b == 0:
            base_sum, scen_sum = pb, ps
        deltas.append((ps - pb) / abs(pb) * 100 if pb else 0.0)
    delta_pct = float(np.median(deltas))
    actual_total = float(pd.to_numeric(df[target], errors="coerce").sum()) if df[target].dtype != object else float(
        y.sum())
    delta_abs = actual_total * delta_pct / 100
    if r2 < 0.3:
        warns.append(f"The driver model explains only {r2:.0%} of the variation in {target} (holdout R²); "
                     "treat this estimate as rough")
    label = ", ".join(f"{c.column} {c.pct:+g}%" for c in changes)
    f_r2 = facts.add(f"whatif_r2_{target}", r2, agent=AGENT, method="model",
                     evidence={"kind": "r2", "actual": y_ev.tolist(), "pred": p_ev.tolist()},
                     description=f"holdout R² of the driver model for {target}")
    f_pct = facts.add(f"whatif_delta_pct_{target}", delta_pct, unit="%", agent=AGENT, method="model",
                      evidence={"kind": "median", "values": deltas},
                      description=f"estimated change in {target} if {label}")
    res = WhatIfResult(target=target, changes=changes, method="model", baseline_total=actual_total,
                       scenario_total=actual_total + delta_abs, delta=delta_abs, delta_pct=delta_pct,
                       interval_pct=[float(np.percentile(deltas, 10)), float(np.percentile(deltas, 90))],
                       elasticity=(delta_pct / changes[0].pct) if len(changes) == 1 and changes[0].pct else None,
                       model_quality={"holdout_r2": r2, "train_rows": float(len(train)), "features": float(X.shape[1])},
                       warnings=warns, caveat=CAVEAT, fact_ids={"r2": f_r2.id, "delta_pct": f_pct.id})
    if sensitivity:
        imp = pd.Series(main.feature_importances_, index=X.columns)
        drivers = [c for c in imp.sort_values(ascending=False).index if c in numeric][:6]
        pb = float(np.sum(_predict(main, Xv)))
        for c in drivers:
            row = {"column": c}
            for sign in (+10, -10):
                Xs = X.copy()
                Xs[c] = Xs[c] * (1 + sign / 100)
                ps = float(np.sum(_predict(main, Xs.to_numpy(dtype=np.float32))))
                row["plus_10_pct" if sign > 0 else "minus_10_pct"] = (ps - pb) / abs(pb) * 100 if pb else 0.0
            row["importance"] = float(imp[c])
            res.sensitivity.append(row)
    lo, hi = res.interval_pct or [delta_pct, delta_pct]
    res.explanation = (f"A driver model (holdout R² {r2:.2f}) estimates that {label} changes total {target} by "
                       f"{delta_pct:+.2f}% (80% band {lo:+.2f}% to {hi:+.2f}%).")
    return res


def simulate(df: pd.DataFrame, profile: DatasetProfile, changes: list[Change], settings: Settings,
             target: str | None = None, filters: list[Filter] | None = None, facts: FactRegistry | None = None,
             n_boot: int = 5) -> WhatIfResult:
    facts = facts if facts is not None else FactRegistry()
    target = target or profile.primary_measure
    if not target:
        raise ValueError("no numeric target to simulate")
    cols = set(df.columns)
    for ch in changes:
        if ch.column not in cols:
            raise ValueError(f"unknown column {ch.column!r}")
        if ch.column == target:
            raise ValueError("change a driver, not the target itself")
        if abs(ch.pct) > 500:
            raise ValueError("changes beyond ±500% are not supported")
    rel = find_formula(profile, target, [c.column for c in changes])
    if rel is not None:
        return simulate_formula(df, profile, rel, changes, filters, facts)
    return simulate_model(df, profile, target, changes, filters, settings, facts, n_boot=n_boot)


def default_scenarios(profile: DatasetProfile) -> list[tuple[str, list[Change]]]:
    """Scenarios the What-if agent runs on its own when nobody specifies one."""
    target = profile.primary_measure
    if not target:
        return []
    out: list[tuple[str, list[Change]]] = []
    for rel in profile.relationships:
        if rel.target == target:
            for c in rel.inputs[:2]:
                out.append((target, [Change(c, 10.0)]))
    if not out:
        candidates = [c for c in profile.measures if c != target][:2]
        out += [(target, [Change(c, 10.0)]) for c in candidates]
    return out[:3]
