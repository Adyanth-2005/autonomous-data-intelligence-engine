"""Business intelligence: KPI recommendation and computation.

KPIs come from two sources:
  * rules driven by the column roles found in profiling (totals, averages, rates of
    yes/no columns, per-customer values, growth, concentration), and
  * the local LLM, which proposes domain KPIs as structured formulas.
Every LLM proposal is validated against the real schema and values before it is
computed; proposals that reference columns or categories that do not exist are
rejected and counted.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .facts import AGGS, FactRegistry, Filter, MetricSpec, to_jsonable
from .llm import LLM
from .profiling import DatasetProfile

log = logging.getLogger(__name__)
AGENT = "business_intelligence"
Query = Callable[[str], pd.DataFrame]


@dataclass
class KPISpec:
    name: str
    description: str
    kind: str  # value | ratio | rate | share | growth
    numerator: MetricSpec
    denominator: MetricSpec | None = None
    unit: str | None = None
    rationale: str = ""
    source: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "kind": self.kind,
                "numerator": self.numerator.to_dict(),
                "denominator": self.denominator.to_dict() if self.denominator else None, "unit": self.unit,
                "rationale": self.rationale, "source": self.source}


@dataclass
class KPIResult:
    spec: KPISpec
    value: Any
    fact_id: str
    display: str = ""


@dataclass
class Segment:
    dimension: str
    value: Any
    amount: float
    share_pct: float
    fact_id: str
    share_fact_id: str


@dataclass
class BIReport:
    kpis: list[KPIResult]
    segments: dict[str, list[Segment]]
    period_comparisons: list[dict[str, Any]]
    rejected_llm_kpis: list[dict[str, Any]] = field(default_factory=list)
    llm_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "kpis": [{"spec": k.spec.to_dict(), "value": k.value, "display": k.display, "fact_id": k.fact_id}
                     for k in self.kpis],
            "segments": {d: [asdict(s) for s in segs] for d, segs in self.segments.items()},
            "period_comparisons": self.period_comparisons,
            "rejected_llm_kpis": self.rejected_llm_kpis,
            "llm_used": self.llm_used,
        })


# --------------------------------------------------------------------------- rule-based KPIs

def rule_based_kpis(profile: DatasetProfile) -> list[KPISpec]:
    out: list[KPISpec] = []
    pm = profile.primary_measure
    unit = "currency" if pm and (profile.column(pm) and profile.column(pm).semantic_type == "currency") else None
    out.append(KPISpec("Records", "number of records", "value", MetricSpec("count"), unit="rows"))
    if pm:
        out.append(KPISpec(f"Total {pm}", f"sum of {pm}", "value", MetricSpec("sum", pm), unit=unit))
        out.append(KPISpec(f"Average {pm} per record", f"mean of {pm}", "value", MetricSpec("mean", pm), unit=unit))
    for ident in profile.identifiers:
        c = profile.column(ident)
        if c and 0.0005 < c.unique_ratio < 0.9 and not c.pii:
            out.append(KPISpec(f"Distinct {ident}", f"number of distinct {ident}", "value",
                               MetricSpec("count_distinct", ident), unit="count"))
            if pm:
                out.append(KPISpec(f"{pm} per {ident}", f"total {pm} divided by distinct {ident}", "ratio",
                                   MetricSpec("sum", pm), MetricSpec("count_distinct", ident), unit=unit))
            break
    for flag in profile.flags[:4]:
        out.append(KPISpec(f"{flag} rate", f"share of records where {flag} is true", "rate",
                           MetricSpec("sum", flag), MetricSpec("count", flag), unit="%"))
    for rel in profile.relationships:
        if rel.kind == "product_discount":
            d = rel.inputs[2]
            out.append(KPISpec(f"Average {d}", f"mean of {d}", "value", MetricSpec("mean", d)))
        if rel.kind == "difference" and rel.target == pm:
            out.append(KPISpec(f"{rel.inputs[1]} as share of {rel.inputs[0]}",
                               f"sum of {rel.inputs[1]} divided by sum of {rel.inputs[0]}", "share",
                               MetricSpec("sum", rel.inputs[1]), MetricSpec("sum", rel.inputs[0]), unit="%"))
    seen, unique = set(), []
    for k in out:
        if k.name not in seen:
            seen.add(k.name)
            unique.append(k)
    return unique


# --------------------------------------------------------------------------- LLM-proposed KPIs

KPI_SCHEMA = {
    "type": "object",
    "properties": {
        "kpis": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "why": {"type": "string"},
                    "kind": {"type": "string", "enum": ["value", "ratio", "rate", "share"]},
                    "numerator_agg": {"type": "string", "enum": list(AGGS)},
                    "numerator_column": {"type": "string"},
                    "filter_column": {"type": "string"},
                    "filter_value": {"type": "string"},
                    "denominator_agg": {"type": "string", "enum": list(AGGS) + ["none"]},
                    "denominator_column": {"type": "string"},
                },
                "required": ["name", "description", "why", "kind", "numerator_agg", "numerator_column",
                             "filter_column", "filter_value", "denominator_agg", "denominator_column"],
            },
        }
    },
    "required": ["kpis"],
}


def _coerce_filter_value(df: pd.DataFrame, column: str, value: str) -> tuple[Any, bool]:
    s = df[column]
    if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.BooleanDtype):
        v = value.strip().lower() in ("true", "1", "yes", "y")
        return v, True
    if pd.api.types.is_numeric_dtype(s):
        try:
            return float(value), True
        except ValueError:
            return None, False
    if pd.api.types.is_datetime64_any_dtype(s):
        try:
            return pd.Timestamp(value), True
        except Exception:
            return None, False
    present = set(map(str, s.dropna().unique()[:5000]))
    if value in present:
        return value, True
    lowered = {p.lower(): p for p in present}
    if value.lower() in lowered:
        return lowered[value.lower()], True
    return None, False


def validate_llm_kpi(item: dict[str, Any], df: pd.DataFrame, profile: DatasetProfile) -> tuple[KPISpec | None, str]:
    cols = set(df.columns)
    numeric_ok = set(profile.measures) | set(profile.flags)

    def metric(agg: str, column: str) -> tuple[MetricSpec | None, str]:
        column = (column or "").strip()
        if agg not in AGGS:
            return None, f"unknown aggregation {agg}"
        if agg == "count" and column in ("", "*", "none", "null"):
            return MetricSpec("count"), ""
        if column not in cols:
            return None, f"column {column!r} does not exist"
        if agg in ("sum", "mean", "median") and column not in numeric_ok:
            return None, f"cannot {agg} non-numeric column {column!r}"
        return MetricSpec(agg, column), ""

    num, err = metric(item.get("numerator_agg", ""), item.get("numerator_column", ""))
    if num is None:
        return None, err
    fcol = (item.get("filter_column") or "").strip()
    fval = (item.get("filter_value") or "").strip()
    if fcol and fcol.lower() not in ("none", "null", "") and fval:
        if fcol not in cols:
            return None, f"filter column {fcol!r} does not exist"
        value, ok = _coerce_filter_value(df, fcol, fval)
        if not ok:
            return None, f"value {fval!r} does not occur in {fcol!r}"
        num.filters.append(Filter(fcol, "=", value))
    den = None
    kind = item.get("kind", "value")
    if item.get("denominator_agg") not in (None, "", "none") and kind != "value":
        den, err = metric(item["denominator_agg"], item.get("denominator_column", ""))
        if den is None:
            return None, "denominator: " + err
    if kind in ("ratio", "rate", "share") and den is None:
        kind = "value"  # the model mislabelled a plain aggregate; it is still a valid KPI
    unit = "%" if kind in ("rate", "share") else None
    if kind == "value" and num.agg == "mean" and num.column in profile.flags:
        unit = "fraction"  # the average of a yes/no flag is a rate: show 0.0044 as 0.44%
    spec = KPISpec(name=str(item.get("name", "KPI"))[:80], description=str(item.get("description", ""))[:200],
                   kind=kind, numerator=num, denominator=den, unit=unit, rationale=str(item.get("why", ""))[:300],
                   source="llm")
    return spec, ""


async def propose_llm_kpis(llm: LLM, df: pd.DataFrame, profile: DatasetProfile, n: int = 6
                           ) -> tuple[list[KPISpec], list[dict[str, Any]]]:
    system = ("You are a senior business analyst. Propose KPIs for the dataset described by the user. "
              "Use ONLY the exact column names listed. Each KPI must be computable as an aggregate "
              "(sum, mean, count, count_distinct, min, max, median) of one column, optionally filtered by "
              "one column = one value that appears in the samples, optionally divided by a second aggregate. "
              "Use filter_column '' and denominator_agg 'none' when not needed. Do not invent columns or values.")
    user = (f"Business domain (best guess): {profile.domain}.\n{profile.summary_text()}\n\n"
            f"Propose the {n} KPIs a manager in this domain would track first.")
    data = await llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}], KPI_SCHEMA)
    accepted, rejected = [], []
    for item in (data.get("kpis") or [])[: n + 2]:
        spec, reason = validate_llm_kpi(item, df, profile)
        if spec is None:
            rejected.append({"kpi": item.get("name"), "reason": reason})
        else:
            accepted.append(spec)
    return accepted, rejected


# --------------------------------------------------------------------------- computation

def compute_kpi(spec: KPISpec, query: Query, profile: DatasetProfile, facts: FactRegistry) -> KPIResult:
    table = profile.table

    def run(m: MetricSpec, label: str) -> Any:
        value = query(m.to_sql(table)).iloc[0, 0]
        value = None if pd.isna(value) else (value.item() if hasattr(value, "item") else value)
        return facts.add(label, value, agent=AGENT, method="duckdb", spec=m, table=table, sql=m.to_sql(table),
                         unit=spec.unit if spec.kind == "value" else None,
                         description=label)

    if spec.kind == "value":
        f = run(spec.numerator, spec.name)
        f.description = spec.description or spec.name
        return KPIResult(spec, f.value, f.id)
    num = run(spec.numerator, f"{spec.name} (numerator: {spec.numerator.agg} {spec.numerator.column or 'rows'})")
    den = run(spec.denominator, f"{spec.name} (denominator: {spec.denominator.agg} "  # type: ignore[union-attr]
                                f"{spec.denominator.column or 'rows'})")  # type: ignore[union-attr]
    op = "ratio" if spec.kind == "ratio" else "share"
    f = facts.add_derived(spec.name, op, [num.id, den.id], unit=spec.unit, agent=AGENT,
                          description=spec.description or spec.name)
    return KPIResult(spec, f.value, f.id)


def segment_breakdown(query: Query, profile: DatasetProfile, facts: FactRegistry, max_dims: int = 3,
                      top: int = 5) -> dict[str, list[Segment]]:
    pm = profile.primary_measure
    out: dict[str, list[Segment]] = {}
    dims = [d for d in profile.dimensions if 2 <= (profile.column(d).n_unique if profile.column(d) else 0) <= 50]
    total_spec = MetricSpec("sum", pm) if pm else MetricSpec("count")
    total_val = query(total_spec.to_sql(profile.table)).iloc[0, 0]
    total = facts.add(f"total_{pm or 'records'}_for_shares", None if pd.isna(total_val) else float(total_val),
                      agent=AGENT, method="duckdb", spec=total_spec, table=profile.table,
                      sql=total_spec.to_sql(profile.table), description=f"total {pm or 'records'}")
    from .facts import quote_ident

    for dim in dims[:max_dims]:
        val = f"SUM(CAST({quote_ident(pm)} AS DOUBLE))" if pm else "COUNT(*)"
        sql = (f"SELECT {quote_ident(dim)} AS seg, {val} AS v FROM {quote_ident(profile.table)} "
               f"WHERE {quote_ident(dim)} IS NOT NULL GROUP BY 1 ORDER BY v DESC LIMIT {top}")
        df = query(sql)
        segs = []
        for _, r in df.iterrows():
            spec = MetricSpec("sum", pm, [Filter(dim, "=", r["seg"])]) if pm else MetricSpec(
                "count", None, [Filter(dim, "=", r["seg"])])
            f = facts.add(f"{pm or 'records'} for {dim}={r['seg']}", float(r["v"]), agent=AGENT, method="duckdb",
                          spec=spec, table=profile.table, sql=spec.to_sql(profile.table),
                          description=f"total {pm or 'records'} where {dim} = {r['seg']}")
            fs = facts.add_derived(f"share of {pm or 'records'} for {dim}={r['seg']}", "share", [f.id, total.id],
                                   unit="%", agent=AGENT,
                                   description=f"share of total {pm or 'records'} from {dim} = {r['seg']}")
            segs.append(Segment(dim, r["seg"], float(r["v"]), float(fs.value or 0), f.id, fs.id))
        if segs:
            out[dim] = segs
    return out


def period_comparisons(query: Query, profile: DatasetProfile, facts: FactRegistry) -> list[dict[str, Any]]:
    """Last complete month vs the month before, and vs the same month a year earlier."""
    pm = profile.primary_measure
    if not profile.time_column or not profile.time_end or not profile.time_start:
        return []
    end = pd.Timestamp(profile.time_end)
    start = pd.Timestamp(profile.time_start)
    last_month_start = end.to_period("M").start_time
    if end < (last_month_start + pd.offsets.MonthEnd(0)).normalize():
        last_month_start = (last_month_start - pd.offsets.MonthBegin(1))
    if last_month_start <= start:
        return []
    tc = profile.time_column
    agg = MetricSpec("sum", pm) if pm else MetricSpec("count")

    def window(s: pd.Timestamp) -> MetricSpec:
        e = s + pd.offsets.MonthBegin(1)
        return MetricSpec(agg.agg, agg.column, [Filter(tc, ">=", s), Filter(tc, "<", e)])

    out = []
    comparisons = [("month over month", last_month_start - pd.offsets.MonthBegin(1)),
                   ("year over year", last_month_start - pd.DateOffset(years=1))]
    cur_spec = window(last_month_start)
    cur_val = query(cur_spec.to_sql(profile.table)).iloc[0, 0]
    label = f"{'total ' + pm if pm else 'records'} in {last_month_start:%Y-%m}"
    f_cur = facts.add(label, None if pd.isna(cur_val) else float(cur_val), agent=AGENT, method="duckdb",
                      spec=cur_spec, table=profile.table, sql=cur_spec.to_sql(profile.table), description=label)
    for name, prev_start in comparisons:
        if prev_start < start.to_period("M").start_time:
            continue
        prev_spec = window(prev_start)
        prev_val = query(prev_spec.to_sql(profile.table)).iloc[0, 0]
        plabel = f"{'total ' + pm if pm else 'records'} in {prev_start:%Y-%m}"
        f_prev = facts.add(plabel, None if pd.isna(prev_val) else float(prev_val), agent=AGENT, method="duckdb",
                           spec=prev_spec, table=profile.table, sql=prev_spec.to_sql(profile.table),
                           description=plabel)
        f_chg = facts.add_derived(f"{name} change", "pct_change", [f_prev.id, f_cur.id], unit="%", agent=AGENT,
                                  description=f"{name} change in {'total ' + pm if pm else 'records'} "
                                              f"({prev_start:%Y-%m} → {last_month_start:%Y-%m})")
        out.append({"comparison": name, "current_period": f"{last_month_start:%Y-%m}",
                    "previous_period": f"{prev_start:%Y-%m}", "current": f_cur.value, "previous": f_prev.value,
                    "change_pct": f_chg.value, "fact_ids": {"current": f_cur.id, "previous": f_prev.id,
                                                            "change": f_chg.id}})
    return out


def _same_number(a: Any, b: Any) -> bool:
    """Equal, or equal once one side is a 0-1 rate and the other a percentage."""
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    return any(abs(p - q) <= 1e-9 * max(1.0, abs(p), abs(q)) for p, q in ((x, y), (x * 100, y), (x, y * 100)))


def _signature(spec: KPISpec) -> str:
    def m(x: MetricSpec | None) -> str:
        return "" if x is None else f"{x.agg}:{x.column}:{[(f.column, f.op, str(f.value)) for f in x.filters]}"
    return m(spec.numerator) + "/" + m(spec.denominator)


async def run_bi(query: Query, df: pd.DataFrame, profile: DatasetProfile, facts: FactRegistry,
                 llm: LLM | None = None) -> BIReport:
    specs = rule_based_kpis(profile)
    rejected: list[dict[str, Any]] = []
    llm_used = False
    if llm is not None and await llm.available():
        try:
            llm_specs, rejected = await propose_llm_kpis(llm, df, profile)
            seen = {_signature(s) for s in specs} | {s.name.lower() for s in specs}
            for s in llm_specs:
                if _signature(s) in seen or s.name.lower() in seen:
                    rejected.append({"kpi": s.name, "reason": "duplicate of a rule-based KPI"})
                    continue
                seen |= {_signature(s), s.name.lower()}
                specs.append(s)
            llm_used = True
        except Exception as e:
            log.warning("LLM KPI proposal failed: %s", e)
    results: list[KPIResult] = []
    for spec in specs:
        try:
            res = compute_kpi(spec, query, profile, facts)
        except Exception as e:
            rejected.append({"kpi": spec.name, "reason": f"computation failed: {e}"})
            continue
        # same number as a KPI already shown (COUNT(id) vs COUNT(*), AVG(flag) vs the flag rate in %) = duplicate
        twin = next((r for r in results if _same_number(res.value, r.value)), None) if spec.source == "llm" else None
        if twin is not None:
            rejected.append({"kpi": spec.name, "reason": f"same value as the KPI '{twin.spec.name}'"})
            continue
        results.append(res)
    from .facts import format_value

    for r in results:
        f = facts.get(r.fact_id)
        r.display = format_value(r.value, f.unit if f else None)
    segments = segment_breakdown(query, profile, facts)
    comps = period_comparisons(query, profile, facts)
    return BIReport(kpis=results, segments=segments, period_comparisons=comps, rejected_llm_kpis=rejected,
                    llm_used=llm_used)
