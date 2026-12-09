"""The specialist agents. Each one owns one job, writes its numbers into the shared fact
registry, and never lets the language model produce a number."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from ..anomaly import run_anomaly_detection, seg_label
from ..facts import PLACEHOLDER_RE, MetricSpec
from ..forecasting import run_forecast
from ..kpi import run_bi
from ..profiling import period_word
from ..quality import assess_quality
from ..timeseries import build_series
from ..validation import check_narrative, publish, verify_facts
from ..viz import recommend_charts
from ..whatif import Change, default_scenarios, simulate
from .base import Agent, AgentContext

log = logging.getLogger(__name__)


class DataProfilingAgent(Agent):
    name, title = "profiling", "Data Profiling Agent"
    description = "Infers types, roles, time grain, formulas and the business domain without hard-coded column names."
    uses_llm = True

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        p = ctx.profile
        spec = MetricSpec("count")
        ctx.facts.add("rows_analysed", len(ctx.df), agent=self.name, method="duckdb", spec=spec, table=p.table,
                      sql=spec.to_sql(p.table), unit="rows", description="rows analysed (after removing exact duplicates)")
        if ctx.llm_ok:
            ctx.background["enrichment"] = asyncio.create_task(self.enrich(ctx))
        return {"profile": p.to_dict(), "cleaning": ctx.cleaning}

    async def enrich(self, ctx: AgentContext) -> dict[str, Any]:
        """LLM labels the domain and writes one-line column descriptions (validated against the schema)."""
        schema = {"type": "object", "properties": {
            "domain": {"type": "string"}, "business_context": {"type": "string"},
            "columns": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "description": {"type": "string"}}, "required": ["name", "description"]}}},
            "required": ["domain", "business_context", "columns"]}
        try:
            out = await ctx.llm.chat_json(
                [{"role": "system", "content": "You are a data steward. Name the business domain of this table in a few "
                  "words, describe its business context in one sentence, and write a one-line business description "
                  "for each column. Use the exact column names. Do not state any numbers."},
                 {"role": "user", "content": ctx.profile.summary_text()}], schema)
        except Exception as e:
            return {"error": str(e)}
        known = {c.name for c in ctx.profile.columns}
        accepted, rejected = {}, []
        for c in out.get("columns") or []:
            name = str(c.get("name", ""))
            if name in known:
                accepted[name] = str(c.get("description", ""))[:200]
            else:
                rejected.append(name)
        for c in ctx.profile.columns:
            if c.name in accepted and not c.description:
                c.description = accepted[c.name]
        return {"domain": str(out.get("domain", ""))[:80], "business_context": str(out.get("business_context", ""))[:300],
                "descriptions": accepted, "rejected_columns": rejected}


class DataQualityAgent(Agent):
    name, title = "quality", "Data Quality Agent"
    description = "Missing values, duplicates, inconsistent labels, invalid values, formula breaks and outliers."
    depends_on = ("profiling",)

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        rep = await self.offload(assess_quality, ctx.df, ctx.profile, ctx.facts, None, ctx.cleaning)
        return rep.to_dict()


class BusinessIntelligenceAgent(Agent):
    name, title = "bi", "Business Intelligence Agent"
    description = "Recommends and computes KPIs (rules + validated LLM proposals), segments, period comparisons, charts."
    depends_on = ("profiling",)
    uses_llm = True

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        bi = await run_bi(ctx.query, ctx.df, ctx.profile, ctx.facts, ctx.llm if ctx.llm_ok else None)
        charts = recommend_charts(ctx.profile)
        return {**bi.to_dict(), "charts": [c.to_dict() for c in charts]}


class PredictiveAnalyticsAgent(Agent):
    name, title = "forecast", "Predictive Analytics Agent"
    description = ("Backtests seasonal-naive, ETS, XGBoost and the Chronos-2 foundation model (GPU) and forecasts "
                   "with intervals.")
    depends_on = ("profiling",)
    uses_gpu = True

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        p = ctx.profile
        if not p.time_column:
            return {"skipped": "no time column"}
        measure = ctx.options.get("forecast_measure") or p.primary_measure
        agg = "sum" if measure else "count"
        series = await self.offload(build_series, ctx.query, p, measure, agg)
        if series is None or len(series.values) < 12:
            return {"skipped": "fewer than 12 periods of history"}
        res = await self.offload(run_forecast, series, p, ctx.settings, ctx.facts, ctx.options.get("horizon"), None,
                                 ctx.settings.foundation_forecaster_enabled)
        return res.to_dict()


class AnomalyDetectionAgent(Agent):
    name, title = "anomalies", "Anomaly Detection Agent"
    description = ("STL + noise-calibrated robust z-scores across several metrics, sustained runs, segment drivers, "
                   "volume/value split, Isolation Forest.")
    depends_on = ("profiling",)

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        rep = await self.offload(run_anomaly_detection, ctx.query, ctx.df, ctx.profile, ctx.facts,
                                 ctx.settings.anomaly_z_threshold)
        return rep.to_dict()


class WhatIfAgent(Agent):
    name, title = "whatif", "What-if Analysis Agent"
    description = ("Exact formula propagation when the data has one, otherwise an XGBoost driver model (CUDA on large "
                   "tables) with bootstrap bands.")
    depends_on = ("profiling",)
    uses_gpu = True

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        scenarios = ctx.options.get("whatif") or default_scenarios(ctx.profile)
        out = []
        for item in scenarios:
            target, changes = (item if isinstance(item, tuple) else (item.get("target"),
                               [Change(c["column"], float(c["pct"])) for c in item["changes"]]))
            try:
                res = await self.offload(simulate, ctx.df, ctx.profile, changes, ctx.settings, target, None, ctx.facts)
                out.append(res.to_dict())
            except Exception as e:
                out.append({"target": target, "changes": [c.__dict__ for c in changes], "error": str(e)})
        return {"scenarios": out}


# --------------------------------------------------------------------------- narrative

NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string"},
        "insights": {"type": "array", "items": {"type": "object", "properties": {
            "title": {"type": "string"}, "text": {"type": "string"},
            "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
            "category": {"type": "string"}}, "required": ["title", "text", "severity", "category"]}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["executive_summary", "insights", "recommendations"],
}

NARRATOR_SYSTEM = """You are a senior business analyst writing for executives.
STRICT RULES:
1. Never type a number. Every number must be written as its fact placeholder, e.g. {{F12}}, copied from the FACTS table.
   Dates such as 2024-03-15 may be written normally.
2. The executive summary and every insight must cite at least one fact placeholder from the FACTS table: give the
   number behind each finding, not only words such as "high", "stable" or "most".
3. Only use facts and findings given to you. Do not invent metrics, causes or segments.
4. Anomaly drivers are associations, not proven causes: say "largest contributor" or "associated with", never "caused".
5. Forecasts are estimates: mention the uncertainty.
Write 4-7 insights (most important first) and 3-5 concrete recommendations."""

CLAIM_KEYS = ("numeric_claims", "supported", "untagged_supported", "unsupported")


def _ids(d: dict[str, Any] | None, *keys: str) -> list[str]:
    return [d[k] for k in keys if d and d.get(k)]


def _deviation_text(a: dict[str, Any]) -> str:
    """' (deviation {{F7}})', or the difference in the metric's units when the expected value is too close to zero
    for a percentage (a metric that is zero in most periods, for one)."""
    fi = a.get("fact_ids") or {}
    if fi.get("deviation"):
        return f" (deviation {{{{{fi['deviation']}}}}})"
    if fi.get("difference"):
        why = "the metric is zero in most periods" if a.get("zero_share") is not None else "the expected value is near zero"
        return f" (difference {{{{{fi['difference']}}}}}; no percentage because {why})"
    return ""


def _driver_text(drv: dict[str, Any], share_id: str) -> str:
    """A segment that moved in proportion to its usual size is not a driver: say the move was broad-based."""
    if drv.get("baseline_share_pct") and drv["share_pct"] < 1.5 * drv["baseline_share_pct"]:
        return f"; the change was broad-based across every {drv['dimension']} (no single group stands out)"
    return (f"; largest contributor {drv['dimension']} = {seg_label(drv['value'])} ({{{{{share_id}}}}} of the change, "
            f"far above its usual share)")


def _sentence(fragment: str) -> str:
    t = fragment.lstrip("; ").strip()
    return (t[:1].upper() + t[1:] + ".") if t else ""


def collect_context(ctx: AgentContext) -> tuple[list[str], list[str]]:
    """(findings lines, fact ids) handed to the narrator."""
    r = ctx.results
    lines: list[str] = []
    ids: list[str] = []
    prof = ctx.profile
    lines.append(f"Dataset: {ctx.name}; domain {prof.domain}; main measure {prof.primary_measure}; "
                 f"time {prof.time_start} to {prof.time_end}.")
    q = r.get("quality") or {}
    qs = next((f.id for f in ctx.facts.by_agent("data_quality") if f.name == "quality_score"), None)
    if q:
        lines.append(f"Data quality score {{{{{qs}}}}}; top issues: " + "; ".join(
            f"{i['type']} in {i.get('column') or 'table'}" + (f" ({{{{{i['fact_id']}}}}} rows)" if i.get("fact_id") else "")
            for i in q.get("issues", [])[:5]))
        ids += [qs] if qs else []
        ids += [i["fact_id"] for i in q.get("issues", [])[:5] if i.get("fact_id")]
    bi = r.get("bi") or {}
    for k in bi.get("kpis", [])[:10]:
        lines.append(f"KPI {k['spec']['name']}: {{{{{k['fact_id']}}}}}")
        ids.append(k["fact_id"])
    for c in bi.get("period_comparisons", []):
        fi = c["fact_ids"]
        lines.append(f"{c['comparison']}: {c['current_period']} {{{{{fi['current']}}}}} vs {c['previous_period']} "
                     f"{{{{{fi['previous']}}}}}, change {{{{{fi['change']}}}}}")
        ids += [fi["current"], fi["previous"], fi["change"]]
    for dim, segs in (bi.get("segments") or {}).items():
        lines.append(f"Top {dim}: " + ", ".join(f"{s['value']} share {{{{{s['share_fact_id']}}}}}" for s in segs[:3]))
        ids += [s["share_fact_id"] for s in segs[:3]]
    fc = r.get("forecast") or {}
    if fc.get("leaderboard"):
        best = next((s for s in fc["leaderboard"] if s["model"] == fc["best_model"]), {})
        fi = fc.get("fact_ids", {})
        lines.append(f"Forecast of {fc['metric']} for the next {fc['horizon']} {period_word(fc.get('freq'))} with {fc['best_model']} "
                     f"(beat seasonal-naive baseline by {{{{{(best.get('fact_ids') or {}).get('skill')}}}}} lower MAE): "
                     f"total {{{{{fi.get('forecast_total')}}}}} vs last {fc['horizon']} {period_word(fc.get('freq'))} {{{{{fi.get('last_window_total')}}}}}, "
                     f"change {{{{{fi.get('forecast_change')}}}}}; trend {fc.get('trend', {}).get('direction')} "
                     f"(p {{{{{fi.get('trend_p')}}}}}).")
        ids += _ids(fi, "forecast_total", "last_window_total", "forecast_change", "trend_p")
        ids += _ids(best.get("fact_ids"), "skill")
    an = r.get("anomalies") or {}
    for a in an.get("time_anomalies", [])[:6]:
        fi = a.get("fact_ids", {})
        drv = a["drivers"][0] if a.get("drivers") else None
        lines.append(f"Anomaly ({a['direction']}) in {a['metric']} on {a['period'][:10]}: actual {{{{{fi.get('actual')}}}}} "
                     f"vs expected {{{{{fi.get('expected')}}}}}{_deviation_text(a)}"
                     + (_driver_text(drv, fi.get("driver_share")) if drv and fi.get("driver_share") else "")
                     + (f"; data check: {a['data_checks'][0].split(': ')[-1]}" if a.get("data_checks") else ""))
        ids += _ids(fi, "actual", "expected", "deviation", "difference", "driver_share")
    for w in (r.get("whatif") or {}).get("scenarios", []):
        if w.get("error"):
            continue
        fi = w.get("fact_ids", {})
        ch = ", ".join(f"{c['column']} {c['pct']:+g}%" for c in w["changes"])
        lines.append(f"What-if {ch}: {w['target']} changes by {{{{{fi.get('delta_pct')}}}}} ({w['method']} method"
                     + (", correlational estimate" if w["method"] == "model" else ", exact formula") + ")")
        ids += _ids(fi, "delta_pct")
    lines = [ln for ln in lines if "{{None}}" not in ln]
    return lines, [i for i in dict.fromkeys(ids) if i]


def template_narrative(ctx: AgentContext) -> dict[str, Any]:
    """Deterministic narrative used when no LLM is available."""
    r, p = ctx.results, ctx.profile
    ins: list[dict[str, Any]] = []
    bi = r.get("bi") or {}
    kpis = {k["spec"]["name"]: k for k in bi.get("kpis", [])}
    total = kpis.get(f"Total {p.primary_measure}")
    summary = [f"{ctx.name} contains {{{{{kpis['Records']['fact_id']}}}}} records"] if "Records" in kpis else [ctx.name]
    if total:
        summary.append(f"with total {p.primary_measure} of {{{{{total['fact_id']}}}}}")
    for c in bi.get("period_comparisons", [])[:1]:
        fi = c["fact_ids"]
        ins.append({"title": f"{c['comparison'].capitalize()} change", "severity": "info", "category": "trend",
                    "text": f"{p.primary_measure or 'Records'} in {c['current_period']} was {{{{{fi['current']}}}}} "
                            f"versus {{{{{fi['previous']}}}}} in {c['previous_period']} ({{{{{fi['change']}}}}})."})
    for dim, segs in list((bi.get("segments") or {}).items())[:1]:
        s = segs[0]
        ins.append({"title": f"Largest {dim}", "severity": "info", "category": "segment",
                    "text": f"{s['value']} is the largest {dim}, with {{{{{s['share_fact_id']}}}}} of "
                            f"{p.primary_measure or 'records'}."})
    fc = r.get("forecast") or {}
    if fc.get("leaderboard"):
        best = next((s for s in fc["leaderboard"] if s["model"] == fc["best_model"]), {})
        fi = fc.get("fact_ids", {})
        skill = (best.get("fact_ids") or {}).get("skill")
        ins.append({"title": "Forecast", "severity": "info", "category": "forecast",
                    "text": f"{fc['best_model']} is the most accurate model in backtesting"
                            + (f" ({{{{{skill}}}}} lower error than the seasonal-naive baseline)" if skill else "")
                            + f". It projects {{{{{fi['forecast_total']}}}}} over the next {fc['horizon']} {period_word(fc.get('freq'))}, "
                              f"a change of {{{{{fi['forecast_change']}}}}} versus the previous {fc['horizon']} {period_word(fc.get('freq'))} "
                              "(80% interval shown on the chart)."})
    for a in (r.get("anomalies") or {}).get("time_anomalies", [])[:3]:
        fi = a.get("fact_ids", {})
        drv = a["drivers"][0] if a.get("drivers") else None
        ins.append({"title": f"{a['direction'].capitalize()} on {a['period'][:10]}", "severity": "warning",
                    "category": "anomaly",
                    "text": f"{a['metric']} on {a['period'][:10]} was {{{{{fi['actual']}}}}} against an expected "
                            f"{{{{{fi['expected']}}}}}"
                            + (f" ({{{{{fi['deviation']}}}}})" if fi.get("deviation") else
                               f" (a difference of {{{{{fi['difference']}}}}})" if fi.get("difference") else "") + "."
                            + (" " + _sentence(_driver_text(drv, fi["driver_share"])) if drv and fi.get("driver_share") else "")
                            + (f" Data check: {a['data_checks'][0].split(': ')[-1]}." if a.get("data_checks") else "")})
    for w in (r.get("whatif") or {}).get("scenarios", [])[:2]:
        if w.get("error") or not (w.get("fact_ids") or {}).get("delta_pct"):
            continue
        ch = ", ".join(f"{c['column']} {c['pct']:+g}%" for c in w["changes"])
        ins.append({"title": f"What-if: {ch}", "severity": "info", "category": "whatif",
                    "text": f"If {ch}, {w['target']} would change by {{{{{w['fact_ids']['delta_pct']}}}}} "
                            f"({'exact formula' if w['method'] == 'formula' else 'model estimate; correlational'})."})
    q = r.get("quality") or {}
    high = [i for i in q.get("issues", []) if i.get("severity") in ("high", "medium") and i.get("fact_id")]
    recs = []
    if high:
        recs.append(f"Fix the {high[0]['type'].replace('_', ' ')} in {high[0].get('column') or 'the table'} at the "
                    "source system before relying on related KPIs.")
    if (r.get("anomalies") or {}).get("time_anomalies"):
        recs.append("Review the flagged anomaly dates with the operations team and confirm whether they are real "
                    "events or data-collection problems.")
    if fc.get("leaderboard"):
        recs.append(f"Use the {fc['best_model']} forecast for planning, but monitor actuals against the 80% interval.")
    return {"executive_summary": " ".join(summary) + ".", "insights": ins, "recommendations": recs}


Cited = Callable[[Any], list[str]]  # the fact ids a piece of narrative text cites


def uncited_sections(draft: dict[str, Any], cited: Cited) -> list[str]:
    """Sections of a narrative that cite no fact: 'executive_summary' and 'insight N'. Recommendations are actions and
    need none."""
    missing = [] if cited(draft.get("executive_summary")) else ["executive_summary"]
    return missing + [f"insight {i + 1}" for i, item in enumerate(draft.get("insights") or [])
                      if not cited(item.get("text"))]


def needs_retry(missing: list[str]) -> bool:
    """The summary, or more than one insight, cites no fact. A single qualitative insight is allowed."""
    return "executive_summary" in missing or len(missing) > 1


def citation_correction(missing: list[str], n_insights: int) -> str:
    """The short user message that asks once more for a narrative that cited too few facts."""
    k = len(missing) - ("executive_summary" in missing)
    where = (["the executive summary"] if "executive_summary" in missing else []) + (
        [f"{k} of {n_insights} insights"] if k else [])
    return (f"Your previous reply left {' and '.join(where)} without a fact placeholder. Reply again with the complete "
            "JSON object: the executive summary and every insight must cite at least one fact placeholder copied from "
            "the FACTS table, such as {{F12}}. Never type the number itself.")


def fill_from_template(draft: dict[str, Any], template: dict[str, Any],
                       cited: Cited) -> tuple[dict[str, Any], list[str]]:
    """Replace each section of `draft` that cites no fact with the template narrative's, which cites facts.

    The summary takes the template summary (if that cites a fact). Each uncited insight takes, in its place, the next
    template insight whose facts no kept insight already cites, so no finding is told twice; when the template has
    none left, the insight stays as written. Returns the narrative and the sections replaced.
    """
    out = dict(draft)
    filled: list[str] = []
    if not cited(draft.get("executive_summary")) and cited(template.get("executive_summary")):
        out["executive_summary"] = template["executive_summary"]
        filled.append("executive_summary")
    items = list(draft.get("insights") or [])
    found = [cited(item.get("text")) for item in items]
    used = {fid for ids in found for fid in ids}
    spare = iter([t for t in template.get("insights") or [] if not used & set(cited(t.get("text")))])
    for i, ids in enumerate(found):
        if not ids and (sub := next(spare, None)) is not None:
            items[i] = sub
            filled.append(f"insight {i + 1}")
    out["insights"] = items
    return out, filled


class InsightNarratorAgent(Agent):
    name, title = "narrator", "Insight Narrator"
    description = "Turns the verified findings into an executive summary; numbers only via fact placeholders."
    depends_on = ("quality", "bi", "forecast", "anomalies", "whatif")
    uses_llm = True

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        enrichment = None
        if "enrichment" in ctx.background:
            try:
                enrichment = await asyncio.wait_for(ctx.background["enrichment"], timeout=120)
            except Exception as e:
                enrichment = {"error": str(e)}
        allowed = {80.0, float(ctx.settings.anomaly_z_threshold)}  # interval level and z threshold are settings
        for w in (ctx.results.get("whatif") or {}).get("scenarios", []):
            allowed |= {float(c["pct"]) for c in w.get("changes", [])} | {abs(float(c["pct"])) for c in w.get("changes", [])}

        def cited(text: Any) -> list[str]:
            """The facts a text cites once cleaned as it will be published: a typed value that matches a fact counts,
            an unknown {{F99999}} does not."""
            return PLACEHOLDER_RE.findall(check_narrative(str(text or ""), ctx.facts, allowed).text)

        # claim counts, plus how the summary and insights were made to cite facts (the eval reads these)
        stats = dict.fromkeys((*CLAIM_KEYS, "citation_retries", "template_fallback_sections", "uncited_sections"), 0)
        issues: list[dict[str, Any]] = []
        method = "template"
        draft: dict[str, Any] | None = None
        if ctx.llm_ok:
            lines, ids = collect_context(ctx)
            user = ("FINDINGS:\n" + "\n".join(f"- {ln}" for ln in lines) + "\n\nFACTS (id | meaning | value):\n"
                    + ctx.facts.prompt_table(ids, limit=80))
            messages = [{"role": "system", "content": NARRATOR_SYSTEM}, {"role": "user", "content": user}]
            try:
                draft = await ctx.llm.chat_json(messages, NARRATIVE_SCHEMA)
            except Exception as e:
                log.warning("LLM narrative failed, using template: %s", e)
            else:
                draft, method = await self.require_citations(ctx, messages, draft, cited, stats, issues)
        if draft is None:
            draft = template_narrative(ctx)

        def clean(text: str, where: str) -> tuple[str, str, list[str]]:
            chk = check_narrative(text, ctx.facts, allowed)
            for k in CLAIM_KEYS:
                stats[k] += getattr(chk, k)
            issues.extend({**i, "where": where} for i in chk.issues)
            return chk.text, publish(chk.text, ctx.facts), PLACEHOLDER_RE.findall(chk.text)

        tmpl, text, fids = clean(str(draft.get("executive_summary", "")), "executive_summary")
        summary = {"text": text, "template": tmpl, "fact_ids": fids}
        insights = []
        for i, item in enumerate(draft.get("insights") or []):
            tmpl, text, fids = clean(str(item.get("text", "")), f"insight {i + 1}")
            insights.append({"title": str(item.get("title", ""))[:120], "text": text, "template": tmpl,
                             "fact_ids": fids, "severity": item.get("severity", "info"),
                             "category": item.get("category", ""), "agent": self.name})
        recs = []
        for i, rtext in enumerate(draft.get("recommendations") or []):
            tmpl, text, fids = clean(str(rtext), f"recommendation {i + 1}")
            recs.append({"text": text, "template": tmpl, "fact_ids": fids})
        stats["uncited_sections"] = int(not summary["fact_ids"]) + sum(not i["fact_ids"] for i in insights)
        return {"method": method, "executive_summary": summary, "insights": insights, "recommendations": recs,
                "claim_stats": stats, "claim_issues": issues, "enrichment": enrichment}

    async def require_citations(self, ctx: AgentContext, messages: list[dict[str, str]], draft: dict[str, Any],
                                cited: Cited, stats: dict[str, int],
                                issues: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
        """Make the summary and the insights cite facts. If the summary, or more than one insight, cites none, ask once
        more with a short correction; if the answer still falls short, fill each section that cites no fact from the
        template narrative. Returns the narrative and how it was written."""
        missing = uncited_sections(draft, cited)
        if not needs_retry(missing):
            return draft, "llm"
        stats["citation_retries"] = 1
        fix = {"role": "user", "content": citation_correction(missing, len(draft.get("insights") or []))}
        try:
            retry = await ctx.llm.chat_json([*messages, fix], NARRATIVE_SCHEMA)
        except Exception as e:
            log.warning("narrative retry failed, keeping the first draft: %s", e)
        else:
            again = uncited_sections(retry, cited)
            if not needs_retry(again):
                return retry, "llm"
            # both fall short: keep the draft that cites facts in more sections (the retry on a tie)
            if len(retry.get("insights") or []) - len(again) >= len(draft.get("insights") or []) - len(missing):
                draft = retry
        try:
            template = template_narrative(ctx)
        except Exception as e:  # the template reads every upstream result; a gap there must not sink the narrative
            log.warning("template narrative failed, publishing the draft as written: %s", e)
            return draft, "llm"
        draft, filled = fill_from_template(draft, template, cited)
        stats["template_fallback_sections"] = len(filled)
        issues.extend({"type": "template_fallback", "severity": "medium", "where": where,
                       "detail": "cited no fact after a corrective retry; replaced by the template narrative's"}
                      for where in filled)
        return draft, "llm+template" if filled else "llm"


class ValidationAgent(Agent):
    name, title = "validation", "Independent Validation Agent"
    description = "Recomputes every fact through a different engine and audits the narrative's claims."
    depends_on = ("narrator",)

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        summary = await self.offload(verify_facts, ctx.facts, ctx.df, ctx.query, ctx.profile)
        failed = {f.fact_id for f in summary.failures}
        nar = ctx.results.get("narrator") or {}
        withheld = 0
        for ins in nar.get("insights", []):
            if failed & set(ins.get("fact_ids", [])):
                ins["withheld"] = True
                ins["text"] = "Withheld: a number in this insight failed independent recomputation."
                withheld += 1
        stats = nar.get("claim_stats") or {}
        raw_rate = stats.get("unsupported", 0) / max(1, stats.get("numeric_claims", 0))
        return {**summary.to_dict(), "claims": {
            **stats, "unsupported_rate_raw_pct": round(100 * raw_rate, 3),
            "unsupported_rate_published_pct": 0.0,  # unsupported numbers are removed before publishing
            "issues": nar.get("claim_issues", [])[:50], "insights_withheld": withheld}}


ALL_AGENTS: list[Agent] = [DataProfilingAgent(), DataQualityAgent(), BusinessIntelligenceAgent(),
                           PredictiveAnalyticsAgent(), AnomalyDetectionAgent(), WhatIfAgent(),
                           InsightNarratorAgent(), ValidationAgent()]
