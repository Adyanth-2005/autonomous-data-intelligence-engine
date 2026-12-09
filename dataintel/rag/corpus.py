"""Turns an analysis report into retrievable chunks.

Each chunk gets a *contextual header* (dataset, domain, section, period/column) that is
indexed together with the body, so a chunk such as "z = 24.7, West = 99% of the change"
is still found by "why did sales jump in March 2024?". Numbers are written next to their
fact IDs so the answer can cite them as {{F12}} placeholders.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..anomaly import seg_label
from ..anomaly_xai import sentence as xai_sentence
from ..facts import format_value
from ..profiling import period_word

METHODOLOGY_PATH = Path(__file__).resolve().parents[2] / "docs" / "methodology.md"


@dataclass
class Chunk:
    id: str
    kind: str
    title: str
    text: str
    header: str
    fact_ids: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.header}\n{self.title}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Builder:
    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        self.facts: dict[str, Any] = report.get("facts") or {}
        prof = report.get("profile") or {}
        self.name = report.get("name") or prof.get("table") or "dataset"
        self.domain = prof.get("domain") or "general"
        self.chunks: list[Chunk] = []

    def f(self, fid: str | None) -> str:
        """'25,769,773.40 [F12]' for a fact id."""
        if not fid or fid not in self.facts:
            return "n/a"
        fd = self.facts[fid]
        return f"{fd.get('display') or format_value(fd.get('value'), fd.get('unit'))} [{fid}]"

    def add(self, kind: str, title: str, text: str, section: str, fact_ids: list[str] | None = None,
            **meta: Any) -> None:
        header = f"[{self.name} · {self.domain} · {section}]"
        ids = list(dict.fromkeys(fact_ids or re.findall(r"\[(F\d+)\]", text)))
        self.chunks.append(Chunk(f"C{len(self.chunks) + 1}", kind, title, text.strip(), header, ids, meta))


def build_corpus(report: dict[str, Any], documents: list[dict[str, str]] | None = None,
                 include_methodology: bool = True) -> list[Chunk]:
    b = _Builder(report)
    prof = report.get("profile") or {}

    # ---- overview and data dictionary
    if prof:
        rels = "; ".join(r.get("formula", "") for r in prof.get("relationships", []))
        b.add("overview", "Dataset overview",
              f"Table {prof.get('table')} has {prof.get('n_rows', 0):,} rows and {prof.get('n_cols', 0)} columns. "
              f"Business domain: {b.domain} ({prof.get('domain_reason', '')}). "
              f"Time column: {prof.get('time_column') or 'none'} from {prof.get('time_start')} to {prof.get('time_end')}, "
              f"analysed per {prof.get('analysis_freq')}. Main measure: {prof.get('primary_measure') or 'record count'}. "
              f"Measures: {', '.join(prof.get('measures', []))}. Dimensions: {', '.join(prof.get('dimensions', []))}. "
              + (f"Exact formulas found in the data: {rels}." if rels else ""), "overview")
        for c in prof.get("columns", []):
            stats = c.get("stats") or {}
            stat_txt = ", ".join(f"{k} {format_value(v)}" for k, v in stats.items()
                                 if k in ("min", "max", "mean", "median", "std") and v is not None)
            top = ", ".join(f"{v} ({n:,})" for v, n in (c.get("top_values") or [])[:8])
            b.add("column", f"Column {c['name']}",
                  f"Column {c['name']} (source name '{c.get('original_name')}') is a {c.get('semantic_type')} "
                  f"{c.get('role')} stored as {c.get('dtype')}. {c.get('n_unique', 0):,} distinct values, "
                  f"{c.get('missing_pct', 0):.2f}% missing. "
                  + (f"Statistics: {stat_txt}. " if stat_txt else "")
                  + (f"Most common values: {top}. " if top else "")
                  + (f"Examples: {', '.join(map(str, (c.get('sample_values') or [])[:4]))}. " if not top else "")
                  + (f"{c.get('description')}" if c.get("description") else ""),
                  f"data dictionary › {c['name']}", column=c["name"])

    # ---- data quality
    q = report.get("quality") or {}
    if q:
        dims = ", ".join(f"{k} {v:.1f}" for k, v in (q.get("dimensions") or {}).items())
        b.add("quality", "Data quality summary",
              f"Overall data quality score {q.get('score', 0):.1f} out of 100 ({dims}). "
              f"{len(q.get('issues', []))} issues found; {q.get('duplicate_rows', 0)} duplicate rows remain.",
              "data quality")
        for i in q.get("issues", []):
            b.add("quality", f"Quality issue: {i.get('type')} {i.get('column') or ''}".strip(),
                  f"{i.get('description')}. Severity {i.get('severity')}. Affected rows: {b.f(i.get('fact_id')) if i.get('fact_id') else i.get('count')}"
                  f" ({i.get('pct')}%). " + (f"Examples: {i.get('examples')[:4]}." if i.get("examples") else ""),
                  f"data quality › {i.get('column') or 'table'}", column=i.get("column"))

    # ---- KPIs, segments and period comparisons
    bi = report.get("bi") or {}
    for k in bi.get("kpis", []):
        spec = k.get("spec") or {}
        b.add("kpi", f"KPI: {spec.get('name')}",
              f"{spec.get('name')} = {b.f(k.get('fact_id'))}. Definition: {spec.get('description')}. "
              + (f"Why it matters: {spec.get('rationale')}. " if spec.get("rationale") else "")
              + f"Source: {'proposed by the language model and validated against the schema' if spec.get('source') == 'llm' else 'rule-based'}.",
              "KPIs")
    for dim, segs in (bi.get("segments") or {}).items():
        parts = "; ".join(f"{s['value']}: {b.f(s.get('fact_id'))}, share {b.f(s.get('share_fact_id'))}" for s in segs)
        b.add("segment", f"Breakdown by {dim}", f"Largest {dim} groups by {prof.get('primary_measure') or 'records'}: {parts}.",
              f"segments › {dim}", column=dim)
    for c in bi.get("period_comparisons", []):
        ids = c.get("fact_ids") or {}
        b.add("trend", f"{c.get('comparison', '').capitalize()} comparison",
              f"{c.get('comparison')}: {c.get('current_period')} = {b.f(ids.get('current'))} vs "
              f"{c.get('previous_period')} = {b.f(ids.get('previous'))}; change {b.f(ids.get('change'))}.",
              f"period comparison › {c.get('current_period')}")
    if bi.get("rejected_llm_kpis"):
        b.add("kpi", "Rejected KPI proposals",
              "KPIs proposed by the language model but rejected by schema validation: "
              + "; ".join(f"{r.get('kpi')}: {r.get('reason')}" for r in bi["rejected_llm_kpis"]), "KPIs › validation")

    # ---- forecast
    fc = report.get("forecast") or {}
    if fc:
        board = "; ".join(
            f"{s['model']}: MAE {b.f((s.get('fact_ids') or {}).get('mae'))}, RMSE {b.f((s.get('fact_ids') or {}).get('rmse'))}"
            + (f", skill vs baseline {b.f((s.get('fact_ids') or {}).get('skill'))}" if (s.get('fact_ids') or {}).get('skill') else "")
            for s in fc.get("leaderboard", []) if s.get("status") == "ok")
        b.add("forecast", "Forecast model comparison",
              f"Rolling-origin backtest over {fc.get('backtest_folds')} folds of {fc.get('horizon')} {period_word(fc.get('freq'))} for "
              f"{fc.get('metric')}. Baseline: {fc.get('baseline')}. Best model: {fc.get('best_model')}. Leaderboard: {board}.",
              "forecast › model comparison")
        ids = fc.get("fact_ids") or {}
        b.add("forecast", "Forecast outlook",
              f"Next {fc.get('horizon')} {period_word(fc.get('freq'))} ({(fc.get('forecast_dates') or ['?'])[0][:10]} to "
              f"{(fc.get('forecast_dates') or ['?'])[-1][:10]}): forecast total {b.f(ids.get('forecast_total'))} vs "
              f"{b.f(ids.get('last_window_total'))} in the same number of past {period_word(fc.get('freq'))} "
              f"(change {b.f(ids.get('forecast_change'))}), using {fc.get('best_model')} with an 80% interval. "
              + " ".join(fc.get("notes") or []), "forecast › outlook")
        tr = fc.get("trend") or {}
        if tr:
            b.add("trend", "Long-term trend test",
                  f"Mann-Kendall trend test on {fc.get('metric')}: {tr.get('direction')} "
                  f"(p-value {b.f(ids.get('trend_p'))}, Sen's slope {format_value(tr.get('sens_slope'))} per period).",
                  "trend")

    # ---- anomalies
    an = report.get("anomalies") or {}
    for a in an.get("time_anomalies", []):
        ids = a.get("fact_ids") or {}
        drivers = "; ".join(f"{d['dimension']} = {seg_label(d['value'])}" + (f" ({b.f(ids.get('driver_share'))} of the change)"
                                                                  if j == 0 and ids.get("driver_share") else "")
                            for j, d in enumerate((a.get("drivers") or [])[:3]))
        b.add("anomaly", f"Anomaly in {a.get('metric')} on {str(a.get('period'))[:10]}",
              f"{a.get('direction', '').capitalize()} anomaly: {a.get('metric')} on {str(a.get('period'))[:10]} was "
              f"{b.f(ids.get('actual'))} against an expected {b.f(ids.get('expected'))} "
              + (f"(difference {b.f(ids['difference'])}" if ids.get("difference") and not ids.get("deviation")
                 else f"(deviation {b.f(ids.get('deviation'))}")
              + (f", {'z' if a.get('zero_share') is not None else 'robust z'} {b.f(ids['z'])}"
                 if ids.get("z") else "") + "). "  # reports before the z fact omit it
              + (f"It is part of a run of {a['incident_periods']} consecutive periods that deviate the same way. "
                 if (a.get("incident_periods") or 1) > 1 else "")
              + (f"The metric is zero in {a['zero_share']:.0%} of periods, so it is compared with its average. "
                 if a.get("zero_share") is not None else "")
              + (f"Drivers: {drivers}. " if drivers else "")
              + (f"Volume vs value: {b.f(ids.get('volume_share_pct'))} of the change came from the number of records "
                 f"and {b.f(ids.get('value_share_pct'))} from the value per record. " if ids.get("volume_share_pct") else "")
              + (f"Data checks: {'; '.join(c.split(': ')[-1] for c in a.get('data_checks'))}. " if a.get("data_checks") else "")
              + _broad_or_driver(a) + _xai_text(a, b),
              f"anomalies › {str(a.get('period'))[:10]}", period=str(a.get("period"))[:10])
    if an.get("row_anomalies"):
        rows = an["row_anomalies"][:10]
        b.add("anomaly", "Unusual individual records",
              "Isolation-forest outliers among individual records: "
              + "; ".join(f"row {r.get('row')} ({', '.join(f'{k}={v}' for k, v in (r.get('context') or {}).items())}): "
                           f"{'; '.join(r.get('reasons') or [])}"
                           + _row_xai(r) for r in rows)
              + (". Each record's score is split over its measures by exact Shapley values, measured from a typical "
                 "record (every measure at its median)." if an.get("row_xai") else ""), "anomalies › records")

    # ---- what-if
    for w in report.get("whatif", []) or []:
        ids = w.get("fact_ids") or {}
        ch = ", ".join(f"{c['column']} {c['pct']:+g}%" for c in w.get("changes", []))
        b.add("whatif", f"What-if: {ch} on {w.get('target')}",
              f"Scenario {ch}: {w.get('target')} moves from "
              f"{b.f(ids['baseline']) if ids.get('baseline') else format_value(w.get('baseline_total'))} to "
              f"{b.f(ids['scenario']) if ids.get('scenario') else format_value(w.get('scenario_total'))} "
              f"({b.f(ids.get('delta_pct'))}) using the {w.get('method')} method. {w.get('explanation', '')} "
              + (f"Caveat: {w.get('caveat')}" if w.get("caveat") else ""), f"what-if › {ch}")

    # ---- insights written by the agents
    for i in report.get("insights", []) or []:
        b.add("insight", i.get("title", "Insight"), i.get("text", ""), f"insights › {i.get('agent', '')}",
              fact_ids=i.get("fact_ids"))

    # ---- methodology and user documents
    if include_methodology and METHODOLOGY_PATH.exists():
        for title, body in _split_markdown(METHODOLOGY_PATH.read_text(encoding="utf-8")):
            b.add("method", title, body, f"methodology › {title}")
    for d in documents or []:
        for j, part in enumerate(_split_text(d.get("text", ""))):
            b.add("document", f"{d.get('name', 'document')} (part {j + 1})", part, f"document › {d.get('name')}")
    return b.chunks


def _row_xai(r: dict[str, Any]) -> str:
    parts = ", ".join(f"{x['feature']} {x['share_pct']:.0f}%" for x in r.get("xai") or [])
    return f" (XAI: {parts} of the score)" if parts else ""


def _xai_text(a: dict[str, Any], b: _Builder) -> str:
    """The XAI model's explanation, every number it states cited to its fact."""
    x = a.get("xai")
    if not x:
        return ""
    if x.get("skipped"):
        return f" XAI model skipped: {x['skipped']}."
    return " " + xai_sentence(x, cite=b.f)


def _broad_or_driver(a: dict[str, Any]) -> str:
    d = (a.get("drivers") or [None])[0]
    if not d:
        return ""
    if d.get("baseline_share_pct") and d["share_pct"] < 1.5 * d["baseline_share_pct"]:
        return f"The change was broad-based: every {d['dimension']} moved roughly in proportion to its usual size."
    return f"The change was concentrated in {d['dimension']} = {seg_label(d['value'])}, far above its usual share."


def _split_markdown(md: str) -> list[tuple[str, str]]:
    out, title, buf = [], "Introduction", []
    for line in md.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                out.append((title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if "".join(buf).strip():
        out.append((title, "\n".join(buf).strip()))
    return out


def _split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+\n", "\n", text).strip()
    if len(text) <= size:
        return [text] if text else []
    parts, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        cut = text.rfind(". ", start + size // 2, end)
        end = cut + 1 if cut > 0 and end < len(text) else end
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return parts
