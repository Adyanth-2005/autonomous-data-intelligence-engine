"""The multi-agent run: every agent finishes, every number recomputes, the model never gets to type a number,
and one failing or hanging agent never sinks the report."""
from __future__ import annotations

import asyncio
import re

import pytest

from dataintel.agents import agent_catalog, cached_analysis, run_analysis
from dataintel.agents.base import Agent
from dataintel.agents.specialists import DataProfilingAgent, InsightNarratorAgent, ValidationAgent
from dataintel.llm import ScriptedLLM

FACT_ROW = re.compile(r"^(F\d+) \| (.+?) \| (\$?[\d,]+(?:\.\d+)?)$", re.M)


def test_the_catalog_has_the_required_agents():
    cat = {a["name"]: a for a in agent_catalog()}
    assert {"profiling", "quality", "bi", "forecast", "anomalies", "whatif", "narrator", "validation"} == set(cat)
    assert cat["validation"]["depends_on"] == ["narrator"]
    assert set(cat["narrator"]["depends_on"]) == {"quality", "bi", "forecast", "anomalies", "whatif"}
    assert cat["forecast"]["uses_gpu"] and cat["narrator"]["uses_llm"]


def test_the_offline_report_is_complete_and_every_number_recomputes(report):
    assert all(a["status"] == "done" for a in report["agents"].values()), report["agents"]
    assert report["narrative_method"] == "template" and report["llm_used"] is False
    v = report["validation"]
    assert v["checked"] > 50 and v["failed"] == 0 and v["numeric_accuracy_pct"] == 100.0
    assert v["claims"]["unsupported"] == 0 and v["claims"]["numeric_claims"] > 0
    summary = report["executive_summary"]["text"]
    assert summary and "{{" not in summary and "[unverified]" not in summary
    assert report["insights"] and report["recommendations"]
    for ins in report["insights"]:
        assert set(ins["fact_ids"]) <= set(report["facts"]) and "{{" not in ins["text"]
    assert report["forecast"]["leaderboard"] and report["anomalies"]["time_anomalies"] and report["whatif"]


def test_reports_are_cached_per_option_set(engine, ds_id, report):
    assert cached_analysis(engine, ds_id, {"no_llm": True})["generated_at"] == report["generated_at"]
    assert cached_analysis(engine, ds_id, {"no_llm": True, "agent_timeout": 5}) is not None  # run settings are not keys
    assert cached_analysis(engine, ds_id, {"no_llm": True, "horizon": 7}) is None


def narrator_only(write):
    """A model that only writes the narrative; any other request fails, so those agents fall back to rules."""

    def handler(messages, schema):
        if "executive_summary" in (schema or {}).get("properties", {}):
            return write(messages[-1]["content"])
        return RuntimeError("not scripted")

    return ScriptedLLM(handler)


async def test_numbers_the_model_types_are_checked_before_publishing(engine, ds_id, report, monkeypatch):
    seen = {}

    def write(user):
        rows = FACT_ROW.findall(user.split("FACTS (id | meaning | value):")[1])
        fid, meaning, value = next(r for r in rows if float(r[2].strip("$").replace(",", "")) > 1000)
        seen.update(fid=fid, value=value)
        return {"executive_summary": f"{meaning} is {{{{{fid}}}}}. Revenue reached $4,321,987, caused by the North "
                                     f"region.",
                "insights": [{"title": "Typed number", "text": f"The figure was {value} overall.", "severity": "info",
                              "category": "kpi"},
                             {"title": "Invented fact", "text": "Sales were {{F99999}} in total.",
                              "severity": "warning", "category": "kpi"}],
                "recommendations": ["Revenue will definitely grow next year."]}

    monkeypatch.setattr(engine, "_llm", narrator_only(write))
    rep = await run_analysis(engine, ds_id, {"cache": False})
    assert rep["narrative_method"] == "llm" and rep["llm_used"] and rep["enrichment"] == {"error": "not scripted"}
    claims = rep["validation"]["claims"]
    kinds = {i["type"] for i in claims["issues"]}
    assert {"unsupported_number", "unknown_fact", "untagged_number", "causal_language", "overclaim"} <= kinds
    assert claims["unsupported"] >= 1 and claims["unsupported_rate_published_pct"] == 0.0
    summary = rep["executive_summary"]["text"]
    assert "4,321,987" not in summary and "[unverified]" in summary
    assert "associated with" in summary and "caused" not in summary
    typed = rep["insights"][0]
    (cited,) = typed["fact_ids"]  # the typed value now cites a fact with that value (possibly an earlier twin)
    assert rep["facts"][cited]["value"] == pytest.approx(rep["facts"][seen["fid"]]["value"], rel=0.01)
    assert "{{" not in typed["text"]
    assert "[unverified]" in rep["insights"][1]["text"]
    assert "is expected to" in rep["recommendations"][0]["text"]
    assert rep["validation"]["failed"] == 0
    assert cached_analysis(engine, ds_id)["generated_at"] == report["generated_at"]  # cache False: nothing saved


class Broken(Agent):
    def __init__(self, name: str, hang: bool = False) -> None:
        self.name, self.title, self.hang, self.depends_on = name, f"broken {name}", hang, ("profiling",)

    async def run(self, ctx):
        if self.hang:
            await asyncio.sleep(60)
        raise RuntimeError("disk on fire")


async def test_a_failing_or_hanging_agent_is_recorded_and_the_rest_still_report(engine, ds_id):
    events = []
    agents = [DataProfilingAgent(), Broken("forecast"), Broken("anomalies", hang=True), InsightNarratorAgent(),
              ValidationAgent()]
    rep = await run_analysis(engine, ds_id, {"no_llm": True, "cache": False, "agent_timeout": 3}, events.append, agents)
    st = rep["agents"]
    assert st["forecast"]["status"] == "failed" and "disk on fire" in st["forecast"]["error"]
    assert st["anomalies"]["status"] == "failed" and "Timeout" in st["anomalies"]["error"]
    assert st["narrator"]["status"] == st["validation"]["status"] == "done"
    assert rep["forecast"] == {"error": "RuntimeError: disk on fire"} and rep["validation"]["failed"] == 0
    assert rep["executive_summary"]["text"]
    seen = {(e["agent"], e["status"]) for e in events}
    assert {("orchestrator", "started"), ("forecast", "failed"), ("validation", "done"), ("orchestrator", "done")} <= seen
