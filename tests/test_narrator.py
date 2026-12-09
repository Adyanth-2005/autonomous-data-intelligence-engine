"""The narrator must cite facts. A draft whose summary, or more than one insight, cites no fact placeholder is asked for
once more; whatever still cites none is filled, section by section, from the deterministic template narrative."""
from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest

from dataintel.agents import run_analysis, specialists
from dataintel.agents.base import Agent, AgentContext
from dataintel.agents.specialists import (ALL_AGENTS, InsightNarratorAgent, ValidationAgent, collect_context,
                                          fill_from_template, template_narrative)
from dataintel.facts import PLACEHOLDER_RE
from dataintel.llm import ScriptedLLM

UPSTREAM = ("quality", "bi", "forecast", "anomalies", "whatif")


class Capture(Agent):
    """Waits for the analysis agents and keeps their shared context, so each test reruns only the narrator."""
    name, title, depends_on = "capture", "Capture", UPSTREAM

    def __init__(self) -> None:
        self.ctx: AgentContext | None = None

    async def run(self, ctx: AgentContext) -> dict[str, Any]:
        self.ctx = ctx
        return {}


@pytest.fixture(scope="module")
def analysed(engine, ds_id) -> AgentContext:
    cap = Capture()
    agents = [a for a in ALL_AGENTS if a.name in ("profiling", *UPSTREAM)] + [cap]
    asyncio.run(run_analysis(engine, ds_id, {"no_llm": True, "cache": False}, None, agents))
    assert cap.ctx is not None and not any("error" in cap.ctx.results[n] for n in UPSTREAM)
    return cap.ctx


def ref(fid: str) -> str:
    return "{{" + fid + "}}"


def narrative(summary: str, *insights: str) -> dict[str, Any]:
    return {"executive_summary": summary,
            "insights": [{"title": f"Finding {i + 1}", "text": t, "severity": "info", "category": "kpi"}
                         for i, t in enumerate(insights)],
            "recommendations": ["Review the busiest region with its sales manager."]}


NO_FACTS = narrative("Revenue is stable and concentrated in a few products, with a clear weekly pattern.",
                     "One region carries most of the revenue.", "Weekends sell more than weekdays.",
                     "A single day in June stands out from the rest of the year.",
                     "The data quality is high once duplicate rows are removed.")


async def narrate(ctx: AgentContext, *replies: Any) -> tuple[dict[str, Any], ScriptedLLM]:
    """Run the narrator against a model that gives these replies in turn (an exception reply is raised)."""
    queue = list(replies)
    llm = ScriptedLLM(lambda messages, schema: queue.pop(0))
    out = await InsightNarratorAgent().run(dataclasses.replace(ctx, llm=llm, llm_ok=True, background={}))
    return out, llm


def written(out: dict[str, Any]) -> list[str]:
    return [i["template"] for i in out["insights"]]


async def test_a_draft_that_cites_facts_is_published_as_written(analysed):
    a, b, c, d = collect_context(analysed)[1][:4]
    good = narrative(f"The headline figure is {ref(a)}.", f"The first finding is {ref(b)}.",
                     f"The second finding is {ref(c)}.", f"The third finding is {ref(d)}.",
                     "Weekends are busier than weekdays.")  # one qualitative insight is allowed
    out, llm = await narrate(analysed, good)
    assert len(llm.calls) == 1 and out["method"] == "llm"
    assert "every insight must cite at least one fact placeholder" in llm.calls[0]["messages"][0]["content"]
    assert out["executive_summary"]["template"] == good["executive_summary"]
    assert written(out) == [i["text"] for i in good["insights"]]
    assert [i["title"] for i in out["insights"]] == [i["title"] for i in good["insights"]]
    stats = out["claim_stats"]
    assert stats["citation_retries"] == stats["template_fallback_sections"] == 0 and stats["uncited_sections"] == 1
    assert not [i for i in out["claim_issues"] if i["type"] == "template_fallback"]


async def test_a_number_free_draft_is_asked_for_once_more(analysed):
    a, b, c, d, e = collect_context(analysed)[1][:5]
    fixed = narrative(f"The headline figure is {ref(a)}.", f"The first finding is {ref(b)}.",
                      f"The second finding is {ref(c)}.", f"The third finding is {ref(d)}.",
                      f"The fourth finding is {ref(e)}.")
    out, llm = await narrate(analysed, NO_FACTS, fixed)
    assert len(llm.calls) == 2
    first, second = (call["messages"] for call in llm.calls)
    assert second[:-1] == first and second[-1]["role"] == "user"  # the same request plus one short correction
    assert "left the executive summary and 4 of 4 insights without a fact placeholder" in second[-1]["content"]
    assert out["method"] == "llm" and out["executive_summary"]["template"] == fixed["executive_summary"]
    assert written(out) == [i["text"] for i in fixed["insights"]]
    stats = out["claim_stats"]
    assert stats["citation_retries"] == 1 and stats["template_fallback_sections"] == stats["uncited_sections"] == 0


async def test_a_second_number_free_draft_falls_back_per_section(analysed):
    tmpl = template_narrative(analysed)
    assert len(tmpl["insights"]) >= 3
    in_template = {f for t in tmpl["insights"] for f in PLACEHOLDER_RE.findall(t["text"])}
    told = PLACEHOLDER_RE.findall(tmpl["insights"][0]["text"])[0]  # a fact the first template insight also tells
    other = next(f for f in collect_context(analysed)[1] if f not in in_template)
    partial = narrative("Revenue is broadly stable.", f"The latest period came in at {ref(told)}.",
                        "Weekends are busier than weekdays.", f"The headline figure is {ref(other)}.",
                        "A single day in June stands out.")
    out, llm = await narrate(analysed, NO_FACTS, partial)
    assert len(llm.calls) == 2 and out["method"] == "llm+template"
    assert out["executive_summary"]["template"] == tmpl["executive_summary"]
    # cited insights keep their place; the others take the next template insights, skipping the finding already told
    assert [i["title"] for i in out["insights"]] == ["Finding 1", tmpl["insights"][1]["title"], "Finding 3",
                                                     tmpl["insights"][2]["title"]]
    assert out["executive_summary"]["fact_ids"] and all(i["fact_ids"] for i in out["insights"])
    assert out["recommendations"][0]["text"] == partial["recommendations"][0]
    stats = out["claim_stats"]
    assert (stats["citation_retries"], stats["template_fallback_sections"], stats["uncited_sections"]) == (1, 3, 0)
    assert [i["where"] for i in out["claim_issues"] if i["type"] == "template_fallback"] == [
        "executive_summary", "insight 2", "insight 4"]
    # the counts reach the validation report, which is what the eval stores
    val = await ValidationAgent().run(dataclasses.replace(analysed, results={**analysed.results, "narrator": out}))
    assert val["claims"]["citation_retries"] == 1 and val["claims"]["template_fallback_sections"] == 3


async def test_a_failed_retry_fills_the_first_draft_from_the_template(analysed):
    tmpl = template_narrative(analysed)
    assert len(tmpl["insights"]) >= len(NO_FACTS["insights"])
    out, llm = await narrate(analysed, NO_FACTS, RuntimeError("model unloaded"))
    assert len(llm.calls) == 2 and out["method"] == "llm+template"
    assert out["executive_summary"]["template"] == tmpl["executive_summary"]
    assert [i["title"] for i in out["insights"]] == [t["title"] for t in tmpl["insights"][:4]]
    assert out["recommendations"][0]["text"] == NO_FACTS["recommendations"][0]
    assert out["claim_stats"]["template_fallback_sections"] == 5 and out["claim_stats"]["uncited_sections"] == 0


async def test_when_both_drafts_fall_short_the_one_citing_more_is_kept(analysed):
    a, b, c = collect_context(analysed)[1][:3]
    first = narrative("Revenue is broadly stable.", f"The first finding is {ref(a)}.",
                      f"The second finding is {ref(b)}.", f"The third finding is {ref(c)}.")
    out, llm = await narrate(analysed, first, NO_FACTS)
    assert len(llm.calls) == 2 and out["method"] == "llm+template"
    assert "left the executive summary without a fact placeholder" in llm.calls[1]["messages"][-1]["content"]
    assert out["executive_summary"]["template"] == template_narrative(analysed)["executive_summary"]
    assert written(out) == [i["text"] for i in first["insights"]]
    assert out["claim_stats"]["template_fallback_sections"] == 1 and out["claim_stats"]["uncited_sections"] == 0


async def test_without_a_template_the_draft_is_published_as_written(analysed, monkeypatch):
    def broken(ctx: AgentContext) -> dict[str, Any]:
        raise KeyError("forecast_total")

    monkeypatch.setattr(specialists, "template_narrative", broken)
    out, llm = await narrate(analysed, NO_FACTS, NO_FACTS)
    assert len(llm.calls) == 2 and out["method"] == "llm"
    assert written(out) == [i["text"] for i in NO_FACTS["insights"]]
    assert out["claim_stats"]["template_fallback_sections"] == 0 and out["claim_stats"]["uncited_sections"] == 5


def test_fill_from_template_keeps_what_it_cannot_replace():
    def cited(text: Any) -> list[str]:
        return PLACEHOLDER_RE.findall(str(text or ""))

    draft = narrative("No figure here.", "Plain words.", f"Told with {ref('F1')}.", "More plain words.")
    template = {"executive_summary": "A summary without facts.",
                "insights": [{"title": "Same finding", "text": f"Also {ref('F1')} and {ref('F2')}."},
                             {"title": "New finding", "text": f"Only {ref('F3')}."}]}
    out, filled = fill_from_template(draft, template, cited)
    assert out["executive_summary"] == "No figure here."  # the template summary cites nothing either
    assert [i["title"] for i in out["insights"]] == ["New finding", "Finding 2", "Finding 3"]  # none left for #3
    assert filled == ["insight 1"] and draft["insights"][0]["title"] == "Finding 1"  # the draft is unchanged
