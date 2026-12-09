"""Async DAG orchestrator.

profiling ──┬── quality ───┐
            ├── bi ────────┤
            ├── forecast ──┼── narrator ── validation
            ├── anomalies ─┤
            └── whatif ────┘
Independent agents run concurrently (threads for CPU/GPU work, asyncio for LLM calls).
A failing agent is recorded and the rest continue; the report says what is missing.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from ..engine import Engine
from ..facts import FactRegistry, to_jsonable
from ..gpu import gpu_stats, model_status
from .base import Agent, AgentContext, EventSink
from .specialists import ALL_AGENTS


def agent_catalog() -> list[dict[str, Any]]:
    return [{"name": a.name, "title": a.title, "description": a.description, "depends_on": list(a.depends_on),
             "uses_gpu": a.uses_gpu, "uses_llm": a.uses_llm} for a in ALL_AGENTS]


async def run_analysis(engine: Engine, ds_id: str, options: dict[str, Any] | None = None,
                       sink: EventSink | None = None, agents: list[Agent] | None = None) -> dict[str, Any]:
    options = dict(options or {})
    agents = agents or ALL_AGENTS
    t_start = time.perf_counter()
    profile = engine.profile(ds_id)
    df = await asyncio.to_thread(engine.dataframe, ds_id)
    llm_ok = False if options.get("no_llm") else await engine.llm.available()
    meta = engine.store.meta(ds_id)
    ctx = AgentContext(ds_id=ds_id, name=meta.get("name", ds_id), df=df, profile=profile, facts=FactRegistry(),
                       query=engine.query_fn(ds_id), settings=engine.settings, llm=engine.llm,
                       cleaning=engine.cleaning(ds_id), options=options, sink=sink, llm_ok=llm_ok)
    ctx.emit("orchestrator", "started", f"analysing {ctx.name}: {len(df):,} rows; LLM {'on' if llm_ok else 'off'}")
    done = {a.name: asyncio.Event() for a in agents}
    status: dict[str, dict[str, Any]] = {}
    timeout = float(options.get("agent_timeout", 900))

    async def run_one(agent: Agent) -> None:
        for dep in agent.depends_on:
            if dep in done:
                await done[dep].wait()
        ctx.emit(agent.name, "started", agent.title)
        t = time.perf_counter()
        try:
            ctx.results[agent.name] = await asyncio.wait_for(agent.run(ctx), timeout=timeout)
            st = {"status": "done"}
        except Exception as e:  # one agent failing never sinks the run
            ctx.results[agent.name] = {"error": f"{type(e).__name__}: {e}"}
            st = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        st["duration_ms"] = round((time.perf_counter() - t) * 1000, 1)
        st["title"] = agent.title
        status[agent.name] = st
        ctx.emit(agent.name, st["status"], agent.title, duration_ms=st["duration_ms"], error=st.get("error"))
        done[agent.name].set()

    await asyncio.gather(*(run_one(a) for a in agents))
    r = ctx.results
    nar = r.get("narrator") or {}
    report = {
        "dataset_id": ds_id, "name": ctx.name, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": profile.to_dict(), "cleaning": ctx.cleaning,
        "quality": r.get("quality"), "bi": {k: v for k, v in (r.get("bi") or {}).items() if k != "charts"},
        "charts": (r.get("bi") or {}).get("charts", []), "forecast": r.get("forecast"),
        "anomalies": r.get("anomalies"), "whatif": (r.get("whatif") or {}).get("scenarios", []),
        "executive_summary": nar.get("executive_summary"), "insights": nar.get("insights", []),
        "recommendations": nar.get("recommendations", []), "narrative_method": nar.get("method"),
        "enrichment": nar.get("enrichment"), "validation": r.get("validation"),
        "facts": ctx.facts.to_dict(), "agents": status, "options": options, "llm_used": llm_ok,
        "runtime": {"total_seconds": round(time.perf_counter() - t_start, 2), "gpu": gpu_stats(),
                    "models": model_status(), "llm": getattr(engine.llm, "stats", None)},
    }
    report = to_jsonable(report)
    ctx.emit("orchestrator", "done", f"finished in {report['runtime']['total_seconds']}s")
    if options.get("cache", True):
        await asyncio.to_thread(engine.save_cache, ds_id, "analysis", {"options": _cache_opts(options)}, report)
        await asyncio.to_thread(engine.store.save_json, ds_id, "analysis_latest", report)
    return report


def _cache_opts(options: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in options.items() if k not in ("cache", "agent_timeout")}


def cached_analysis(engine: Engine, ds_id: str, options: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The cached report for these options, or the latest report of any kind when options is None."""
    if options is None:
        return engine.store.load_json(ds_id, "analysis_latest")
    return engine.cached(ds_id, "analysis", {"options": _cache_opts(options)})
