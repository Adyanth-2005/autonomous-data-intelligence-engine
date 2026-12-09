"""REST API (FastAPI).

Run:  uvicorn dataintel.api:app --port 8000      Docs: http://localhost:8000/docs
Long analyses run as background jobs with progress events (poll /jobs/{id} or stream
/jobs/{id}/events as Server-Sent Events). Results are cached per dataset and parameters.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .agents import agent_catalog, cached_analysis, run_analysis
from .anomaly import run_anomaly_detection
from .ask import AskService
from .assistant import MAX_IMAGES, AssistantService
from .engine import Engine, get_engine
from .errors import DataIntelError, JobNotFoundError, SQLRejectedError
from .facts import Filter, FactRegistry, to_jsonable
from .forecasting import run_forecast
from .gpu import cuda_available, gpu_stats, load_chronos, model_status, start_sampler, warm_reranker
from .kpi import run_bi
from .nl2sql import NL2SQL
from .quality import assess_quality
from .sql_guard import check_sql
from .timeseries import build_series
from .viz import recommend_charts
from .whatif import Change, simulate

log = logging.getLogger("dataintel.api")


# --------------------------------------------------------------------------- jobs

@dataclass
class Job:
    id: str
    dataset_id: str
    kind: str
    status: str = "queued"  # queued | running | done | failed
    created: float = field(default_factory=time.time)
    finished: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    task: asyncio.Task[Any] | None = None

    def summary(self, with_result: bool = False) -> dict[str, Any]:
        d = {"job_id": self.id, "dataset_id": self.dataset_id, "kind": self.kind, "status": self.status,
             "created": self.created, "finished": self.finished, "error": self.error, "events": self.events[-50:]}
        if with_result and self.status == "done":
            d["result"] = self.result
        return d


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}

    def start(self, dataset_id: str, kind: str, coro_factory: Any) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], dataset_id=dataset_id, kind=kind)
        self.jobs[job.id] = job

        def sink(event: dict[str, Any]) -> None:
            job.events.append(event)

        async def runner() -> None:
            job.status = "running"
            try:
                job.result = await coro_factory(sink)
                job.status = "done"
            except Exception as e:
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                log.exception("job %s failed", job.id)
            finally:
                job.finished = time.time()

        job.task = asyncio.create_task(runner())
        return job

    def get(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise JobNotFoundError(f"job {job_id!r} not found")
        return self.jobs[job_id]


# --------------------------------------------------------------------------- app

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = get_engine()
    app.state.engine = engine
    app.state.jobs = JobManager()
    app.state.ask = AskService(engine)
    app.state.assistant = AssistantService(engine, app.state.ask)
    start_sampler()  # GPU load five times a second, for the recent peak and mean (no-op without an NVIDIA GPU)
    if os.environ.get("DIE_WARMUP", "1") == "1":
        app.state.warmup = asyncio.create_task(_warmup(engine))
    yield
    if hasattr(engine.llm, "aclose"):
        await engine.llm.aclose()
    engine.store.close()


async def _warmup(engine: Engine) -> None:
    """Load GPU models and the LLM in the background so the first request is fast."""
    try:
        await asyncio.to_thread(warm_reranker, engine.settings)  # load, then one batch: CUDA's first-call setup
        await asyncio.to_thread(load_chronos, engine.settings)
        if await engine.llm.available():
            await engine.llm.load()
            try:  # the first screenshot after a load is slow; take that wait here instead of a visitor
                await engine.llm.warm_vision()
            except DataIntelError as e:  # a model without vision: screenshots are then refused by Ollama anyway
                log.info("vision warm-up skipped: %s", e)
        log.info("warm-up complete: %s", model_status())
    except Exception as e:  # warm-up is best effort
        log.warning("warm-up failed: %s", e)


app = FastAPI(title="Autonomous Data Intelligence Engine", version=__version__, lifespan=lifespan,
              description="Multi-agent BI, forecasting, anomaly detection, what-if, guarded NL-to-SQL and hybrid RAG. "
                          "Every number is traceable to a dataset computation.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(DataIntelError)
async def _known_error(request: Request, exc: DataIntelError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(Exception)
async def _unknown_error(request: Request, exc: Exception) -> JSONResponse:
    ref = uuid.uuid4().hex[:8]
    log.error("unhandled error %s on %s: %s\n%s", ref, request.url.path, exc, traceback.format_exc())
    return JSONResponse(status_code=500, content={"error": "internal_error", "message": "unexpected error",
                                                  "details": {"reference": ref}})


def _engine(request: Request) -> Engine:
    return request.app.state.engine


def _context(engine: Engine, ds_id: str) -> tuple[Any, Any, Any]:
    profile = engine.profile(ds_id)
    return profile, engine.dataframe(ds_id), engine.query_fn(ds_id)


def _facts_out(facts: FactRegistry) -> dict[str, Any]:
    return {fid: {k: v for k, v in f.items() if k != "evidence"} for fid, f in facts.to_dict().items()}


# --------------------------------------------------------------------------- request models

class ForecastRequest(BaseModel):
    measure: str | None = None
    horizon: int | None = Field(None, ge=1, le=366)
    use_chronos: bool = True


class AnomalyRequest(BaseModel):
    z_threshold: float = Field(3.5, ge=2.0, le=10.0)


class ChangeModel(BaseModel):
    column: str
    pct: float = Field(..., ge=-95, le=500)


class FilterModel(BaseModel):
    column: str
    op: str = "="
    value: Any


class WhatIfRequest(BaseModel):
    changes: list[ChangeModel] = Field(..., min_length=1, max_length=5)
    target: str | None = None
    filters: list[FilterModel] = []


class AnalyzeRequest(BaseModel):
    no_llm: bool = False
    horizon: int | None = None
    forecast_measure: str | None = None
    refresh: bool = False


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    route: str | None = Field(None, pattern="^(sql|insight|method|mixed)$")
    mode: str | None = Field(None, pattern="^(bm25|dense|hybrid|hybrid_rerank|full)$")


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=4000)


class AssistantRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    dataset_id: str | None = Field(None, max_length=200)
    view: str | None = Field(None, max_length=40, description="the view the visitor has open, e.g. 'Forecast'")
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES,
                              description="base64 PNG or JPEG screenshots, at most 6 MB each")
    history: list[ChatTurn] = Field(default_factory=list, max_length=12)


class RawSQLRequest(BaseModel):
    sql: str = Field(..., min_length=6, max_length=20000)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: str = Field("hybrid_rerank", pattern="^(bm25|dense|hybrid|hybrid_rerank|full)$")
    k: int = Field(6, ge=1, le=30)


# --------------------------------------------------------------------------- system

@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health", tags=["system"])
async def health(request: Request) -> dict[str, Any]:
    engine = _engine(request)
    return {"status": "ok", "version": __version__, "profile": engine.settings.profile,
            "llm_available": await engine.llm.available(), "llm_model": engine.settings.llm_model,
            "cuda": cuda_available(), "datasets": len(engine.list_datasets())}


@app.get("/system/gpu", tags=["system"])
async def system_gpu(request: Request) -> dict[str, Any]:
    return {"gpu": gpu_stats(), "models": model_status(), "llm": getattr(_engine(request).llm, "stats", None)}


@app.get("/agents", tags=["system"])
async def agents() -> list[dict[str, Any]]:
    return agent_catalog()


# --------------------------------------------------------------------------- datasets

@app.post("/datasets", status_code=201, tags=["datasets"])
async def upload_dataset(request: Request, file: UploadFile = File(...), name: str | None = Form(None)) -> dict[str, Any]:
    engine = _engine(request)
    data = await file.read()
    if len(data) > engine.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file larger than {engine.settings.max_upload_mb} MB")
    meta = await asyncio.to_thread(engine.ingest_bytes, data, file.filename or "upload.csv", name)
    return meta


@app.get("/datasets", tags=["datasets"])
async def list_datasets(request: Request, all_versions: bool = False) -> list[dict[str, Any]]:
    """Stored datasets. Copies built by an older pipeline version are kept but listed only with all_versions=true."""
    return _engine(request).list_datasets(include_superseded=all_versions)


@app.get("/datasets/{ds_id}", tags=["datasets"])
async def get_dataset(request: Request, ds_id: str) -> dict[str, Any]:
    engine = _engine(request)
    # whether a report exists, without reading it (the latest report is a few hundred KB of JSON)
    return {**engine.store.meta(ds_id), "cleaning": engine.cleaning(ds_id),
            "has_report": engine.store.has_json(ds_id, "analysis_latest")}


@app.get("/datasets/{ds_id}/profile", tags=["datasets"])
async def get_profile(request: Request, ds_id: str) -> dict[str, Any]:
    return _engine(request).profile(ds_id).to_dict()


@app.get("/datasets/{ds_id}/preview", tags=["datasets"])
async def preview(request: Request, ds_id: str, rows: int = 50) -> dict[str, Any]:
    df = _engine(request).dataframe(ds_id).head(max(1, min(rows, 500)))
    return {"columns": list(map(str, df.columns)), "rows": to_jsonable(df.astype(object).values.tolist())}


# --------------------------------------------------------------------------- analytics modules

async def _cached_call(engine: Engine, ds_id: str, kind: str, params: dict[str, Any], fn: Any) -> dict[str, Any]:
    hit = engine.cached(ds_id, kind, params)
    if hit is not None:
        return {**hit, "cached": True}
    out = to_jsonable(await fn())
    await asyncio.to_thread(engine.save_cache, ds_id, kind, params, out)
    return {**out, "cached": False}


@app.get("/datasets/{ds_id}/quality", tags=["analytics"])
async def quality(request: Request, ds_id: str) -> dict[str, Any]:
    engine = _engine(request)

    async def run() -> dict[str, Any]:
        profile, df, _ = _context(engine, ds_id)
        facts = FactRegistry()
        rep = await asyncio.to_thread(assess_quality, df, profile, facts, None, engine.cleaning(ds_id))
        return {"report": rep.to_dict(), "facts": _facts_out(facts)}

    return await _cached_call(engine, ds_id, "quality", {}, run)


@app.get("/datasets/{ds_id}/kpis", tags=["analytics"])
async def kpis(request: Request, ds_id: str, llm: bool = True) -> dict[str, Any]:
    engine = _engine(request)

    async def run() -> dict[str, Any]:
        profile, df, query = _context(engine, ds_id)
        facts = FactRegistry()
        use = engine.llm if llm and await engine.llm.available() else None
        bi = await run_bi(query, df, profile, facts, use)
        return {"report": bi.to_dict(), "facts": _facts_out(facts)}

    return await _cached_call(engine, ds_id, "kpis", {"llm": llm}, run)


@app.get("/datasets/{ds_id}/visualizations", tags=["analytics"])
async def visualizations(request: Request, ds_id: str, max_charts: int = 8) -> list[dict[str, Any]]:
    return [c.to_dict() for c in recommend_charts(_engine(request).profile(ds_id), max_charts)]


@app.get("/datasets/{ds_id}/visualizations/{index}/data", tags=["analytics"])
async def visualization_data(request: Request, ds_id: str, index: int) -> dict[str, Any]:
    engine = _engine(request)
    charts = recommend_charts(engine.profile(ds_id), 20)
    if not 0 <= index < len(charts):
        raise HTTPException(404, "chart not found")
    df = await asyncio.to_thread(engine.query_fn(ds_id), charts[index].sql)
    return {"chart": charts[index].to_dict(), "columns": list(map(str, df.columns)),
            "rows": to_jsonable(df.astype(object).values.tolist())}


@app.post("/datasets/{ds_id}/forecast", tags=["analytics"])
async def forecast(request: Request, ds_id: str, body: ForecastRequest) -> dict[str, Any]:
    engine = _engine(request)

    async def run() -> dict[str, Any]:
        profile, _, query = _context(engine, ds_id)
        measure = body.measure or profile.primary_measure
        if body.measure and body.measure not in profile.measures:
            raise HTTPException(422, f"{body.measure!r} is not a numeric measure; choose from {profile.measures}")
        series = await asyncio.to_thread(build_series, query, profile, measure, "sum" if measure else "count")
        if series is None:
            raise HTTPException(422, "no usable time column for forecasting")
        facts = FactRegistry()
        res = await asyncio.to_thread(run_forecast, series, profile, engine.settings, facts, body.horizon, None,
                                      body.use_chronos and engine.settings.foundation_forecaster_enabled)
        return {"result": res.to_dict(), "facts": _facts_out(facts)}

    return await _cached_call(engine, ds_id, "forecast", body.model_dump(), run)


@app.post("/datasets/{ds_id}/anomalies", tags=["analytics"])
async def anomalies(request: Request, ds_id: str, body: AnomalyRequest) -> dict[str, Any]:
    engine = _engine(request)

    async def run() -> dict[str, Any]:
        profile, df, query = _context(engine, ds_id)
        facts = FactRegistry()
        rep = await asyncio.to_thread(run_anomaly_detection, query, df, profile, facts, body.z_threshold)
        return {"result": rep.to_dict(), "facts": _facts_out(facts)}

    return await _cached_call(engine, ds_id, "anomalies", body.model_dump(), run)


@app.post("/datasets/{ds_id}/whatif", tags=["analytics"])
async def whatif(request: Request, ds_id: str, body: WhatIfRequest) -> dict[str, Any]:
    engine = _engine(request)
    profile, df, _ = _context(engine, ds_id)
    facts = FactRegistry()
    filters = [Filter(f.column, f.op, f.value) for f in body.filters] or None
    try:
        res = await asyncio.to_thread(simulate, df, profile, [Change(c.column, c.pct) for c in body.changes],
                                      engine.settings, body.target, filters, facts)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"result": res.to_dict(), "facts": _facts_out(facts)}


# --------------------------------------------------------------------------- multi-agent analysis

@app.post("/datasets/{ds_id}/analyze", status_code=202, tags=["agents"])
async def analyze(request: Request, ds_id: str, body: AnalyzeRequest | None = None) -> dict[str, Any]:
    engine = _engine(request)
    engine.store.require(ds_id)
    body = body or AnalyzeRequest()
    options = {k: v for k, v in body.model_dump().items() if k != "refresh" and v not in (None, False)}
    if not body.refresh and (hit := cached_analysis(engine, ds_id, options)) is not None:
        return {"job_id": None, "status": "done", "cached": True, "result": hit}
    job = request.app.state.jobs.start(ds_id, "analysis",
                                       lambda sink: run_analysis(engine, ds_id, options, sink))
    return {"job_id": job.id, "status": job.status, "cached": False}


@app.get("/jobs/{job_id}", tags=["agents"])
async def job_status(request: Request, job_id: str, include_result: bool = True) -> dict[str, Any]:
    return request.app.state.jobs.get(job_id).summary(with_result=include_result)


@app.get("/jobs/{job_id}/events", tags=["agents"])
async def job_events(request: Request, job_id: str) -> StreamingResponse:
    job = request.app.state.jobs.get(job_id)

    async def stream() -> AsyncIterator[str]:
        sent = 0
        while True:
            while sent < len(job.events):
                yield f"data: {json.dumps(to_jsonable(job.events[sent]))}\n\n"
                sent += 1
            if job.status in ("done", "failed"):
                yield f"event: end\ndata: {json.dumps({'status': job.status, 'error': job.error})}\n\n"
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/datasets/{ds_id}/report", tags=["agents"])
async def report(request: Request, ds_id: str) -> dict[str, Any]:
    rep = cached_analysis(_engine(request), ds_id)
    if rep is None:
        raise HTTPException(404, "no analysis yet: POST /datasets/{id}/analyze first")
    return rep


@app.get("/datasets/{ds_id}/facts/{fact_id}", tags=["agents"])
async def fact(request: Request, ds_id: str, fact_id: str) -> dict[str, Any]:
    rep = cached_analysis(_engine(request), ds_id)
    if rep is None or fact_id not in (rep.get("facts") or {}):
        raise HTTPException(404, f"fact {fact_id} not found in the latest report")
    return rep["facts"][fact_id]


# --------------------------------------------------------------------------- NL2SQL, RAG, Q&A

def _allowed(engine: Engine, ds_id: str) -> dict[str, set[str]]:
    schema = engine.store.schema(ds_id)
    tables = set(engine.analysis_tables(ds_id))
    return {t: {c for c, _ in cols} for t, cols in schema.items() if t in tables}


@app.post("/datasets/{ds_id}/sql", tags=["query"])
async def nl_sql(request: Request, ds_id: str, body: QuestionRequest) -> dict[str, Any]:
    engine = _engine(request)
    llm = engine.llm if await engine.llm.available() else None
    nl = NL2SQL(engine.store, ds_id, engine.profile(ds_id), _allowed(engine, ds_id), llm,
                engine.settings.sql_max_rows, engine.settings.sql_timeout_s, engine.settings.store_dir / "audit_sql.jsonl")
    facts = FactRegistry()
    res = await nl.ask(body.question, facts)
    return {**res.to_dict(), "facts": _facts_out(facts)}


@app.post("/datasets/{ds_id}/sql/raw", tags=["query"])
async def raw_sql(request: Request, ds_id: str, body: RawSQLRequest) -> dict[str, Any]:
    engine = _engine(request)
    guard = check_sql(body.sql, _allowed(engine, ds_id), engine.settings.sql_max_rows)
    if not guard.ok:
        raise SQLRejectedError(guard.reason, details={"code": guard.code, "suggestions": guard.suggestions})
    df = await asyncio.to_thread(engine.store.query, ds_id, guard.sql, None, engine.settings.sql_timeout_s)
    return {"sql": guard.sql, "columns": list(map(str, df.columns)), "rows": to_jsonable(df.astype(object).values.tolist()),
            "row_count": len(df), "limited": guard.limited}


@app.post("/datasets/{ds_id}/ask", tags=["query"])
async def ask(request: Request, ds_id: str, body: QuestionRequest) -> dict[str, Any]:
    return await request.app.state.ask.ask(ds_id, body.question, body.route, body.mode)


@app.post("/assistant", tags=["query"])
async def assistant(request: Request, body: AssistantRequest) -> dict[str, Any]:
    """The page guide: explains anything in the app from a question and optional screenshots (qwen3.8 reads images).
    Numbers are checked against the dataset's facts; questions that need a new calculation go to /ask's guarded SQL."""
    return await request.app.state.assistant.answer(body.question, body.dataset_id, body.view, body.images,
                                                    [t.model_dump() for t in body.history])


@app.post("/datasets/{ds_id}/rag/search", tags=["query"])
async def rag_search(request: Request, ds_id: str, body: SearchRequest) -> dict[str, Any]:
    svc: AskService = request.app.state.ask
    rep = await svc.report(ds_id)
    retr = await svc.retriever(ds_id, rep)
    res = await retr.retrieve(body.query, k=body.k, mode=body.mode)
    return res.to_dict()


@app.post("/datasets/{ds_id}/documents", status_code=201, tags=["query"])
async def add_document(request: Request, ds_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    engine = _engine(request)
    engine.store.require(ds_id)
    text = (await file.read()).decode("utf-8", errors="replace")
    if not text.strip():
        raise HTTPException(422, "empty document")
    n = request.app.state.ask.add_document(ds_id, file.filename or "document", text[:500_000])
    return {"documents": n}


@app.get("/datasets/{ds_id}/audit", tags=["query"])
async def audit(request: Request, ds_id: str, limit: int = 50) -> list[dict[str, Any]]:
    path = _engine(request).settings.store_dir / "audit_sql.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("dataset") == ds_id][-max(1, min(limit, 500)):]
