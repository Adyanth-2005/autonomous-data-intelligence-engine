"""Question answering over a dataset: routing + guarded SQL + hybrid RAG + verified generation.

route ── "sql"     -> NL2SQL only (exact numbers straight from DuckDB)
      ── "insight" -> hybrid RAG over the analysis report (anomalies, forecasts, KPIs ...)
      ── "method"  -> hybrid RAG over the methodology notes ("how was MAE computed?")
      ── "mixed"   -> both, fused into one answer
Low retrieval confidence with no SQL result -> abstain instead of guessing (corrective RAG).
Answers carry citations and use fact placeholders, checked and rendered by validation.py.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

import numpy as np

from .agents.orchestrator import cached_analysis, run_analysis
from .engine import Engine
from .facts import FactRegistry, format_value, to_jsonable
from .gpu import load_reranker
from .llm import generation_summary, hash_embed, recording_calls
from .nl2sql import NL2SQL, policy_check
from .rag.corpus import Chunk, build_corpus
from .rag.retriever import HybridRetriever
from .validation import check_narrative, numbers_in, publish

log = logging.getLogger(__name__)
ABSTAIN_THRESHOLD = 0.08          # cross-encoder relevance below this = nothing relevant retrieved
LEXICAL_ABSTAIN_THRESHOLD = 0.34  # no cross-encoder: under a third of the question's (IDF-weighted) terms found
CACHE_SIMILARITY = 0.96

METHOD_RE = re.compile(r"\b(how (did|do|does|was|were|is|are) (you|we|it|the|this)\b.*\b(calculat|comput|measur|detect|"
                       r"forecast|model|estimat|validat|chos|select|pick)|methodolog|what (is|are) (mae|rmse|mase|smape|"
                       r"rrf|bm25|stl|hyde|reranking|isolation forest)|how .* works?\b|which models?\b)", re.I)
INSIGHT_RE = re.compile(r"\b(why|anomal\w*|unusual|spike\w*|drop\w*|dip|outlier\w*|forecast\w*|predict\w*|projection|"
                        r"trend\w*|risk\w*|recommend\w*|driver\w*|explain\w*|quality|issue\w*|missing|duplicate\w*|"
                        r"what[- ]if|scenario\w*|insight\w*|summar\w*|kpis?|health|concern\w*|should|happen\w*)\b", re.I)
# The question form of a method question ("how did you calculate ..."): it says what kind of answer is wanted, not
# what it is about, so it is left out when measuring how much of the question the methodology notes cover.
METHOD_FORM_RE = re.compile(r"\b(calculat\w*|comput\w*|measur\w*|determin\w*|estimat\w*|evaluat\w*|deriv\w*|"
                            r"obtain\w*|work\w*|done|made|get|got|chos\w*|choos\w*|select\w*|pick\w*|method\w*|"
                            r"explain\w*|tell|me|us)\b", re.I)
SQL_RE = re.compile(r"\b(total|sum|average|avg|mean|count|how many|number of|top \d+|bottom \d+|list|show|which|"
                    r"max(imum)?|min(imum)?|highest|lowest|per|by|breakdown|compare|between|in (19|20)\d\d)\b", re.I)

ANSWER_SCHEMA = {"type": "object",
                 "properties": {"answer": {"type": "string"},
                                "citations": {"type": "array", "items": {"type": "string"}},
                                "confidence": {"type": "string", "enum": ["high", "medium", "low"]}},
                 "required": ["answer", "citations", "confidence"]}
ANSWER_SYSTEM = """You answer business questions about a dataset using ONLY the evidence provided.
- Cite evidence ids in square brackets, e.g. [C3] or [SQL].
- NEVER type a number. Every value in the evidence is shown like "92,437 [F45]": write it as {{F45}}.
  Dates (2024-03-15) may be written normally.
- If the evidence does not answer the question, say so plainly instead of guessing.
- Drivers and correlations are associations, not proven causes. Forecasts are estimates.
Keep the answer under 150 words."""


def route_question(question: str) -> str:
    if METHOD_RE.search(question):
        return "method"
    ins, sq = bool(INSIGHT_RE.search(question)), bool(SQL_RE.search(question))
    if ins and not sq:
        return "insight"
    if sq and not ins:
        return "sql"
    return "mixed"


TAGGED_VALUE_RE = re.compile(r"\S+ \[F\d+\]")  # "92,437 [F45]": a fact value, checked as that fact


def quoted_numbers(question: str, evidence: list[Chunk]) -> set[float]:
    """Numbers an answer may repeat as quotes: those in the question and those printed in the evidence it was given
    (profile statistics, settings such as the 80% interval, document text). Values tagged with a fact id are left
    out, so a typed fact value is still matched to its fact and verified rather than waved through as a quote."""
    return numbers_in(question).union(*(numbers_in(TAGGED_VALUE_RE.sub(" ", c.text)) for c in evidence))


class AskService:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._retrievers: dict[tuple[str, str], HybridRetriever] = {}
        self._cache: dict[tuple[str, str], list[tuple[np.ndarray, dict[str, Any]]]] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ setup
    async def report(self, ds_id: str) -> dict[str, Any]:
        rep = cached_analysis(self.engine, ds_id)
        if rep is None:
            rep = await run_analysis(self.engine, ds_id)
        return rep

    def documents(self, ds_id: str) -> list[dict[str, str]]:
        return self.engine.store.load_json(ds_id, "documents") or []

    def add_document(self, ds_id: str, name: str, text: str) -> int:
        docs = self.documents(ds_id)
        docs.append({"name": name, "text": text})
        self.engine.store.save_json(ds_id, "documents", docs)
        self._retrievers = {k: v for k, v in self._retrievers.items() if k[0] != ds_id}
        return len(docs)

    async def retriever(self, ds_id: str, report: dict[str, Any]) -> HybridRetriever:
        key = (ds_id, f"{report.get('generated_at')}|{len(self.documents(ds_id))}")
        async with self._lock:
            if key not in self._retrievers:
                chunks = build_corpus(report, self.documents(ds_id))
                reranker = await asyncio.to_thread(load_reranker, self.engine.settings)
                self._retrievers[key] = await HybridRetriever(chunks, self.engine.llm, reranker).build()
            return self._retrievers[key]

    # ------------------------------------------------------------------ semantic cache
    async def _embed_q(self, retriever: HybridRetriever, q: str) -> np.ndarray:
        if retriever.embed_backend == "ollama":
            return (await self.engine.llm.embed([q], kind="query"))[0]
        return hash_embed([q])[0]

    def _cache_get(self, key: tuple[str, str], vec: np.ndarray) -> dict[str, Any] | None:
        for v, ans in self._cache.get(key, []):
            if float(np.dot(v, vec)) >= CACHE_SIMILARITY:
                return ans
        return None

    # ------------------------------------------------------------------ main entry
    async def ask(self, ds_id: str, question: str, route: str | None = None, mode: str | None = None,
                  use_cache: bool = True) -> dict[str, Any]:
        """The answer, with what the language model did for it (model, GPU share, tokens, speed)."""
        with recording_calls() as calls:
            out = await self._ask(ds_id, question, route, mode, use_cache)
        return {**out, "generation": await generation_summary(self.engine.llm, calls)}

    async def _ask(self, ds_id: str, question: str, route: str | None, mode: str | None,
                   use_cache: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        # policy first, on every route: a prompt-injection or file/credential request never reaches retrieval or the LLM
        reason = policy_check(question, self.engine.profile(ds_id))
        if reason:
            return {"question": question, "route": "policy", "cached": False, "abstained": False, "refused": True,
                    "answer": reason, "confidence": "high", "citations": [],
                    "sql": {"status": "refused", "method": "policy", "message": reason},
                    "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
        report = await self.report(ds_id)
        facts = FactRegistry.from_dict(report.get("facts") or {})
        retr = await self.retriever(ds_id, report)
        llm_ok = await self.engine.llm.available()
        ckey = (ds_id, str(report.get("generated_at")))
        qvec = await self._embed_q(retr, question)
        if use_cache and (hit := self._cache_get(ckey, qvec)) is not None:
            return {**hit, "cached": True, "question": question,
                    "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}

        route = route or route_question(question)
        out: dict[str, Any] = {"question": question, "route": route, "cached": False, "abstained": False}
        evidence: list[Chunk] = []
        sql_res = None
        if route in ("sql", "mixed"):
            profile = self.engine.profile(ds_id)
            schema = self.engine.store.schema(ds_id)
            allowed = {t: {c for c, _ in cols} for t, cols in schema.items() if t in self.engine.analysis_tables(ds_id)}
            nl = NL2SQL(self.engine.store, ds_id, profile, allowed, self.engine.llm if llm_ok else None,
                        self.engine.settings.sql_max_rows, self.engine.settings.sql_timeout_s,
                        self.engine.settings.store_dir / "audit_sql.jsonl")
            sql_res = await nl.ask(question, facts)
            out["sql"] = sql_res.to_dict()
            if sql_res.status == "refused":
                out.update(answer=sql_res.message, confidence="high", citations=[],
                           timings_ms={"total": round((time.perf_counter() - t0) * 1000, 1)})
                return to_jsonable(out)
            if sql_res.status == "ok":
                evidence.append(self._sql_chunk(sql_res, facts))
        retrieval = None
        if route != "sql" or not evidence:
            retrieval = await retr.retrieve(question, k=6, mode=mode or ("full" if llm_ok else "hybrid_rerank"),
                                            coverage_query=METHOD_FORM_RE.sub(" ", question) if route == "method"
                                            else None)
            out["retrieval"] = retrieval.to_dict()
            if route == "method":
                evidence += [h.chunk for h in retrieval.hits if h.chunk.kind == "method"][:4] or \
                            [h.chunk for h in retrieval.hits[:4]]
            else:
                evidence += [h.chunk for h in retrieval.hits]
        threshold = ABSTAIN_THRESHOLD if retrieval and retrieval.confidence_source == "rerank" \
            else LEXICAL_ABSTAIN_THRESHOLD
        if not any(c.kind == "sql_result" for c in evidence) and retrieval is not None and \
                retrieval.confidence < threshold:
            out.update(abstained=True, confidence="low", citations=[],
                       answer="I could not find evidence for this in the dataset or its analysis, so I won't guess. "
                              "Closest topics: " + "; ".join(h.chunk.title for h in retrieval.hits[:3]) + ".")
        else:
            answer_t, citations, conf = await self._generate(question, evidence, facts, llm_ok)
            # A number is accepted when it is a verified fact (a placeholder, or a typed value matched to its fact) or a
            # verbatim quote of the question or the evidence; any other number is replaced by [unverified].
            chk = check_narrative(answer_t, facts, quoted_numbers(question, evidence))
            out.update(answer=publish(chk.text, facts), answer_template=chk.text, citations=citations,
                       confidence=conf, claim_check=chk.to_dict(),
                       evidence=[{"id": c.id, "kind": c.kind, "title": c.title} for c in evidence])
        out["timings_ms"] = {"total": round((time.perf_counter() - t0) * 1000, 1),
                             **(retrieval.timings_ms if retrieval else {})}
        out = to_jsonable(out)
        if use_cache:
            self._cache.setdefault(ckey, []).append((qvec, out))
        return out

    @staticmethod
    def _sql_chunk(res: Any, facts: FactRegistry) -> Chunk:
        fid_iter = iter(res.fact_ids)
        lines = [" | ".join(res.columns)]
        cells_out: list[list[str]] = []
        for row in res.rows[:15]:
            cells = []
            for v in row:
                f = facts.get(next(fid_iter, "")) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                cells.append(f"{format_value(f.value, f.unit)} [{f.id}]" if f is not None else str(v))
            cells_out.append(cells)
            lines.append(" | ".join(cells))
        text = (f"Query: {res.sql}\nWhat it computes: {res.explanation}\nRows returned: {res.row_count}"
                + (" (truncated)" if res.truncated else "") + "\n" + "\n".join(lines))
        return Chunk("SQL", "sql_result", "Live SQL result", text, "[live query]", list(res.fact_ids),
                     meta={"columns": list(res.columns), "cells": cells_out, "row_count": res.row_count,
                           "explanation": res.explanation})

    @staticmethod
    def _detag(text: str, facts: FactRegistry) -> str:
        """'92,437 [F45]' -> '{{F45}}': the value is then rendered from the fact itself, never re-typed."""
        for fid in set(re.findall(r"\[(F\d+)\]", text)):
            f = facts.get(fid)
            if f is not None:
                text = text.replace(f"{format_value(f.value, f.unit)} [{fid}]", "{{" + fid + "}}")
        return re.sub(r" \[F\d+\]", "", text)  # a value written differently keeps its number; the checker decides

    def _extractive(self, evidence: list[Chunk], facts: FactRegistry) -> str:
        """Answer without an LLM: the best evidence verbatim, with values as fact placeholders."""
        parts = []
        for c in evidence[:2]:
            if c.kind == "sql_result":
                cols, rows = c.meta.get("columns", []), c.meta.get("cells", [])
                if len(rows) == 1:
                    body = "; ".join(f"{col} = {self._detag(v, facts)}" for col, v in zip(cols, rows[0]))
                else:
                    body = "; ".join(
                        ", ".join(v for v in r if "[F" not in v) + ": "
                        + ", ".join(f"{col} {self._detag(v, facts)}" for col, v in zip(cols, r) if "[F" in v)
                        for r in rows[:10])
                n = c.meta.get("row_count", len(rows))
                parts.append(f"From a read-only SQL query ({c.meta.get('explanation') or 'result'}"
                             f"{f', first 10 of {n} rows' if n > 10 else ''}): {body}.")
            else:
                text = self._detag(c.text, facts).strip()
                parts.append(f"{c.title}: {text[:1].upper() + text[1:]}")
        return "\n\n".join(parts)

    async def _generate(self, question: str, evidence: list[Chunk], facts: FactRegistry, llm_ok: bool
                        ) -> tuple[str, list[str], str]:
        if not evidence:
            return "No evidence was found for this question.", [], "low"
        if llm_ok:
            ev_text = "\n\n".join(f"[{c.id}] ({c.kind}) {c.title}\n{c.text}" for c in evidence)
            try:
                out = await self.engine.llm.chat_json(
                    [{"role": "system", "content": ANSWER_SYSTEM},
                     {"role": "user", "content": f"EVIDENCE:\n{ev_text}\n\nQUESTION: {question}"}], ANSWER_SCHEMA)
                ans = str(out.get("answer", ""))  # [F12] tags are resolved by check_narrative (value or citation)
                valid = {c.id for c in evidence}
                cites = [c for c in out.get("citations", []) if str(c).strip("[]") in valid]
                return ans, [str(c).strip("[]") for c in cites], str(out.get("confidence", "medium"))
            except Exception as e:
                log.warning("answer generation failed, falling back to extractive answer: %s", e)
        return self._extractive(evidence, facts)[:1500], [c.id for c in evidence[:2]], "medium"
