"""Retrieval ablation: BM25 vs dense vs hybrid (RRF) vs hybrid + rerank vs full (with query expansion).

Questions are generated from the corpus itself, so every question has known relevant chunks
(e.g. the anomaly note for 2024-03-15 is the answer to "what happened on 2024-03-15?").
Optionally the LLM paraphrases them so lexical overlap is not a giveaway.
"""
from __future__ import annotations

import random
import statistics
import time
from dataclasses import dataclass
from typing import Any

from ..llm import LLM
from .corpus import Chunk
from .retriever import HybridRetriever


@dataclass
class EvalQuestion:
    question: str
    relevant: set[str]
    kind: str


def synthetic_questions(chunks: list[Chunk], max_per_kind: int = 12, seed: int = 7) -> list[EvalQuestion]:
    rng = random.Random(seed)
    by_kind: dict[str, list[EvalQuestion]] = {}

    def add(kind: str, q: str, rel: set[str]) -> None:
        by_kind.setdefault(kind, []).append(EvalQuestion(q, rel, kind))

    col_quality = {}
    for c in chunks:
        if c.kind == "quality" and c.meta.get("column"):
            col_quality.setdefault(c.meta["column"], set()).add(c.id)
    for c in chunks:
        if c.kind == "column":
            col = c.meta.get("column", "")
            add("column", f"what does the {col.replace('_', ' ')} field contain and how complete is it",
                {c.id} | col_quality.get(col, set()))
        elif c.kind == "anomaly" and c.meta.get("period"):
            same_day = {x.id for x in chunks if x.kind == "anomaly" and x.meta.get("period") == c.meta["period"]}
            add("anomaly", rng.choice(["what happened on {d}?", "why did the numbers look unusual on {d}",
                                       "explain the irregular day {d}"]).format(d=c.meta["period"]), same_day)
        elif c.kind == "kpi" and c.title.startswith("KPI: "):
            add("kpi", f"what is our {c.title[5:].lower()}", {c.id})
        elif c.kind == "segment":
            dim = c.meta.get("column", "")
            add("segment", f"which {dim.replace('_', ' ')} brings in the most", {c.id})
        elif c.kind == "forecast":
            q = ("which prediction model had the lowest error" if "comparison" in c.title
                 else "what do we expect for the coming periods")
            add("forecast", q, {c.id})
        elif c.kind == "whatif":
            add("whatif", f"scenario impact: {c.title.split(': ', 1)[-1]}", {c.id})
        elif c.kind == "method":
            add("method", f"how does the system handle {c.title.lower()}", {c.id})
        elif c.kind == "trend":
            t = c.title.lower()
            q = ("how did the latest month compare with the month before" if "month over month" in t else
                 "how does the latest month compare with the same month a year earlier" if "year over year" in t else
                 "is there a statistically significant long-term upward or downward trend")
            add("trend", q, {c.id})
    out: list[EvalQuestion] = []
    for qs in by_kind.values():
        rng.shuffle(qs)
        out += qs[:max_per_kind]
    return out


async def paraphrase(llm: LLM, questions: list[EvalQuestion]) -> list[EvalQuestion]:
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "string"}}},
              "required": ["items"]}
    out: list[EvalQuestion] = []
    for i in range(0, len(questions), 20):
        batch = questions[i:i + 20]
        try:
            res = await llm.chat_json([{"role": "system", "content": "Rewrite each question the way a busy manager "
                                        "would type it: different words, same meaning, keep dates and names. Return "
                                        "the same number of items in the same order."},
                                       {"role": "user", "content": "\n".join(f"{j + 1}. {q.question}"
                                                                             for j, q in enumerate(batch))}], schema)
            items = res.get("items") or []
            if len(items) != len(batch):
                raise ValueError("length mismatch")
            out += [EvalQuestion(str(t), q.relevant, q.kind) for t, q in zip(items, batch)]
        except Exception:
            out += batch
    return out


async def run_ablation(retriever: HybridRetriever, questions: list[EvalQuestion], modes: list[str],
                       ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for mode in modes:
        if mode in ("hybrid_rerank", "full") and retriever.reranker is None:
            continue
        hits_at = {k: 0 for k in ks}
        rr, lat = [], []
        per_kind: dict[str, list[float]] = {}
        for q in questions:
            t = time.perf_counter()
            res = await retriever.retrieve(q.question, k=10, mode=mode)
            lat.append((time.perf_counter() - t) * 1000)
            ids = [h.chunk.id for h in res.hits]
            rank = next((i + 1 for i, cid in enumerate(ids) if cid in q.relevant), None)
            for k in ks:
                hits_at[k] += int(rank is not None and rank <= k)
            rr.append(1 / rank if rank else 0.0)
            per_kind.setdefault(q.kind, []).append(1 / rank if rank else 0.0)
        n = max(1, len(questions))
        results[mode] = {**{f"recall@{k}": round(hits_at[k] / n, 4) for k in ks},
                         "mrr@10": round(sum(rr) / n, 4), "latency_ms_p50": round(statistics.median(lat), 1) if lat else 0,
                         "mrr_by_kind": {k: round(sum(v) / len(v), 3) for k, v in per_kind.items()}}
    return {"n_questions": len(questions), "embed_backend": retriever.embed_backend,
            "reranker": retriever.reranker is not None, "modes": results}
