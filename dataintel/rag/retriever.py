"""Advanced hybrid retrieval.

  query ─┬─ multi-query rewrites (LLM) ─┐
         └─ HyDE hypothetical answer ───┤
                                        ├─ BM25 (lexical)  ─┐
                                        └─ dense (nomic-embed on GPU) ─┴─ Reciprocal Rank Fusion (k=60)
                                                                           └─ cross-encoder rerank (bge-reranker-v2-m3, fp16 GPU)
                                                                               └─ corrective step: low score -> abstain / route to SQL
Every stage can be switched off, which is how the ablation in evaluate.py is measured.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..llm import LLM, hash_embed
from .bm25 import BM25, tokenize
from .corpus import Chunk

log = logging.getLogger(__name__)
RRF_K = 60
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank", "full")

EXPAND_MAX_TOKENS = 240  # a guard: the short reply asked for is about 120 tokens
EXPAND_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {"type": "string"}},
                   "hypothetical_answer": {"type": "string"}},
    "required": ["rewrites", "hypothetical_answer"],
}


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    rank: int
    stage_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    mode: str
    hits: list[Retrieved]
    confidence: float
    queries: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    confidence_source: str = "rerank"  # "rerank" (cross-encoder probability) or "lexical" (query-term coverage)

    def to_dict(self) -> dict[str, Any]:
        return {"query": self.query, "mode": self.mode, "confidence": round(self.confidence, 4),
                "confidence_source": self.confidence_source,
                "queries": self.queries, "timings_ms": self.timings_ms,
                "hits": [{"id": h.chunk.id, "kind": h.chunk.kind, "title": h.chunk.title, "score": round(h.score, 4),
                          "rank": h.rank, "stage_scores": {k: round(v, 4) for k, v in h.stage_scores.items()},
                          "text": h.chunk.text, "header": h.chunk.header, "fact_ids": h.chunk.fact_ids}
                         for h in self.hits]}


def rrf(rank_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for r, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores.items(), key=lambda t: -t[1])


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], llm: LLM | None = None, reranker: Any | None = None,
                 rerank_weight: float = 0.7) -> None:
        self.chunks = chunks
        self.llm = llm
        self.reranker = reranker
        self.rerank_weight = rerank_weight
        self.bm25 = BM25([c.full_text for c in chunks])
        self.emb: np.ndarray | None = None
        self.embed_backend = "none"

    async def build(self) -> "HybridRetriever":
        texts = [c.full_text for c in self.chunks]
        if self.llm is not None and await self.llm.available():
            try:
                self.emb = await self.llm.embed(texts, kind="document")
                self.embed_backend = "ollama"
                return self
            except Exception as e:  # embedding model missing -> deterministic fallback
                log.warning("dense embeddings unavailable, using hashing fallback: %s", e)
        self.emb = hash_embed(texts)
        self.embed_backend = "hash"
        return self

    async def _qvec(self, texts: list[str]) -> np.ndarray:
        if self.embed_backend == "ollama":
            return await self.llm.embed(texts, kind="query")  # type: ignore[union-attr]
        return hash_embed(texts)

    def coverage(self, query: str, idx: int) -> float:
        """Share of the query's information (IDF-weighted terms) present in chunk idx. Terms the corpus never
        uses get the maximum IDF, so an off-topic question ("who won the 1998 world cup?") scores near 0."""
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        n = max(1, len(self.chunks))
        top_idf = math.log(1 + (n + 0.5) / 0.5)
        weights = {t: self.bm25.idf.get(t, top_idf) for t in terms}
        doc = self.bm25.docs[idx]
        return sum(w for t, w in weights.items() if t in doc) / sum(weights.values())

    # ------------------------------------------------------------------ stages
    def bm25_ranks(self, query: str, k: int = 30) -> list[int]:
        return [i for i, _ in self.bm25.search(query, k)]

    async def dense_ranks(self, queries: list[str], k: int = 30) -> list[list[int]]:
        if self.emb is None:
            await self.build()
        qv = await self._qvec(queries)
        sims = qv @ self.emb.T  # type: ignore[union-attr]
        return [list(np.argsort(-row)[:k]) for row in sims]

    async def expand(self, query: str) -> tuple[list[str], str | None]:
        """Multi-query rewrites + HyDE passage (needs the LLM)."""
        if self.llm is None or not await self.llm.available():
            return [], None
        try:
            # Short on purpose: generation is the cost (about 45 tokens/s for the 27B model), and the search only needs
            # the words. A paragraph-long draft took about 8.5 s; this takes about 3 s.
            out = await self.llm.chat_json(
                [{"role": "system", "content": "Rewrite the user's analytics question in 3 different ways that a "
                  "search engine over data-analysis notes would match (use column-like words, synonyms, dates). "
                  "Keep each rewrite under 12 words. Then write a hypothetical answer of at most two short sentences "
                  "in the style of an analyst's note, using placeholders like X instead of numbers."},
                 {"role": "user", "content": query}], EXPAND_SCHEMA, max_tokens=EXPAND_MAX_TOKENS)
            rewrites = [str(r) for r in (out.get("rewrites") or [])[:3] if str(r).strip()]
            return rewrites, (str(out.get("hypothetical_answer") or "") or None)
        except Exception as e:
            log.warning("query expansion failed: %s", e)
            return [], None

    def rerank(self, query: str, idxs: list[int]) -> list[tuple[int, float]]:
        if self.reranker is None or not idxs:
            return []
        pairs = [(query, self.chunks[i].full_text[:2000]) for i in idxs]
        raw = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        scores = [float(s) for s in np.asarray(raw).reshape(-1)]
        if any(s < 0 or s > 1 for s in scores):
            scores = [_sigmoid(s) for s in scores]
        return sorted(zip(idxs, scores), key=lambda t: -t[1])

    # ------------------------------------------------------------------ pipeline
    async def retrieve(self, query: str, k: int = 6, mode: str = "full", candidates: int = 20,
                       coverage_query: str | None = None) -> RetrievalResult:
        """`coverage_query`: the part of the question that carries its topic, used for the lexical confidence
        (defaults to the query). "How did you calculate the forecast accuracy?" is about "forecast accuracy"."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t = time.perf_counter()
        timings: dict[str, float] = {}

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 1)
            t = now

        queries = [query]
        hyde = None
        if mode == "full":
            rewrites, hyde = await self.expand(query)
            queries += rewrites
            lap("expansion")
        stage: dict[int, dict[str, float]] = {}
        if mode == "bm25":
            ranked = [(i, s) for i, s in self.bm25.search(query, candidates)]
            lap("bm25")
        elif mode == "dense":
            ranks = (await self.dense_ranks([query], candidates))[0]
            ranked = [(i, 1.0 / (RRF_K + r + 1)) for r, i in enumerate(ranks)]
            lap("dense")
        else:
            lists = [self.bm25_ranks(q, 30) for q in queries]
            lap("bm25")
            dense_inputs = queries + ([hyde] if hyde else [])
            lists += await self.dense_ranks(dense_inputs, 30)
            lap("dense")
            ranked = rrf(lists)[:candidates]
            lap("fusion")
        for i, s in ranked:
            stage.setdefault(i, {})["fused" if mode not in ("bm25", "dense") else mode] = s

        confidence, source = 0.0, "rerank"
        if mode in ("hybrid_rerank", "full") and self.reranker is not None:
            reranked = await asyncio.to_thread(self.rerank, query, [i for i, _ in ranked])
            lap("rerank")
            for i, s in reranked:
                stage.setdefault(i, {})["rerank"] = s
            # blend: the cross-encoder decides most of the order, the fused rank breaks near-ties
            fused = dict(ranked)
            top = max(fused.values()) if fused else 1.0
            final = sorted(((i, self.rerank_weight * s + (1 - self.rerank_weight) * fused.get(i, 0.0) / top)
                            for i, s in reranked), key=lambda t: -t[1])
            confidence = max((s for _, s in reranked), default=0.0)
        else:
            final = ranked
            # without a cross-encoder: how much of the question the best of the top hits actually covers
            topic = coverage_query if coverage_query and tokenize(coverage_query) else query
            confidence = max((self.coverage(topic, i) for i, _ in final[:3]), default=0.0)
            source = "lexical"
        hits = [Retrieved(self.chunks[i], float(s), r + 1, stage.get(i, {})) for r, (i, s) in enumerate(final[:k])]
        return RetrievalResult(query=query, mode=mode, hits=hits, confidence=float(confidence), queries=queries[1:],
                               timings_ms=timings, confidence_source=source)
