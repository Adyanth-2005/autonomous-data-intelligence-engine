"""Hybrid RAG: BM25, dense, RRF fusion, reranking, query expansion, the corpus builder and the ablation."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import SPIKE_DAY
from dataintel.llm import ScriptedLLM
from dataintel.rag.bm25 import BM25, tokenize
from dataintel.rag.corpus import _split_markdown, _split_text, build_corpus
from dataintel.rag.evaluate import paraphrase, run_ablation, synthetic_questions
from dataintel.rag.retriever import HybridRetriever, rrf


class FakeReranker:
    """Cross-encoder stand-in: scores by word overlap, returned as logits like a real model can."""

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        out = []
        for q, doc in pairs:
            qt, dt = set(tokenize(q)), set(tokenize(doc))
            out.append(8 * len(qt & dt) / max(1, len(qt)) - 4)
        return np.array(out)


def test_tokenizer_splits_identifiers_and_stems():
    assert tokenize("The unit_price of Categories") == ["unit_price", "unit", "price", "category"]
    assert tokenize("sales SITE-07 2024-03-15") == ["sale", "site-07", "site", "07", "2024-03-15", "2024", "03", "15"]


def test_bm25_ranks_rare_matching_terms_first():
    bm = BM25(["revenue by region", "revenue by product", "patient admissions per ward"])
    hits = bm.search("ward admissions")
    assert [i for i, _ in hits] == [2] and bm.idf["revenue"] < bm.idf["ward"]
    assert bm.search("nothing matches") == []


def test_rrf_rewards_agreement_between_rankers():
    assert [i for i, _ in rrf([[0, 1, 2], [2, 0]])] == [0, 2, 1]
    assert rrf([[5]])[0][1] == pytest.approx(1 / 61)


# --------------------------------------------------------------------------- corpus

@pytest.fixture(scope="module")
def chunks(report):
    return build_corpus(report, [{"name": "returns policy", "text": "Returns are accepted within 30 days. " * 60}])


def test_the_corpus_covers_every_section_with_traceable_numbers(chunks, report):
    kinds = {c.kind for c in chunks}
    assert {"overview", "column", "quality", "kpi", "segment", "trend", "forecast", "anomaly", "whatif", "method",
            "document"} <= kinds
    assert [c.id for c in chunks] == [f"C{i}" for i in range(1, len(chunks) + 1)]
    cited = {f for c in chunks for f in c.fact_ids}
    assert cited and cited <= set(report["facts"])
    spike = next(c for c in chunks if c.kind == "anomaly" and c.meta.get("period") == SPIKE_DAY)
    assert spike.header.startswith("[retail_orders") and "[F" in spike.text
    assert sum(c.kind == "document" for c in chunks) > 1  # long documents are split


def test_an_anomaly_in_a_run_says_so_and_a_single_one_does_not(report):
    import copy
    rep = copy.deepcopy(report)
    anomalies = rep["anomalies"]["time_anomalies"]
    anomalies[0]["incident_periods"] = 4
    texts = [c.text for c in build_corpus(rep, []) if c.kind == "anomaly" and c.title.startswith("Anomaly in")]
    assert len(texts) == len(anomalies) and "part of a run of 4 consecutive periods" in texts[0]
    for a, text in zip(anomalies[1:], texts[1:]):
        assert ("consecutive periods" in text) == ((a.get("incident_periods") or 1) > 1)


def test_text_and_markdown_splitting():
    parts = _split_text("Sentence one. " * 200, size=300, overlap=50)
    assert len(parts) > 5 and all(len(p) <= 300 for p in parts) and parts[0].endswith(".")
    assert _split_text("") == [] and _split_text("short") == ["short"]
    md = "# Title\nintro\n## First\nalpha\n## Second\nbeta\n"
    assert _split_markdown(md) == [("Introduction", "intro"), ("First", "alpha"), ("Second", "beta")]


# --------------------------------------------------------------------------- retrieval

@pytest.fixture
async def offline_retriever(chunks):
    return await HybridRetriever(chunks, ScriptedLLM(is_available=False)).build()


async def test_every_mode_finds_the_anomaly_note_for_a_date(offline_retriever):
    r = offline_retriever
    assert r.embed_backend == "hash"
    for mode in ("bm25", "dense", "hybrid", "full"):
        res = await r.retrieve(f"what happened on {SPIKE_DAY}?", k=5, mode=mode)
        assert any(h.chunk.meta.get("period") == SPIKE_DAY for h in res.hits), mode
        assert res.confidence_source == "lexical" and res.queries == []  # no LLM: no expansion
    with pytest.raises(ValueError):
        await r.retrieve("x", mode="magic")


async def test_off_topic_questions_get_low_confidence(offline_retriever):
    on = await offline_retriever.retrieve("total revenue by region", mode="hybrid")
    off = await offline_retriever.retrieve("who won the 1998 football world cup", mode="hybrid")
    assert on.confidence > 0.6 and off.confidence < 0.34  # below the abstain threshold used by /ask


async def test_reranking_and_query_expansion(chunks):
    def llm_handler(messages, schema):
        return {"rewrites": ["unusual day revenue spike", "", "anomaly explanation"],
                "hypothetical_answer": "Revenue spiked to X, far above the expected Y."}

    r = await HybridRetriever(chunks, ScriptedLLM(llm_handler), FakeReranker()).build()
    res = await r.retrieve(f"why was {SPIKE_DAY} unusual", k=3, mode="full")
    assert res.queries == ["unusual day revenue spike", "anomaly explanation"]  # blank rewrites dropped
    assert res.confidence_source == "rerank" and 0 < res.confidence <= 1 and "rerank" in res.hits[0].stage_scores
    assert {"expansion", "bm25", "dense", "fusion", "rerank"} <= set(res.timings_ms)
    broken = await HybridRetriever(chunks, ScriptedLLM(lambda m, s: RuntimeError("down")), FakeReranker()).build()
    assert (await broken.expand("q")) == ([], None)  # a failed expansion degrades to the plain query


async def test_ablation_and_paraphrasing(chunks, offline_retriever):
    questions = synthetic_questions(chunks, max_per_kind=3)
    kinds = {q.kind for q in questions}
    assert {"anomaly", "kpi", "column", "method"} <= kinds and all(q.relevant for q in questions)
    out = await run_ablation(offline_retriever, questions, ["bm25", "hybrid", "hybrid_rerank"])
    assert set(out["modes"]) == {"bm25", "hybrid"}  # no reranker: the rerank mode is skipped
    assert 0 < out["modes"]["hybrid"]["mrr@10"] <= 1 and out["n_questions"] == len(questions)
    same = await paraphrase(ScriptedLLM(lambda m, s: {"items": [f"p{i}" for i in range(len(questions[:20]))]}),
                            questions[:20])
    assert [q.question for q in same] == [f"p{i}" for i in range(20)] and same[0].relevant == questions[0].relevant
    kept = await paraphrase(ScriptedLLM(lambda m, s: {"items": ["only one"]}), questions[:5])
    assert [q.question for q in kept] == [q.question for q in questions[:5]]  # wrong length: originals kept
