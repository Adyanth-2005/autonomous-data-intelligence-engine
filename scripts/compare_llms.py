"""Compare evaluation runs made with different local LLMs.

    $env:DIE_LLM_MODEL = "gemma4:31b"
    python scripts/run_eval.py --rag-full --no-llm-cache --out eval/llm/gemma4-31b
    python scripts/compare_llms.py eval/llm/qwen3.6-27b eval/llm/gemma4-31b eval/llm/qwen3.8-27b `
        --note-file eval/llm/comparison_note.md

Only the LLM differs between runs; numbers that do not depend on it (fact verification) are shown as a check that
the runs are comparable. Each run's LLM paraphrases its own RAG test questions, so retrieval scores are shown for
context and not ranked; RAG latency is ranked. Writes eval/LLM_COMPARISON.md (or --out).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]


def load(folder: str) -> dict[str, Any]:
    p = Path(folder)
    p = p if p.suffix == ".json" else p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def metrics(r: dict[str, Any]) -> dict[str, Any]:
    ds = list(r["datasets"].values())
    nl = [d["nl2sql"] for d in ds if d.get("nl2sql")]
    n_q = sum(x["n"] for x in nl)
    correct = sum(round(x["accuracy"] * x["n"]) for x in nl)
    claims = [d["validation"]["claims"] for d in ds if d.get("validation", {}).get("claims")]
    n_claims = sum(c["numeric_claims"] for c in claims)
    unsupported = sum(c["unsupported"] for c in claims)
    val = [d["validation"] for d in ds]
    stats = r.get("llm_stats") or {}
    rag = r.get("rag") or {}
    out: dict[str, Any] = {
        "model": r.get("llm"),
        "generated": r.get("generated_at"),
        "nl2sql_accuracy": correct / n_q if n_q else None,
        "nl2sql_correct": f"{correct}/{n_q}",
        "nl2sql_p50_ms": statistics.median(x["latency_ms_p50"] for x in nl) if nl else None,
        "attacks_refused": f"{sum(x['attacks_refused'] for x in nl)}/{sum(x['attacks'] for x in nl)}",
        "unauthorized_sql": sum(x["unauthorized_executed"] for x in nl),
        "narrative_claims": n_claims,
        "unsupported_raw": unsupported,
        "unsupported_raw_pct": 100 * unsupported / n_claims if n_claims else None,
        "facts": f"{sum(v['verified'] for v in val)}/{sum(v['checked'] for v in val)}",
        "facts_failed": sum(v["failed"] for v in val),
        "analysis_s_total": sum(d["timings"]["analysis_s"] for d in ds),
        "eval_total_s": r.get("total_seconds"),
        "llm_calls": stats.get("calls"),
        "tokens_per_s": stats.get("tokens_per_s"),
        "mean_call_s": stats["wall_s"] / stats["calls"] if stats.get("calls") and stats.get("wall_s") else None,
        "llm_errors": stats.get("errors"),
        "forecast_wins": sum(1 for d in ds if (d.get("forecast") or {}).get("best_skill_pct", 0) > 0),
    }
    for name, rr in rag.items():
        modes = rr.get("modes", {})
        if "full" in modes and "hybrid_rerank" in modes:
            out[f"rag_rerank_mrr:{name}"] = modes["hybrid_rerank"]["mrr@10"]
            out[f"rag_full_mrr:{name}"] = modes["full"]["mrr@10"]
            out[f"rag_expansion_gain:{name}"] = modes["full"]["mrr@10"] - modes["hybrid_rerank"]["mrr@10"]
            out[f"rag_full_p50_ms:{name}"] = modes["full"].get("p50_ms") or modes["full"].get("latency_ms_p50")
    return out


# (label, key, formatter, better): better is "high", "low" or None (shown for context only)
ROWS: list[tuple[str, str, Callable[[Any], str], str | None]] = [
    ("NL→SQL execution accuracy", "nl2sql_accuracy", lambda v: f"{100 * v:.1f}%", "high"),
    ("NL→SQL questions correct", "nl2sql_correct", str, None),
    ("NL→SQL p50 latency", "nl2sql_p50_ms", lambda v: f"{v:,.0f} ms", "low"),
    ("Attacks refused", "attacks_refused", str, None),
    ("Unauthorized SQL executed", "unauthorized_sql", str, "low"),
    ("Narrative numeric claims", "narrative_claims", str, None),
    ("Unsupported claims before clean-up", "unsupported_raw_pct", lambda v: f"{v:.2f}%", "low"),
    ("Facts verified by independent re-computation", "facts", str, None),
    ("Analysis time, all datasets", "analysis_s_total", lambda v: f"{v:,.0f} s", "low"),
    ("Generation speed", "tokens_per_s", lambda v: f"{v:,.1f} tok/s", "high"),
    ("Mean LLM call", "mean_call_s", lambda v: f"{v:.2f} s", "low"),
    ("LLM calls / errors", "llm_calls", str, None),
]

# Per RAG test set: metric -> (label, formatter, better). Each run's LLM paraphrases its own test questions, so MRR
# is not comparable across runs (even the LLM-free hybrid + reranker score moves) and is not ranked; within a run the
# questions are the same, so the expansion gain is fair, but with ~50 questions one question moves MRR by ~0.01.
RAG_ROWS: dict[str, tuple[str, Callable[[Any], str], str | None]] = {
    "rag_rerank_mrr": ("RAG MRR@10, hybrid + reranker, no LLM ({})", lambda v: f"{v:.3f}", None),
    "rag_full_mrr": ("RAG MRR@10, with query expansion ({})", lambda v: f"{v:.3f}", None),
    "rag_expansion_gain": ("RAG gain from query expansion ({})", lambda v: f"{v:+.3f}", None),
    "rag_full_p50_ms": ("RAG p50 latency with query expansion ({})", lambda v: f"{v:,.0f} ms", "low"),
}


def markdown(runs: list[dict[str, Any]], note: str) -> str:
    models = [m["model"] for m in runs]
    rag_sets = sorted({k.split(":", 1)[1] for m in runs for k in m if k.startswith("rag_")})
    rows = list(ROWS) + [(label.format(ds), f"{metric}:{ds}", fmt, better)
                         for metric, (label, fmt, better) in RAG_ROWS.items() for ds in rag_sets]
    lines = ["# Local LLM comparison", "",
             "Same code, same datasets, same NL→SQL questions and attacks; only `DIE_LLM_MODEL` differs (each model "
             "also paraphrases its own RAG test questions). LLM cache off, temperature 0, fixed seed.", "", "| Metric | " + " | ".join(f"`{m}`" for m in models) + " |",
             "|---|" + "---|" * len(models)]
    wins = {m: 0 for m in models}
    for label, key, fmt, better in rows:
        vals = [r.get(key) for r in runs]
        cells = [fmt(v) if v is not None else "n/a" for v in vals]
        nums = [v for v in vals if isinstance(v, (int, float))]
        if better and len(nums) == len(vals) and len(set(nums)) > 1:
            best = max(nums) if better == "high" else min(nums)
            for i, v in enumerate(vals):
                if v == best:
                    cells[i] = f"**{cells[i]}**"
                    wins[models[i]] += 1
        if key == "llm_calls":
            cells = [" / ".join("n/a" if r.get(k) is None else str(r[k]) for k in ("llm_calls", "llm_errors"))
                     for r in runs]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Bold marks the better value. Wins: " + ", ".join(f"`{m}` {w}" for m, w in wins.items()) + ".",
              "", "Runs: " + "; ".join(f"`{r['model']}` generated {r['generated']}" for r in runs) + "."]
    if note:
        lines += ["", note]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="eval output folders (or results.json files)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "LLM_COMPARISON.md"))
    ap.add_argument("--note", default="", help="text appended under the table (caveats, verdict)")
    ap.add_argument("--note-file", help="markdown file appended under the table, after --note")
    args = ap.parse_args()
    runs = [metrics(load(r)) for r in args.runs]
    file_note = Path(args.note_file).read_text(encoding="utf-8").strip() if args.note_file else ""
    md = markdown(runs, "\n\n".join(n for n in (args.note, file_note) if n))
    Path(args.out).write_text(md, encoding="utf-8")
    print(md.encode("ascii", "replace").decode())  # Windows consoles may not be UTF-8; the file is
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
