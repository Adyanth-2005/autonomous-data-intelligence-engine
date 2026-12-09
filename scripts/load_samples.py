"""Load the bundled datasets into the local store so the API and UI have something to show.

    python scripts/load_samples.py              # ingest + clean + profile all sample files
    python scripts/load_samples.py --analyze    # ... and run the multi-agent analysis on each
    python scripts/load_samples.py --analyze --no-llm
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataintel.agents import run_analysis  # noqa: E402
from dataintel.engine import Engine  # noqa: E402

DATA_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl", ".ndjson"}


def sample_files() -> list[Path]:
    out = []
    for folder in ("samples", "blind"):
        for p in sorted((ROOT / "data" / folder).glob("*")):
            if p.suffix.lower() in DATA_SUFFIXES and not p.name.endswith(".truth.json"):
                out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyze", action="store_true", help="also run the multi-agent analysis")
    ap.add_argument("--no-llm", action="store_true", help="analysis without the LLM (faster)")
    args = ap.parse_args()
    engine = Engine()
    for path in sample_files():
        t0 = time.perf_counter()
        meta = engine.ingest_file(path)
        rows = sum(t["rows"] for name, t in meta.get("tables", {}).items() if not name.endswith("__raw"))
        line = f"{path.name:<30} -> {meta['dataset_id']:<36} {rows:>9,} rows  {time.perf_counter() - t0:5.1f}s"
        if args.analyze:
            t1 = time.perf_counter()
            rep = asyncio.run(run_analysis(engine, meta["dataset_id"], {"no_llm": True} if args.no_llm else None))
            v = rep.get("validation") or {}
            line += (f"  | analysis {time.perf_counter() - t1:5.1f}s, {v.get('verified', 0)}/{v.get('checked', 0)} "
                     f"numbers verified")
        print(line, flush=True)


if __name__ == "__main__":
    main()
