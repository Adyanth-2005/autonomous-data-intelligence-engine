"""Shared fixtures: an isolated offline engine and a small retail dataset with planted problems.

Every test runs on the "offline" profile in temporary folders: no GPU, no Ollama, no access to the
user's data or caches. Tests marked `gpu` or `llm` run only when DIE_TEST_GPU=1 / DIE_TEST_LLM=1.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _k in list(os.environ):  # the engine reads DIE_<SETTING> variables; tests must not inherit them
    if _k.startswith("DIE_") and _k not in ("DIE_TEST_GPU", "DIE_TEST_LLM"):
        os.environ.pop(_k)
os.environ["DIE_WARMUP"] = "0"

from dataintel.config import load_settings  # noqa: E402
from dataintel.engine import Engine  # noqa: E402

SPIKE_DAY = "2024-06-15"
N_DAYS, PER_DAY = 730, 5
N_CLEAN = N_DAYS * PER_DAY  # rows after the 6 planted duplicates are removed
PRICES = {"Widget": 12.5, "Gadget": 40.0, "Gizmo": 99.0}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "gpu" in item.keywords and os.environ.get("DIE_TEST_GPU") != "1":
            item.add_marker(pytest.mark.skip(reason="GPU test: set DIE_TEST_GPU=1"))
        if "llm" in item.keywords and os.environ.get("DIE_TEST_LLM") != "1":
            item.add_marker(pytest.mark.skip(reason="LLM test: set DIE_TEST_LLM=1"))


def make_retail(n_days: int = N_DAYS, per_day: int = PER_DAY, seed: int = 0) -> pd.DataFrame:
    """Orders with a known formula (revenue = quantity x unit price x (1 - discount)), weekly seasonality,
    a spike on SPIKE_DAY, and planted problems: label variants, one negative quantity, 6 duplicate rows."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for day in pd.date_range("2023-01-01", periods=n_days, freq="D"):
        for _ in range(per_day):
            product = str(rng.choice(list(PRICES)))
            qty = int(rng.integers(1, 10)) * (2 if day.dayofweek >= 5 else 1) * (8 if str(day.date()) == SPIKE_DAY else 1)
            price = round(PRICES[product] * (1 + rng.normal(0, 0.05)), 2)
            disc = float(rng.choice([0.0, 0.05, 0.1, 0.2]))
            rows.append({
                "Order ID": f"ORD-{len(rows) + 1:06d}",
                "Order Date": day.strftime("%Y-%m-%d"),
                "Region": str(rng.choice(["North", "South", "East", "West"])),
                "Product": product,
                "Quantity": qty,
                "Unit Price": price,
                "Discount": disc,
                "Revenue": round(qty * price * (1 - disc), 2),
                "Channel": None if rng.random() < 0.04 else str(rng.choice(["Online", "Store", "Phone"])),
                "Returned": "yes" if rng.random() < 0.06 else "no",
            })
    df = pd.DataFrame(rows)
    df.loc[[10, 20, 30], "Region"] = "north"
    df.loc[[40, 50], "Region"] = "NORTH "
    df.loc[100, "Quantity"] = -3
    df.loc[100, "Revenue"] = round(-3 * df.loc[100, "Unit Price"] * (1 - df.loc[100, "Discount"]), 2)
    return pd.concat([df, df.iloc[200:206]], ignore_index=True)


@pytest.fixture(scope="session")
def retail_df() -> pd.DataFrame:
    return make_retail()


@pytest.fixture(scope="session")
def retail_csv(retail_df: pd.DataFrame) -> bytes:
    return retail_df.to_csv(index=False).encode()


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("die")
    return load_settings(profile="offline", data_dir=root / "data", store_dir=root / "store", cache_dir=root / "cache")


@pytest.fixture(scope="session")
def engine(settings) -> Engine:
    return Engine(settings)


@pytest.fixture(scope="session")
def ds_id(engine: Engine, retail_csv: bytes) -> str:
    return engine.ingest_bytes(retail_csv, "retail_orders.csv")["dataset_id"]


@pytest.fixture(scope="session")
def profile(engine: Engine, ds_id: str):
    return engine.profile(ds_id)


@pytest.fixture(scope="session")
def df(engine: Engine, ds_id: str) -> pd.DataFrame:
    return engine.dataframe(ds_id)


@pytest.fixture(scope="session")
def query(engine: Engine, ds_id: str):
    return engine.query_fn(ds_id, 30)


@pytest.fixture(scope="session")
def report(engine: Engine, ds_id: str) -> dict[str, Any]:
    """The full multi-agent analysis without an LLM (deterministic)."""
    from dataintel.agents import run_analysis

    return asyncio.run(run_analysis(engine, ds_id, {"no_llm": True}))
