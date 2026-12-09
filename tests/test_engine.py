"""The service layer: content-addressed ingestion, multi-table workbooks, raw tables kept out of analysis, the result
cache and the engine singleton."""
from __future__ import annotations

import dataclasses
import io

import pandas as pd
import pytest

import dataintel.engine as engine_mod
from dataintel.engine import RAW_SUFFIX, Engine
from dataintel.errors import DatasetNotFoundError


def test_ingestion_is_content_addressed(engine, ds_id, retail_csv):
    again = engine.ingest_bytes(retail_csv, "retail_orders.csv")
    assert again["dataset_id"] == ds_id and again["cached"] is True
    renamed = engine.ingest_bytes(retail_csv, "retail_orders.csv", name="orders copy")
    assert renamed["dataset_id"] != ds_id and renamed["dataset_id"].startswith("orders_copy_")
    assert renamed["dataset_id"].split("_")[-1] == ds_id.split("_")[-1]  # same bytes, same digest


def test_older_pipeline_copies_are_listed_only_until_the_current_version_exists(settings, retail_csv, tmp_path,
                                                                                monkeypatch):
    (tmp_path / "store").mkdir()
    eng = Engine(dataclasses.replace(settings, store_dir=tmp_path / "store"))
    monkeypatch.setattr(engine_mod, "PIPELINE_VERSION", "old")
    old = eng.ingest_bytes(retail_csv, "retail_orders.csv")["dataset_id"]
    monkeypatch.setattr(engine_mod, "PIPELINE_VERSION", "new")
    assert [(d["dataset_id"], d["outdated"]) for d in eng.list_datasets()] == [(old, True)]  # nothing newer yet
    new = eng.ingest_bytes(retail_csv, "retail_orders.csv")["dataset_id"]
    assert new != old
    assert [(d["dataset_id"], d["outdated"]) for d in eng.list_datasets()] == [(new, False)]
    assert {d["dataset_id"] for d in eng.list_datasets(include_superseded=True)} == {old, new}  # kept on disk


def test_raw_copies_are_kept_for_audit_but_never_analysed(engine, ds_id):
    tables = engine.store.meta(ds_id)["tables"]
    assert set(tables) == {"retail_orders", "retail_orders" + RAW_SUFFIX}
    assert engine.analysis_tables(ds_id) == ["retail_orders"]
    with pytest.raises(DatasetNotFoundError):
        engine.profile(ds_id, "retail_orders" + RAW_SUFFIX)


def test_a_workbook_with_two_kinds_of_sheet_becomes_two_tables(settings):
    eng = Engine(settings)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xl:
        pd.DataFrame({"month": pd.date_range("2024-01-01", periods=12, freq="MS"), "sales": range(100, 112)}).to_excel(
            xl, sheet_name="Sales", index=False)
        pd.DataFrame({"employee": ["Ann", "Bo", "Cy"], "team": ["A", "B", "A"]}).to_excel(xl, sheet_name="Staff",
                                                                                         index=False)
    meta = eng.ingest_bytes(buf.getvalue(), "book.xlsx")
    tables = eng.analysis_tables(meta["dataset_id"])
    assert len(tables) == 2 and not any(t.endswith(RAW_SUFFIX) for t in tables)
    profiles = {t: eng.profile(meta["dataset_id"], t) for t in tables}
    assert {p.n_rows for p in profiles.values()} == {12, 3}
    assert eng.dataframe(meta["dataset_id"], tables[0]).shape[0] in (12, 3)
    with pytest.raises(DatasetNotFoundError):
        eng.profile(meta["dataset_id"], "no_such_table")


async def test_offline_settings_give_an_unavailable_llm(settings):
    assert await Engine(settings).llm.available() is False


def test_result_cache_round_trip(engine, ds_id):
    assert Engine.cache_key("x", {"a": 1, "b": 2}) == Engine.cache_key("x", {"b": 2, "a": 1})
    assert Engine.cache_key("x", {"a": 1}) != Engine.cache_key("x", {"a": 2})
    assert engine.cached(ds_id, "unit-test", {"k": 1}) is None
    engine.save_cache(ds_id, "unit-test", {"k": 1}, {"value": 42})
    assert engine.cached(ds_id, "unit-test", {"k": 1}) == {"value": 42}


def test_query_function_is_read_only_and_bounded(engine, ds_id):
    q = engine.query_fn(ds_id, timeout_s=10)
    assert q("SELECT COUNT(*) AS n FROM retail_orders")["n"].iloc[0] > 0
    with pytest.raises(Exception):
        q("CREATE TABLE t AS SELECT 1")
    with pytest.raises(DatasetNotFoundError):
        engine.query_fn("missing_00000000")


def test_get_engine_is_a_singleton(settings, monkeypatch):
    monkeypatch.setattr(engine_mod, "_engine", None)
    monkeypatch.setattr(engine_mod, "get_settings", lambda: settings)
    first = engine_mod.get_engine()
    assert engine_mod.get_engine() is first and first.settings is settings
