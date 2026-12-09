"""DuckDB storage: write once, then read-only and locked down; ids are validated; queries time out."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from dataintel.errors import DatasetNotFoundError, SQLExecutionError
from dataintel.store import DatasetStore, slugify


@pytest.fixture
def store(tmp_path):
    s = DatasetStore(tmp_path / "store")
    df = pd.DataFrame({"ts": pd.to_datetime(["2023-05-01", "2024-02-03", "2024-07-09"]), "v": [1, 2, 3],
                       "name": pd.array(["a", None, "c"], dtype="string")})
    s.create("demo", {"t": df, "t__raw": df.astype("string")}, {"name": "demo", "primary_table": "t"})
    yield s
    s.close()


def test_timestamp_filter_regression(store):
    # DuckDB returned no rows for EXTRACT(YEAR ...) IN (...) on nanosecond timestamps; they are stored as microseconds
    assert store.scalar("demo", "SELECT SUM(v) FROM t WHERE EXTRACT(YEAR FROM ts) IN (2024)") == 5
    assert dict(store.schema("demo")["t"])["ts"] == "TIMESTAMP"


def test_metadata_listing_and_dataframes(store):
    meta = store.meta("demo")
    assert meta["dataset_id"] == "demo" and meta["tables"]["t"] == {"rows": 3, "columns": ["ts", "v", "name"]}
    assert [m["dataset_id"] for m in store.list()] == ["demo"] and store.primary_table("demo") == "t"
    df = store.load_df("demo")
    assert df["v"].tolist() == [1, 2, 3] and store.load_df("demo") is df  # cached
    assert store.scalar("demo", "SELECT name FROM t WHERE v = 2") is None
    assert store.scalar("demo", "SELECT v FROM t WHERE v > 9") is None
    store.save_json("demo", "extra", {"x": pd.Timestamp("2024-01-01")})
    assert store.load_json("demo", "extra") == {"x": "2024-01-01T00:00:00"} and store.load_json("demo", "nope") is None


def test_datasets_are_written_once(store):
    assert store.create("demo", {"t": pd.DataFrame({"other": [9]})}, {}) == "demo"
    assert store.load_df("demo")["v"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("sql", [
    "CREATE TABLE x AS SELECT 1", "INSERT INTO t (v) VALUES (4)", "DELETE FROM t", "DROP TABLE t",
    "SET enable_external_access = true", "COPY t TO 'leak.csv'", "SELECT * FROM read_csv_auto('leak.csv')",
    "INSTALL httpfs", "ATTACH 'other.duckdb' AS o",
])
def test_the_database_itself_refuses_writes_and_file_access(store, sql, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # if anything slipped through it would land here, not in the project
    with pytest.raises(SQLExecutionError):
        store.query("demo", sql)
    assert not (tmp_path / "leak.csv").exists()


@pytest.mark.parametrize("bad", ["../etc", "Demo", "a b", "", "x" * 81, "demo;drop"])
def test_invalid_dataset_ids_are_rejected(store, bad):
    assert not store.exists(bad)
    with pytest.raises(DatasetNotFoundError):
        store.meta(bad)


def test_unknown_dataset(store):
    with pytest.raises(DatasetNotFoundError, match="not found"):
        store.query("missing", "SELECT 1")


def test_long_queries_are_interrupted(store):
    with pytest.raises(SQLExecutionError, match="time limit"):
        store.query("demo", "SELECT SUM(a.range * b.range) FROM range(200000) a, range(200000) b", timeout_s=0.3)
    assert store.scalar("demo", "SELECT COUNT(*) FROM t") == 3  # the connection still works


def test_close_releases_connections(store):
    store.load_df("demo")
    store.close("demo")
    assert store.scalar("demo", "SELECT COUNT(*) FROM t") == 3  # reopens on demand


@pytest.mark.parametrize("text,slug", [("My Sales 2024!", "my_sales_2024"), ("", "dataset"), ("2024 data", "t_2024_data"),
                                       ("é", "dataset"), ("x" * 100, "x" * 48)])
def test_slugify(text, slug):
    assert slugify(text) == slug


def test_the_dataset_list_is_kept_until_a_folder_or_its_metadata_changes(store, monkeypatch):
    first = store.list()
    reads = {"n": 0}
    real_loads = json.loads

    def counting_loads(text, *a, **k):
        reads["n"] += 1
        return real_loads(text, *a, **k)

    monkeypatch.setattr(json, "loads", counting_loads)
    first[0]["outdated"] = True  # callers get copies: what they add does not reach the cache
    again = store.list()
    assert reads["n"] == 0 and again == [m for m in store.list()] and "outdated" not in again[0]
    meta = store.meta("demo")
    store.save_json("demo", "meta", {**meta, "domain": "retail"})
    assert store.list()[0]["domain"] == "retail"  # a changed meta.json is read again
    store.create("demo2", {"t": pd.DataFrame({"v": [1]})}, {"name": "demo2"})
    assert [m["dataset_id"] for m in store.list()] == ["demo", "demo2"]
    (store.root / "half_written").mkdir()  # a folder without meta.json (an ingest in progress) is not listed
    assert len(store.list()) == 2


def test_has_json_checks_for_a_file_without_reading_it(store):
    assert store.has_json("demo", "meta") and not store.has_json("demo", "analysis_latest")
