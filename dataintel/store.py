"""Dataset storage on DuckDB.

Each dataset lives in its own DuckDB file, written once at ingestion. Every
connection after that is read-only, with file/network access disabled and the
configuration locked, so even a query that slipped past the SQL guard could not
write, read local files or load extensions.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .errors import DatasetNotFoundError, SQLExecutionError
from .facts import quote_ident, to_jsonable

READONLY_CONFIG = {
    "enable_external_access": False,
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
}


def slugify(text: str, default: str = "dataset") -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()
    if not s:
        s = default
    if s[0].isdigit():
        s = "t_" + s
    return s[:48]


def _duckdb_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Make dtypes DuckDB understands (pandas extension string dtypes -> object)."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.StringDtype):
            out[col] = s.astype(object)
        elif pd.api.types.is_datetime64_any_dtype(s):
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            # Store as TIMESTAMP (microseconds), not TIMESTAMP_NS: DuckDB 2.0.1 returns no rows for
            # `EXTRACT(YEAR FROM ts_ns) IN (...)` (see tests/test_store.py::test_timestamp_filter_regression).
            out[col] = s.astype("datetime64[us]")
    return out


class DatasetStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._frames: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()
        self._cons: dict[str, duckdb.DuckDBPyConnection] = {}
        self._lock = threading.RLock()
        self._list_cache: tuple[tuple[tuple[str, int, int], ...], list[dict[str, Any]]] | None = None

    # ---------- paths ----------
    def path(self, ds_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9_]{1,80}", ds_id or ""):
            raise DatasetNotFoundError(f"invalid dataset id {ds_id!r}")
        return self.root / ds_id

    def db_path(self, ds_id: str) -> Path:
        return self.path(ds_id) / "data.duckdb"

    def exists(self, ds_id: str) -> bool:
        try:
            return (self.db_path(ds_id)).exists() and (self.path(ds_id) / "meta.json").exists()
        except DatasetNotFoundError:
            return False

    def require(self, ds_id: str) -> None:
        if not self.exists(ds_id):
            raise DatasetNotFoundError(f"dataset {ds_id!r} not found")

    # ---------- write once ----------
    def create(self, ds_id: str, tables: dict[str, pd.DataFrame], meta: dict[str, Any]) -> str:
        with self._lock:
            folder = self.path(ds_id)
            if self.exists(ds_id):
                return ds_id
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            tmp_db = folder / "data.tmp.duckdb"
            con = duckdb.connect(str(tmp_db))
            try:
                for name, df in tables.items():
                    con.register("_ingest_view", _duckdb_ready(df))
                    con.execute(f"CREATE OR REPLACE TABLE {quote_ident(name)} AS SELECT * FROM _ingest_view")
                    con.unregister("_ingest_view")
                con.execute("CHECKPOINT")
            finally:
                con.close()
            tmp_db.replace(folder / "data.duckdb")
            meta = dict(meta)
            meta["dataset_id"] = ds_id
            meta["tables"] = {name: {"rows": int(len(df)), "columns": list(map(str, df.columns))}
                              for name, df in tables.items()}
            self.save_json(ds_id, "meta", meta)
            return ds_id

    # ---------- metadata / artefacts ----------
    def save_json(self, ds_id: str, key: str, obj: Any) -> None:
        folder = self.path(ds_id)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{key}.json.tmp"
        tmp.write_text(json.dumps(to_jsonable(obj), indent=2, default=str), encoding="utf-8")
        tmp.replace(folder / f"{key}.json")

    def has_json(self, ds_id: str, key: str) -> bool:
        return (self.path(ds_id) / f"{key}.json").exists()

    def load_json(self, ds_id: str, key: str) -> Any | None:
        p = self.path(ds_id) / f"{key}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def meta(self, ds_id: str) -> dict[str, Any]:
        self.require(ds_id)
        return self.load_json(ds_id, "meta") or {}

    def list(self) -> list[dict[str, Any]]:
        """The metadata of every complete dataset folder. Kept in memory and read again only when a folder or its
        meta.json changes: reading every meta.json took 100-130 ms, and the page and /health ask for this list on
        every visit. Callers get copies, so they may add keys."""
        found: list[tuple[str, int, int]] = []
        if self.root.exists():
            for entry in sorted(os.scandir(self.root), key=lambda e: e.name):
                if not entry.is_dir():
                    continue
                try:
                    st = os.stat(os.path.join(entry.path, "meta.json"))
                except OSError:
                    continue
                found.append((entry.name, st.st_mtime_ns, st.st_size))
        signature = tuple(found)
        with self._lock:
            cached = self._list_cache
        if cached is None or cached[0] != signature:
            items = []
            for name, _, _ in found:  # create() puts data.duckdb in place before it writes meta.json
                folder = self.root / name
                if not (folder / "data.duckdb").exists():
                    continue
                try:
                    items.append(json.loads((folder / "meta.json").read_text(encoding="utf-8")))
                except Exception:
                    continue
            cached = (signature, items)
            with self._lock:
                self._list_cache = cached
        return [dict(m) for m in cached[1]]

    def primary_table(self, ds_id: str) -> str:
        meta = self.meta(ds_id)
        return meta.get("primary_table") or next(iter(meta.get("tables", {"data": {}})))

    # ---------- read paths ----------
    def connection(self, ds_id: str) -> duckdb.DuckDBPyConnection:
        """A cursor on the read-only, locked-down database."""
        self.require(ds_id)
        with self._lock:
            base = self._cons.get(ds_id)
            if base is None:
                base = duckdb.connect(str(self.db_path(ds_id)), read_only=True, config=dict(READONLY_CONFIG))
                base.execute("SET lock_configuration = true")
                self._cons[ds_id] = base
            return base.cursor()

    def query(self, ds_id: str, sql: str, params: list[Any] | None = None, timeout_s: float | None = None
              ) -> pd.DataFrame:
        con = self.connection(ds_id)
        timer = None
        if timeout_s:
            timer = threading.Timer(timeout_s, con.interrupt)
            timer.start()
        try:
            return con.execute(sql, params or []).df()
        except duckdb.InterruptException as e:
            raise SQLExecutionError(f"query exceeded the {timeout_s}s time limit") from e
        except duckdb.Error as e:
            raise SQLExecutionError(str(e).split("\n")[0]) from e
        finally:
            if timer:
                timer.cancel()
            con.close()

    def scalar(self, ds_id: str, sql: str, params: list[Any] | None = None) -> Any:
        df = self.query(ds_id, sql, params)
        if df.empty:
            return None
        v = df.iloc[0, 0]
        if isinstance(v, float) and pd.isna(v):
            return None
        return v.item() if hasattr(v, "item") and not isinstance(v, pd.Timestamp) else v

    def load_df(self, ds_id: str, table: str | None = None) -> pd.DataFrame:
        table = table or self.primary_table(ds_id)
        key = (ds_id, table)
        with self._lock:
            if key in self._frames:
                self._frames.move_to_end(key)
                return self._frames[key]
        df = self.query(ds_id, f"SELECT * FROM {quote_ident(table)}")
        with self._lock:
            self._frames[key] = df
            while len(self._frames) > 6:
                self._frames.popitem(last=False)
        return df

    def schema(self, ds_id: str) -> dict[str, list[tuple[str, str]]]:
        out: dict[str, list[tuple[str, str]]] = {}
        for table in self.meta(ds_id).get("tables", {}):
            df = self.query(ds_id, f"DESCRIBE {quote_ident(table)}")
            out[table] = list(zip(df["column_name"].astype(str), df["column_type"].astype(str)))
        return out

    def close(self, ds_id: str | None = None) -> None:
        with self._lock:
            ids = [ds_id] if ds_id else list(self._cons)
            for i in ids:
                con = self._cons.pop(i, None)
                if con is not None:
                    con.close()
            self._frames = OrderedDict((k, v) for k, v in self._frames.items() if ds_id and k[0] != ds_id)
