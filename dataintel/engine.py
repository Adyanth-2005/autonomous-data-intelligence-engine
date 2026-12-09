"""Service layer shared by the agents, the REST API, the UI and the evaluation scripts."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .config import Settings, get_settings
from .errors import DatasetNotFoundError
from .cleaning import clean_dataframe, raw_view
from .ingestion import ingest_bytes
from .llm import LLM, ScriptedLLM, build_llm
from .profiling import DatasetProfile, profile_dataframe
from .store import DatasetStore, slugify

log = logging.getLogger(__name__)
# Bump when ingestion/profiling changes, so stored datasets are rebuilt. 4: integer years; 5: CSV rows with extra
# fields no longer shift values into the wrong columns (index_col=False, malformed lines dropped and counted).
PIPELINE_VERSION = "5"
RAW_SUFFIX = "__raw"


def dataset_id(name: str, fingerprint: str) -> str:
    """Content address: the same file processed by the same pipeline version always gets the same id."""
    digest = hashlib.sha256((fingerprint + PIPELINE_VERSION).encode()).hexdigest()
    return f"{slugify(name)[:60]}_{digest[:8]}"


class Engine:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = DatasetStore(self.settings.store_dir)
        self._llm = llm
        self._profiles: dict[str, DatasetProfile] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ LLM
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = build_llm(self.settings) if self.settings.llm_enabled else ScriptedLLM(is_available=False)
        return self._llm

    # ------------------------------------------------------------------ ingestion
    def ingest_bytes(self, data: bytes, filename: str, name: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        ing = ingest_bytes(data, filename, name)
        ds_id = dataset_id(ing.name, ing.fingerprint)
        if self.store.exists(ds_id):
            meta = self.store.meta(ds_id)
            meta["cached"] = True
            return meta
        typed: dict[str, pd.DataFrame] = {}
        profiles: dict[str, dict[str, Any]] = {}
        cleaning: dict[str, list[dict[str, Any]]] = {}
        for tname, df in ing.tables.items():
            raw_name = tname + RAW_SUFFIX
            cdf, actions = clean_dataframe(df, raw_name)
            tdf, prof = profile_dataframe(cdf, tname, ing.column_map.get(tname))
            typed[tname] = tdf
            typed[raw_name] = raw_view(df)
            profiles[tname] = prof.to_dict()
            cleaning[tname] = [a.to_dict() for a in actions]
        meta = {"name": ing.name, "filename": filename, "source_format": ing.source_format,
                "primary_table": ing.primary_table, "warnings": ing.warnings, "details": ing.details,
                "fingerprint": ing.fingerprint, "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "domain": profiles[ing.primary_table].get("domain"),
                "ingest_seconds": round(time.perf_counter() - t0, 3)}
        self.store.create(ds_id, typed, meta)
        self.store.save_json(ds_id, "profiles", profiles)
        self.store.save_json(ds_id, "cleaning", cleaning)
        meta = self.store.meta(ds_id)
        meta["cached"] = False
        return meta

    def ingest_file(self, path: str | Path, name: str | None = None) -> dict[str, Any]:
        p = Path(path)
        return self.ingest_bytes(p.read_bytes(), p.name, name or p.stem)

    # ------------------------------------------------------------------ access
    def profile(self, ds_id: str, table: str | None = None) -> DatasetProfile:
        self.store.require(ds_id)
        table = table or self.store.primary_table(ds_id)
        key = f"{ds_id}/{table}"
        with self._lock:
            if key not in self._profiles:
                profiles = self.store.load_json(ds_id, "profiles") or {}
                if table not in profiles:
                    raise DatasetNotFoundError(f"table {table!r} not found in dataset {ds_id!r}")
                self._profiles[key] = DatasetProfile.from_dict(profiles[table])
            return self._profiles[key]

    def cleaning(self, ds_id: str, table: str | None = None) -> list[dict[str, Any]]:
        table = table or self.store.primary_table(ds_id)
        return (self.store.load_json(ds_id, "cleaning") or {}).get(table, [])

    def analysis_tables(self, ds_id: str) -> list[str]:
        """Tables users may query (raw copies are kept for audit only)."""
        return [t for t in self.store.meta(ds_id).get("tables", {}) if not t.endswith(RAW_SUFFIX)]

    def dataframe(self, ds_id: str, table: str | None = None) -> pd.DataFrame:
        return self.store.load_df(ds_id, table)

    def query_fn(self, ds_id: str, timeout_s: float | None = None) -> Callable[[str], pd.DataFrame]:
        self.store.require(ds_id)

        def run(sql: str) -> pd.DataFrame:
            return self.store.query(ds_id, sql, timeout_s=timeout_s or self.settings.sql_timeout_s)

        return run

    def list_datasets(self, include_superseded: bool = False) -> list[dict[str, Any]]:
        """Stored datasets, each marked `outdated` when an older pipeline version built it. Older copies stay on disk,
        but once the current version of a file exists only that one is listed; a file with no current version is
        listed once, as its newest copy."""
        items = self.store.list()
        for m in items:
            m["outdated"] = m.get("dataset_id") != dataset_id(m.get("name", ""), m.get("fingerprint", ""))
        if include_superseded:
            return items

        def rank(m: dict[str, Any]) -> tuple[bool, str]:
            return not m["outdated"], str(m.get("created_at", ""))

        best: dict[tuple[str, str], dict[str, Any]] = {}
        for m in items:
            key = (m.get("name", ""), m.get("fingerprint", ""))
            if key not in best or rank(m) > rank(best[key]):
                best[key] = m
        return [m for m in items if best[(m.get("name", ""), m.get("fingerprint", ""))] is m]

    # ------------------------------------------------------------------ result cache
    @staticmethod
    def cache_key(kind: str, params: dict[str, Any] | None = None) -> str:
        blob = json.dumps(params or {}, sort_keys=True, default=str)
        return f"{kind}_{hashlib.sha256(blob.encode()).hexdigest()[:12]}"

    def cached(self, ds_id: str, kind: str, params: dict[str, Any] | None = None) -> Any | None:
        return self.store.load_json(ds_id, "cache_" + self.cache_key(kind, params))

    def save_cache(self, ds_id: str, kind: str, params: dict[str, Any] | None, obj: Any) -> None:
        self.store.save_json(ds_id, "cache_" + self.cache_key(kind, params), obj)


_engine: Engine | None = None
_engine_lock = threading.Lock()


def get_engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine(get_settings())
        return _engine
