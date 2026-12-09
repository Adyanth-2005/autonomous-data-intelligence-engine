"""Runtime settings and hardware profiles.

Every value can be overridden with an environment variable (DIE_<FIELD>, e.g.
DIE_LLM_MODEL=llama3.1:8b) or by choosing a profile with DIE_PROFILE.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    profile: str = "rtx5090"
    # Local LLM (Ollama)
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.8:27b"  # measured best of three local models: eval/LLM_COMPARISON.md
    embed_model: str = "nomic-embed-text"
    llm_enabled: bool = True
    llm_timeout_s: float = 300.0
    llm_num_ctx: int = 8192
    llm_max_concurrency: int = 2
    # GPU models
    use_gpu: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_enabled: bool = True
    foundation_forecaster: str = "amazon/chronos-2"
    foundation_forecaster_enabled: bool = True
    # Storage
    data_dir: Path = ROOT / "data"
    store_dir: Path = ROOT / "data" / "store"
    cache_dir: Path = ROOT / ".cache"
    # Safety / limits
    sql_max_rows: int = 1000
    sql_timeout_s: float = 20.0
    max_upload_mb: int = 1024
    # Analysis
    forecast_folds: int = 3
    anomaly_z_threshold: float = 3.5


PROFILES: dict[str, dict[str, Any]] = {
    # Full GPU stack: 27B local LLM, CUDA XGBoost, Chronos-2, cross-encoder reranker.
    "rtx5090": {},
    # Runs on a laptop without a big GPU.
    "cpu-lite": dict(
        llm_model="llama3.1:8b",
        use_gpu=False,
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_num_ctx=4096,
        foundation_forecaster_enabled=False,
    ),
    # No LLM at all: every module falls back to deterministic logic.
    "offline": dict(
        llm_enabled=False,
        use_gpu=False,
        reranker_enabled=False,
        foundation_forecaster_enabled=False,
    ),
}


def _cast(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, Path):
        return Path(value)
    return value


def load_settings(**overrides: Any) -> Settings:
    profile = overrides.pop("profile", None) or os.getenv("DIE_PROFILE", "rtx5090")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose one of {sorted(PROFILES)}")
    settings = replace(Settings(profile=profile), **PROFILES[profile])
    env_values: dict[str, Any] = {}
    for f in fields(Settings):
        env_name = f"DIE_{f.name.upper()}"
        if f.name != "profile" and env_name in os.environ:
            env_values[f.name] = _cast(os.environ[env_name], getattr(settings, f.name))
    settings = replace(settings, **{**env_values, **overrides})  # explicit overrides win over DIE_* variables
    for folder in (settings.data_dir, settings.store_dir, settings.cache_dir):
        Path(folder).mkdir(parents=True, exist_ok=True)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
