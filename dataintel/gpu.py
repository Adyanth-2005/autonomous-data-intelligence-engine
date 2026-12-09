"""GPU helpers: device choice, lazily loaded GPU models, and live telemetry (NVML).

Models are loaded with local_files_only=True: nothing is downloaded at run time
(see scripts/download_models.py). If a model is missing the caller gets None
and falls back to a CPU method.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .config import Settings

log = logging.getLogger(__name__)
_lock = threading.Lock()
_models: dict[str, Any] = {}
_errors: dict[str, str] = {}
load_seconds: dict[str, float] = {}


def install_metadata_cache(cache_dir: Path) -> None:
    """Cache importlib.metadata.packages_distributions() on disk.

    transformers calls it on import; it opens the RECORD file of every installed package, which took 12 s of a
    47 s cold start on the development laptop (Windows, 217 packages). Its answer only changes when packages are
    installed or removed, so it is keyed by the names of every *.dist-info / *.egg-info folder on sys.path
    (names carry versions) and recomputed whenever that list changes.
    """
    import importlib.metadata as md

    if getattr(md.packages_distributions, "_dataintel_cached", False):
        return
    original = md.packages_distributions
    path = Path(cache_dir) / "packages_distributions.json"

    def fingerprint() -> str:
        names: list[str] = []
        for entry in sys.path:
            try:
                names += [f"{entry}|{n}" for n in os.listdir(entry or ".") if n.endswith((".dist-info", ".egg-info"))]
            except OSError:
                continue
        return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:20]

    def packages_distributions() -> dict[str, list[str]]:
        key = fingerprint()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("key") == key:
                return {k: list(v) for k, v in data["mapping"].items()}
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        mapping = {k: list(v) for k, v in original().items()}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"key": key, "mapping": mapping}), encoding="utf-8")
        except OSError:
            pass
        return mapping

    packages_distributions._dataintel_cached = True  # type: ignore[attr-defined]
    md.packages_distributions = packages_distributions  # type: ignore[assignment]


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - torch missing
        return False


def torch_device(settings: Settings) -> str:
    return "cuda" if settings.use_gpu and cuda_available() else "cpu"


# Below this many training rows XGBoost is faster on the CPU: kernel launches and host-device copies dominate
# (measured: 0.40 s per fold on CUDA vs 0.10 s on the CPU for a 730-day series). Above it the GPU wins.
XGB_GPU_MIN_ROWS = 20_000


def xgb_device(settings: Settings, n_rows: int | None = None) -> str:
    if n_rows is not None and n_rows < XGB_GPU_MIN_ROWS:
        return "cpu"
    return "cuda" if settings.use_gpu and cuda_available() else "cpu"


def _load(key: str, loader: Any) -> Any:
    with _lock:
        if key in _models:
            return _models[key]
        if key in _errors:
            return None
        try:
            t0 = time.perf_counter()
            model = loader()
            _models[key] = model
            load_seconds[key] = round(time.perf_counter() - t0, 1)
            return model
        except Exception as e:  # model not downloaded, no GPU memory, ...
            _errors[key] = f"{type(e).__name__}: {str(e)[:200]}"
            log.warning("could not load %s: %s", key, _errors[key])
            return None


def load_chronos(settings: Settings) -> Any:
    if not settings.foundation_forecaster_enabled:
        return None

    def loader() -> Any:
        install_metadata_cache(settings.cache_dir)
        from chronos import BaseChronosPipeline

        return BaseChronosPipeline.from_pretrained(settings.foundation_forecaster, device_map=torch_device(settings),
                                                   local_files_only=True)

    return _load("chronos", loader)


def load_reranker(settings: Settings) -> Any:
    if not settings.reranker_enabled:
        return None

    def loader() -> Any:
        install_metadata_cache(settings.cache_dir)
        import torch
        from sentence_transformers import CrossEncoder

        dev = torch_device(settings)
        kwargs: dict[str, Any] = {"device": dev, "local_files_only": True, "max_length": 512}
        if dev == "cuda":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        return CrossEncoder(settings.reranker_model, **kwargs)

    return _load("reranker", loader)


def warm_reranker(settings: Settings) -> float | None:
    """Load the reranker and score one batch shaped like a real question (20 passages cut at 512 tokens). The first
    batch after a load is slow while CUDA sets up its kernels (9.4 s measured, against 0.1-0.2 s afterwards), so the
    API pays it at start-up instead of the first visitor. Returns the seconds it took, or None without a reranker."""
    model = load_reranker(settings)
    if model is None:
        return None
    t0 = time.perf_counter()
    passage = "Total revenue by region and month, with the change against the previous period. " * 40
    model.predict([("Why did revenue change in March?", passage)] * 20, batch_size=32, show_progress_bar=False)
    load_seconds["reranker_warmup"] = round(time.perf_counter() - t0, 1)
    return load_seconds["reranker_warmup"]


def model_status() -> dict[str, Any]:
    return {"loaded": sorted(_models), "failed": dict(_errors), "load_seconds": dict(load_seconds)}


def reset_models() -> None:
    with _lock:
        _models.clear()
        _errors.clear()


# --------------------------------------------------------------------------- live telemetry (NVML)
# NVML's utilisation figure covers only the last fraction of a second. Read once every 5 s (what the status capsule
# did), it nearly always showed 0%: the GPU works in bursts of a few seconds while the model writes an answer or a
# reranker or forecast runs, and is idle in between. A background thread now samples five times a second, so the page
# can show the recent peak and average next to the live value.

SAMPLE_EVERY_S = 0.2
WINDOW_S = 10.0
_nvml: dict[str, Any] = {}  # lib, handle and name of GPU 0, set up once per process
_nvml_error: list[str] = []  # why NVML is unavailable (no NVIDIA driver, no GPU)
_nvml_lock = threading.Lock()
_samples: deque[tuple[float, int]] = deque(maxlen=int(3 * WINDOW_S / SAMPLE_EVERY_S))
_sampler: list[threading.Thread] = []


def _nvml_device() -> dict[str, Any] | None:
    """pynvml and the handle of GPU 0, initialised once (nvmlInit used to run on every request)."""
    if _nvml or _nvml_error:
        return _nvml or None
    with _nvml_lock:
        if not _nvml and not _nvml_error:
            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                name = pynvml.nvmlDeviceGetName(handle)
                _nvml.update(lib=pynvml, handle=handle, name=name.decode() if isinstance(name, bytes) else str(name))
            except Exception as e:
                _nvml_error.append(f"{type(e).__name__}: {str(e)[:200]}")
    return _nvml or None


def _sample_loop(dev: dict[str, Any], every_s: float, samples: deque[tuple[float, int]]) -> None:
    while True:
        try:
            samples.append((time.monotonic(), int(dev["lib"].nvmlDeviceGetUtilizationRates(dev["handle"]).gpu)))
        except Exception:  # a driver hiccup: skip this sample
            pass
        time.sleep(every_s)


def start_sampler(every_s: float = SAMPLE_EVERY_S) -> bool:
    """Start the background sampler once (a daemon thread; one NVML call every `every_s`). False without a GPU."""
    dev = _nvml_device()
    if dev is None:
        return False
    with _nvml_lock:
        if not _sampler:
            t = threading.Thread(target=_sample_loop, args=(dev, every_s, _samples), name="gpu-sampler", daemon=True)
            t.start()
            _sampler.append(t)
    return True


def recent_load(window_s: float = WINDOW_S) -> dict[str, Any]:
    """Peak and mean GPU load over the last `window_s` seconds, from the sampler ({} before it has samples)."""
    now = time.monotonic()
    vals = [u for t, u in list(_samples) if now - t <= window_s]
    if not vals:
        return {}
    return {"peak": max(vals), "avg": round(sum(vals) / len(vals), 1), "samples": len(vals)}


def reset_telemetry() -> None:
    """Forget the NVML handle and the samples (tests)."""
    with _nvml_lock:
        _nvml.clear()
        _nvml_error.clear()
        _samples.clear()


def gpu_stats() -> dict[str, Any]:
    """Memory, temperature and power of GPU 0, its load now and its recent peak and mean load. Never raises."""
    dev = _nvml_device()
    if dev is None:
        return {"available": False, "error": (_nvml_error or ["NVML unavailable"])[0], "models": model_status()}
    start_sampler()
    lib, h = dev["lib"], dev["handle"]
    try:
        mem = lib.nvmlDeviceGetMemoryInfo(h)
        now = int(lib.nvmlDeviceGetUtilizationRates(h).gpu)
        try:
            temp = lib.nvmlDeviceGetTemperature(h, lib.NVML_TEMPERATURE_GPU)
        except Exception:
            temp = None
        try:
            power = lib.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:
            power = None
        recent = recent_load()
        return {
            "available": True,
            "name": dev["name"],
            "memory_used_mb": round(mem.used / 2**20),
            "memory_total_mb": round(mem.total / 2**20),
            "utilization_pct": now,
            # recent figures include this reading, so a burst seen now is never reported as a lower peak
            "utilization_peak_pct": max(now, int(recent.get("peak", now))),
            "utilization_avg_pct": float(recent.get("avg", now)),
            "window_s": WINDOW_S,
            "samples": int(recent.get("samples", 0)),
            "temperature_c": temp,
            "power_w": power,
            "models": model_status(),
        }
    except Exception as e:
        return {"available": False, "error": str(e)[:200], "models": model_status()}
