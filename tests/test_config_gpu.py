"""Settings profiles and environment overrides; GPU device rules and lazy model loading."""
from __future__ import annotations

import importlib.metadata as md
from collections import deque
from pathlib import Path

import pytest

from dataintel import gpu
from dataintel.config import PROFILES, load_settings


def test_profiles(tmp_path):
    offline = load_settings(profile="offline", cache_dir=tmp_path / "c", data_dir=tmp_path, store_dir=tmp_path / "s")
    assert not (offline.llm_enabled or offline.use_gpu or offline.reranker_enabled
                or offline.foundation_forecaster_enabled)
    lite = load_settings(profile="cpu-lite", cache_dir=tmp_path / "c", data_dir=tmp_path, store_dir=tmp_path / "s")
    assert lite.llm_model == "llama3.1:8b" and not lite.use_gpu and lite.llm_enabled
    assert set(PROFILES) == {"rtx5090", "cpu-lite", "offline"}
    with pytest.raises(ValueError, match="Unknown profile"):
        load_settings(profile="tpu")


def test_environment_overrides_are_cast_to_the_field_type(monkeypatch, tmp_path):
    monkeypatch.setenv("DIE_PROFILE", "cpu-lite")
    monkeypatch.setenv("DIE_SQL_MAX_ROWS", "5")
    monkeypatch.setenv("DIE_LLM_ENABLED", "no")
    monkeypatch.setenv("DIE_ANOMALY_Z_THRESHOLD", "4.5")
    monkeypatch.setenv("DIE_LLM_MODEL", "gemma4:31b")
    monkeypatch.setenv("DIE_CACHE_DIR", str(tmp_path / "cache"))
    s = load_settings(data_dir=tmp_path / "d", store_dir=tmp_path / "s", sql_timeout_s=3.0)
    assert s.profile == "cpu-lite" and s.sql_max_rows == 5 and s.llm_enabled is False
    assert s.anomaly_z_threshold == 4.5 and s.llm_model == "gemma4:31b" and s.sql_timeout_s == 3.0
    assert s.cache_dir == tmp_path / "cache" and s.cache_dir.is_dir() and s.store_dir.is_dir()


def test_explicit_overrides_beat_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DIE_SQL_MAX_ROWS", "5")
    s = load_settings(profile="offline", sql_max_rows=7, data_dir=tmp_path, store_dir=tmp_path / "s",
                      cache_dir=tmp_path / "c")
    assert s.sql_max_rows == 7


def test_xgboost_uses_the_cpu_for_small_data_and_without_a_gpu(monkeypatch, settings):
    import dataclasses

    gpu_on = dataclasses.replace(settings, use_gpu=True)
    monkeypatch.setattr(gpu, "cuda_available", lambda: True)
    assert gpu.xgb_device(gpu_on, gpu.XGB_GPU_MIN_ROWS - 1) == "cpu"
    assert gpu.xgb_device(gpu_on, gpu.XGB_GPU_MIN_ROWS) == "cuda"
    assert gpu.xgb_device(gpu_on) == "cuda" and gpu.torch_device(gpu_on) == "cuda"
    assert gpu.xgb_device(settings, 10**6) == "cpu" and gpu.torch_device(settings) == "cpu"
    monkeypatch.setattr(gpu, "cuda_available", lambda: False)
    assert gpu.xgb_device(gpu_on, 10**6) == "cpu"


def test_models_load_once_and_failures_are_remembered():
    gpu.reset_models()
    calls = {"ok": 0, "bad": 0}

    def ok():
        calls["ok"] += 1
        return "model"

    def bad():
        calls["bad"] += 1
        raise OSError("weights not downloaded")

    try:
        assert gpu._load("test_ok", ok) == "model" and gpu._load("test_ok", ok) == "model"
        assert gpu._load("test_bad", bad) is None and gpu._load("test_bad", bad) is None
        assert calls == {"ok": 1, "bad": 1}
        status = gpu.model_status()
        assert "test_ok" in status["loaded"] and "OSError" in status["failed"]["test_bad"]
        assert "test_ok" in status["load_seconds"]
    finally:
        gpu.reset_models()


def test_disabled_models_are_never_loaded(settings):
    assert gpu.load_chronos(settings) is None and gpu.load_reranker(settings) is None


def test_package_metadata_is_cached_on_disk(monkeypatch, tmp_path):
    calls = {"n": 0}

    def slow_original():
        calls["n"] += 1
        return {"yaml": ["PyYAML"]}

    monkeypatch.setattr(md, "packages_distributions", slow_original)
    gpu.install_metadata_cache(tmp_path)
    gpu.install_metadata_cache(tmp_path)  # idempotent
    assert md.packages_distributions() == {"yaml": ["PyYAML"]}
    assert md.packages_distributions() == {"yaml": ["PyYAML"]}
    assert calls["n"] == 1 and (Path(tmp_path) / "packages_distributions.json").exists()


def test_gpu_stats_never_raise():
    stats = gpu.gpu_stats()
    assert "available" in stats and "models" in stats


class FakeNVML:
    """A stand-in for pynvml: GPU 0 at a set load, counting nvmlInit calls."""
    NVML_TEMPERATURE_GPU = 0

    def __init__(self, load: int = 37) -> None:
        self.inits, self.load = 0, load

    def nvmlInit(self):
        self.inits += 1

    def nvmlDeviceGetHandleByIndex(self, i):
        return "gpu0"

    def nvmlDeviceGetName(self, h):
        return b"Test GPU"

    def nvmlDeviceGetMemoryInfo(self, h):
        return type("M", (), {"used": 20 * 2**30, "total": 24 * 2**30})()

    def nvmlDeviceGetUtilizationRates(self, h):
        return type("U", (), {"gpu": self.load})()

    def nvmlDeviceGetTemperature(self, h, kind):
        return 41

    def nvmlDeviceGetPowerUsage(self, h):
        return 88_000


@pytest.fixture
def fake_nvml(monkeypatch):
    import sys

    nvml = FakeNVML()
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(gpu, "start_sampler", lambda every_s=gpu.SAMPLE_EVERY_S: True)  # no thread in tests
    monkeypatch.setattr(gpu, "_samples", deque(maxlen=150))  # apart from a sampler the API tests started
    gpu.reset_telemetry()
    yield nvml
    gpu.reset_telemetry()


def test_gpu_load_reports_the_recent_peak_and_mean_not_only_this_instant(fake_nvml):
    import time

    now = time.monotonic()
    gpu._samples.extend([(now - 30, 99), (now - 3, 86), (now - 2, 40), (now - 1, 0)])  # 30 s ago is outside
    fake_nvml.load = 0
    stats = gpu.gpu_stats()
    assert stats["utilization_pct"] == 0 and stats["utilization_peak_pct"] == 86
    assert stats["utilization_avg_pct"] == pytest.approx(42.0) and stats["samples"] == 3 and stats["window_s"] == 10
    assert stats["name"] == "Test GPU" and stats["memory_total_mb"] == 24 * 1024 and stats["power_w"] == 88
    gpu.gpu_stats()
    assert fake_nvml.inits == 1  # NVML is set up once, not on every request


def test_a_burst_seen_now_is_never_reported_as_a_lower_peak(fake_nvml):
    fake_nvml.load = 73
    stats = gpu.gpu_stats()  # no samples yet
    assert stats["utilization_peak_pct"] == 73 and stats["utilization_avg_pct"] == 73


def test_without_nvml_the_stats_say_so(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pynvml", None)  # import fails
    gpu.reset_telemetry()
    try:
        stats = gpu.gpu_stats()
        assert stats["available"] is False and stats["error"] and gpu.start_sampler() is False
    finally:
        gpu.reset_telemetry()


def test_the_sampler_thread_fills_the_window(monkeypatch):
    import sys
    import time

    nvml = FakeNVML(load=55)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    gpu.reset_telemetry()
    monkeypatch.setattr(gpu, "_sampler", [])
    monkeypatch.setattr(gpu, "_samples", deque(maxlen=150))
    try:
        assert gpu.start_sampler(every_s=0.01) and gpu.start_sampler(every_s=0.01)
        assert len(gpu._sampler) == 1  # one thread, however often it is asked
        deadline = time.monotonic() + 5
        while not gpu.recent_load() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gpu.recent_load()["peak"] == 55
    finally:
        nvml.nvmlDeviceGetUtilizationRates = None  # the daemon thread's later reads fail quietly and are skipped
        gpu.reset_telemetry()


def test_reranker_warm_up_scores_one_question_sized_batch(monkeypatch, settings):
    seen = []

    class Reranker:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            seen.append(len(pairs))
            return [0.5] * len(pairs)

    monkeypatch.setattr(gpu, "load_reranker", lambda s: Reranker())
    assert gpu.warm_reranker(settings) is not None and seen == [20]
    assert "reranker_warmup" in gpu.model_status()["load_seconds"]
    monkeypatch.setattr(gpu, "load_reranker", lambda s: None)
    assert gpu.warm_reranker(settings) is None
