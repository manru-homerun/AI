from __future__ import annotations

import logging

from src.core.config import Settings
from src.core import alerting, metrics
from src.inference import runtime as runtime_state


class DummySharedRuntime:
    def __init__(self, artifact_dir):
        self.artifact_dir = artifact_dir
        self.model_version = "dummy-v1"


def model_info_versions() -> list[str]:
    return [sample.labels["model_version"] for sample in metrics.model_info.collect()[0].samples]


def test_initialize_runtimes_logs_success(monkeypatch, tmp_path, caplog) -> None:
    artifact_dir = tmp_path / "shared"
    artifact_dir.mkdir()
    settings = Settings(shared_gru_artifact_dir=artifact_dir)
    monkeypatch.setattr(runtime_state, "OnnxSharedNextPoiRuntime", DummySharedRuntime)
    caplog.set_level(logging.INFO)

    runtime_state.initialize_runtimes(settings)

    assert runtime_state.SHARED_RUNTIME is not None
    assert runtime_state.RUNTIME is runtime_state.SHARED_RUNTIME
    assert runtime_state.COURSE_RUNTIME is runtime_state.SHARED_RUNTIME
    assert runtime_state.SHARED_RUNTIME_ERROR is None
    assert runtime_state.RUNTIME_ERROR is None
    assert runtime_state.COURSE_RUNTIME_ERROR is None
    assert "shared next-POI GRU runtime initialized" in caplog.text
    record = next(item for item in caplog.records if getattr(item, "event", None) == "runtime_initialized")
    assert record.runtime == "shared_next_poi_gru"
    assert runtime_state.health_payload()["model_version"] == "dummy-v1"
    assert model_info_versions() == ["dummy-v1"]


def test_initialize_runtimes_logs_shared_gru_failure_with_exception(monkeypatch, tmp_path, caplog) -> None:
    artifact_dir = tmp_path / "shared"
    artifact_dir.mkdir()
    settings = Settings(shared_gru_artifact_dir=artifact_dir)

    def fail_load(_artifact_dir):
        raise RuntimeError("shared load failed")

    monkeypatch.setattr(runtime_state, "OnnxSharedNextPoiRuntime", fail_load)
    alert_calls = []

    def spy_notify(*args, **kwargs):
        alert_calls.append((args, kwargs))
        return alerting.notify_discord(*args, **kwargs)

    monkeypatch.setattr(runtime_state, "notify_discord", spy_notify)
    caplog.set_level(logging.ERROR)

    runtime_state.initialize_runtimes(settings)

    assert runtime_state.SHARED_RUNTIME is None
    assert runtime_state.RUNTIME is None
    assert runtime_state.COURSE_RUNTIME is None
    assert runtime_state.SHARED_RUNTIME_ERROR == "shared load failed"
    assert runtime_state.RUNTIME_ERROR == "shared load failed"
    assert runtime_state.COURSE_RUNTIME_ERROR == "shared load failed"
    assert "shared next-POI GRU runtime initialization failed" in caplog.text
    assert "shared load failed" in caplog.text
    record = next(item for item in caplog.records if getattr(item, "event", None) == "runtime_initialization_failure")
    assert record.runtime == "shared_next_poi_gru"
    assert record.error_type == "RuntimeError"
    assert record.alert is True
    assert record.alert_severity == "CRITICAL"
    assert [call[1]["event"] for call in alert_calls] == ["runtime_initialization_failure"]
    assert runtime_state.health_payload()["model_version"] is None
    assert model_info_versions() == []


def test_model_info_keeps_only_the_latest_version() -> None:
    metrics.set_model_info("old-version")
    metrics.set_model_info("new-version")
    assert model_info_versions() == ["new-version"]
    metrics.set_model_info(None)
    assert model_info_versions() == []


def test_runtime_reads_model_version_from_the_artifact() -> None:
    from src.core.config import DEFAULT_SHARED_GRU_ARTIFACT_DIR
    from src.inference.shared_next_poi import OnnxSharedNextPoiRuntime

    assert OnnxSharedNextPoiRuntime(DEFAULT_SHARED_GRU_ARTIFACT_DIR).model_version == "shared-next-poi-gru-v1"
