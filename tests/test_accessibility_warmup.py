from __future__ import annotations

import dataclasses
import threading
import time

from fastapi.testclient import TestClient

from src.api import app as app_module
from src.inference import runtime as runtime_state
from src.services import accessibility

DISABLED_ITEM = [{"wheelchair": "휠체어 대여 가능"}]


class FakeRuntime:
    def __init__(self, candidates_by_area: dict[str, list[str]]) -> None:
        self.candidates_by_area = candidates_by_area

    def candidate_content_ids_for_area(self, area_code):
        return list(self.candidates_by_area.get(area_code, []))


def recording_fetch(delay: float = 0.0, fail: bool = False):
    calls: list[str] = []
    lock = threading.Lock()

    def fetch(content_id):
        with lock:
            calls.append(content_id)
        if delay:
            time.sleep(delay)
        if fail:
            raise RuntimeError("barrier-free API request failed")
        return DISABLED_ITEM

    return fetch, calls


def test_warmup_ids_go_round_robin_over_areas_then_static_lists() -> None:
    runtime = FakeRuntime({"11000": ["s1", "s2", "s3"], "26000": ["b1"], "48120": ["c1", "c2"]})

    ids = accessibility.warmup_content_ids(runtime)

    assert ids[:6] == ["s1", "b1", "c1", "s2", "c2", "s3"]
    static_ids = [cid for area_ids in accessibility.FALLBACK_CONTENT_IDS_BY_AREA.values() for cid in area_ids]
    assert ids[6:] == list(dict.fromkeys(static_ids))


def test_warmup_skips_cached_ids_and_respects_its_budget(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_WARMUP_DAILY_BUDGET", 3)
    fetch, calls = recording_fetch()
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)
    accessibility._features_cache["1"] = (frozenset({"disabled"}), time.time())

    first = accessibility.warm_up_accessibility_cache(["1", "2", "3", "4", "5"])
    second = accessibility.warm_up_accessibility_cache(["6"])

    assert calls == ["2", "3", "4"]
    assert first["stop_reason"] == second["stop_reason"] == "warmup_budget"
    assert first["cached"] == 3


def test_warmup_stops_at_the_daily_budget(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_DAILY_CALL_BUDGET", 2)
    fetch, calls = recording_fetch()
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)

    summary = accessibility.warm_up_accessibility_cache([str(index) for index in range(10)])

    assert calls == ["0", "1"]
    assert summary["stop_reason"] == "daily_budget"


def test_warmup_stops_after_consecutive_failures(monkeypatch) -> None:
    fetch, calls = recording_fetch(fail=True)
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)

    summary = accessibility.warm_up_accessibility_cache([str(index) for index in range(50)])

    assert len(calls) == accessibility.ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES
    assert summary["stop_reason"] == "consecutive_failures"


def test_warmup_budget_is_kept_across_restarts(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_WARMUP_DAILY_BUDGET", 4)
    fetch, calls = recording_fetch()
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)
    cache_file = tmp_path / "cache.json"

    accessibility.configure_accessibility_cache(cache_file)
    accessibility.warm_up_accessibility_cache(["1", "2", "3"])
    accessibility.clear_accessibility_cache()
    accessibility.configure_accessibility_cache(cache_file)
    accessibility.warm_up_accessibility_cache(["1", "2", "3", "4", "5", "6"])

    assert calls == ["1", "2", "3", "4"]


def start_app_with_cache(monkeypatch, cache_path, runtime) -> None:
    monkeypatch.setattr(
        app_module, "SETTINGS", dataclasses.replace(app_module.SETTINGS, accessibility_cache_path=cache_path)
    )
    monkeypatch.setattr(runtime_state, "initialize_runtimes", lambda: setattr(runtime_state, "SHARED_RUNTIME", runtime))
    monkeypatch.setattr(runtime_state, "SHARED_RUNTIME", None)
    monkeypatch.setattr(accessibility, "_api_key_configured", lambda: True)


def test_startup_warmup_runs_in_the_background_and_stops_on_shutdown(monkeypatch, tmp_path) -> None:
    runtime = FakeRuntime({"11000": [f"9{index:04d}" for index in range(200)]})
    fetch, calls = recording_fetch(delay=0.05)
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)
    cache_file = tmp_path / "cache.json"
    start_app_with_cache(monkeypatch, cache_file, runtime)

    started = time.monotonic()
    with TestClient(app_module.app) as client:
        assert time.monotonic() - started < 1.0
        assert client.get("/live").status_code == 200
        time.sleep(0.3)
    thread = accessibility._warmup_thread

    assert thread is not None and not thread.is_alive()
    assert 0 < len(calls) < 200
    assert cache_file.exists()


def test_startup_without_cache_path_starts_no_warmup(monkeypatch) -> None:
    def fail_if_called(_content_id):
        raise AssertionError("accessibility API should not be called")

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fail_if_called)
    monkeypatch.setattr(accessibility, "_warmup_thread", None)
    start_app_with_cache(monkeypatch, None, FakeRuntime({"11000": ["1"]}))

    with TestClient(app_module.app) as client:
        assert client.get("/live").status_code == 200

    assert accessibility._warmup_thread is None
