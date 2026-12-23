from __future__ import annotations

import logging
import threading
import time

from src.services import accessibility

DISABLED_ITEM = [{"wheelchair": "휠체어 대여 가능"}]
ALL_FEATURES_ITEM = [{"wheelchair": "휠체어 대여 가능", "stroller": "유모차 대여 가능"}]


def counting_fetch(features_by_id: dict[str, list[dict]]):
    calls: list[str] = []
    lock = threading.Lock()

    def fake_fetch(content_id):
        with lock:
            calls.append(content_id)
        return features_by_id.get(content_id, [])

    return fake_fetch, calls


def test_filter_content_ids_keeps_input_order_and_requires_every_feature(monkeypatch) -> None:
    ids = [str(index) for index in range(20)]
    items = {"3": DISABLED_ITEM, "7": ALL_FEATURES_ITEM, "15": ALL_FEATURES_ITEM, "18": DISABLED_ITEM}
    fake_fetch, _ = counting_fetch(items)
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    assert accessibility.filter_content_ids_by_accessibility(ids, {"disabled"}) == ["3", "7", "15", "18"]
    assert accessibility.filter_content_ids_by_accessibility(ids, {"disabled", "elderly", "child"}) == ["7", "15"]


def test_filter_content_ids_without_required_features_makes_no_call(monkeypatch) -> None:
    def fail_if_called(_content_id):
        raise AssertionError("accessibility API should not be called")

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fail_if_called)

    assert accessibility.filter_content_ids_by_accessibility(["1", "2"], set()) == ["1", "2"]


def test_filter_content_ids_stops_once_max_results_are_found(monkeypatch) -> None:
    ids = [str(index) for index in range(40)]
    fake_fetch, calls = counting_fetch({content_id: DISABLED_ITEM for content_id in ids})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    result = accessibility.filter_content_ids_by_accessibility(ids, {"disabled"}, max_results=10)

    assert 10 <= len(result) <= len(calls) < 10 + accessibility.ACCESSIBILITY_LOOKUP_WORKERS
    assert result == [content_id for content_id in ids if content_id in set(result)]


def test_one_slow_lookup_does_not_block_the_others(monkeypatch) -> None:
    release = threading.Event()

    def fetch(content_id):
        if content_id == "0":
            release.wait(5)
        return DISABLED_ITEM

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fetch)
    started = time.monotonic()
    try:
        result = accessibility.filter_content_ids_by_accessibility(
            [str(index) for index in range(30)], {"disabled"}, max_results=12
        )
    finally:
        release.set()

    assert time.monotonic() - started < 2.0
    assert "0" not in result
    assert len(result) >= 12


def test_cached_lookup_makes_no_second_call(monkeypatch) -> None:
    fake_fetch, calls = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"})
    result = accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"})

    assert result == ["1"]
    assert sorted(calls) == ["1", "2"]


def test_failed_lookup_is_dropped_logged_and_not_cached(monkeypatch, caplog) -> None:
    calls: list[str] = []

    def flaky_fetch(content_id):
        calls.append(content_id)
        if len(calls) == 1:
            raise RuntimeError("barrier-free API request failed")
        return DISABLED_ITEM

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", flaky_fetch)
    logger = logging.getLogger("test_accessibility")

    with caplog.at_level(logging.WARNING, logger="test_accessibility"):
        first = accessibility.filter_content_ids_by_accessibility(
            ["1"], {"disabled"}, logger=logger, failure_event="course_accessibility_filter_failure"
        )
    second = accessibility.filter_content_ids_by_accessibility(["1"], {"disabled"})

    assert first == []
    assert second == ["1"]
    assert calls == ["1", "1"]
    assert [record.event for record in caplog.records] == ["course_accessibility_filter_failure"]


def test_lookup_returns_within_the_time_budget(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_LOOKUP_BUDGET_SECONDS", 0.2)
    release = threading.Event()

    def hanging_fetch(content_id):
        release.wait(5)
        return DISABLED_ITEM

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", hanging_fetch)
    started = time.monotonic()
    try:
        result = accessibility.filter_content_ids_by_accessibility(
            [str(index) for index in range(40)], {"disabled"}
        )
    finally:
        release.set()

    assert result == []
    assert time.monotonic() - started < 2.0


def test_lookup_stops_after_consecutive_failures(monkeypatch) -> None:
    calls: list[str] = []
    lock = threading.Lock()

    def broken_fetch(content_id):
        with lock:
            calls.append(content_id)
        raise RuntimeError("barrier-free API returned an error")

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", broken_fetch)

    result = accessibility.filter_content_ids_by_accessibility([str(index) for index in range(300)], {"disabled"})

    limit = accessibility.ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES
    assert result == []
    assert limit <= len(calls) < limit + accessibility.ACCESSIBILITY_LOOKUP_WORKERS


def test_cache_file_round_trip_survives_a_restart(monkeypatch, tmp_path) -> None:
    cache_file = tmp_path / "cache" / "accessibility_cache.json"
    fake_fetch, calls = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    accessibility.configure_accessibility_cache(cache_file)
    accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"})
    assert cache_file.exists()

    accessibility.clear_accessibility_cache()
    accessibility.configure_accessibility_cache(cache_file)
    result = accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"})

    assert result == ["1"]
    assert sorted(calls) == ["1", "2"]


def test_corrupt_or_unknown_cache_file_starts_empty(monkeypatch, tmp_path, caplog) -> None:
    fake_fetch, calls = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    other_version = tmp_path / "other.json"
    other_version.write_text('{"version": 99, "entries": {"1": {"features": [], "fetched_at": 1}}}', encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        for path in (broken, other_version):
            accessibility.clear_accessibility_cache()
            accessibility.configure_accessibility_cache(path)
            assert accessibility.filter_content_ids_by_accessibility(["1"], {"disabled"}) == ["1"]

    assert calls == ["1", "1"]
    assert [record.event for record in caplog.records].count("accessibility_cache_load_failure") == 2


def test_bad_entries_are_skipped_when_loading(tmp_path) -> None:
    cache_file = tmp_path / "cache.json"
    cache_file.write_text(
        '{"version": 1, "entries": {"1": {"features": ["disabled"], "fetched_at": %f},'
        ' "2": {"features": "disabled"}, "3": "oops"}}' % time.time(),
        encoding="utf-8",
    )

    accessibility.configure_accessibility_cache(cache_file)

    assert set(accessibility._features_cache) == {"1"}


def test_expired_entry_is_fetched_again(monkeypatch) -> None:
    fake_fetch, calls = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    accessibility._features_cache["1"] = (
        frozenset(),
        time.time() - accessibility.ACCESSIBILITY_CACHE_TTL_SECONDS - 1,
    )

    assert accessibility.filter_content_ids_by_accessibility(["1"], {"disabled"}) == ["1"]
    assert calls == ["1"]


def test_no_cache_file_is_written_without_a_path(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    fake_fetch, _ = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    accessibility.filter_content_ids_by_accessibility(["1"], {"disabled"})

    assert list(tmp_path.iterdir()) == []


def test_cache_save_failure_only_logs(monkeypatch, tmp_path, caplog) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("", encoding="utf-8")
    fake_fetch, _ = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    accessibility.configure_accessibility_cache(blocker / "cache.json")

    with caplog.at_level(logging.WARNING):
        result = accessibility.filter_content_ids_by_accessibility(["1"], {"disabled"})

    assert result == ["1"]
    assert "accessibility_cache_save_failure" in [record.event for record in caplog.records]
