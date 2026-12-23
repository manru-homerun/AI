from __future__ import annotations

import logging
import threading
import time
from urllib.error import HTTPError

import pytest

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


def test_budget_stops_api_calls_for_the_day(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_DAILY_CALL_BUDGET", 3)
    monkeypatch.setattr(accessibility, "notify_discord", lambda **_kwargs: None)
    fake_fetch, calls = counting_fetch({})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)

    result = accessibility.filter_content_ids_by_accessibility([str(index) for index in range(30)], {"disabled"})

    assert result == []
    assert len(calls) == 3
    assert accessibility.daily_call_count() == 3


def test_expired_entry_is_used_when_the_budget_is_used_up(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_DAILY_CALL_BUDGET", 0)
    monkeypatch.setattr(accessibility, "notify_discord", lambda **_kwargs: None)
    fake_fetch, calls = counting_fetch({})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    expired = time.time() - accessibility.ACCESSIBILITY_CACHE_TTL_SECONDS - 1
    accessibility._features_cache["1"] = (frozenset({"disabled"}), expired)

    assert accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"}) == ["1"]
    assert calls == []


def test_daily_count_resets_on_a_new_kst_day(monkeypatch) -> None:
    monkeypatch.setattr(accessibility, "ACCESSIBILITY_DAILY_CALL_BUDGET", 2)
    monkeypatch.setattr(accessibility, "notify_discord", lambda **_kwargs: None)
    fake_fetch, calls = counting_fetch({})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    today = {"value": "2026-12-24"}
    monkeypatch.setattr(accessibility, "kst_today", lambda: today["value"])

    accessibility.filter_content_ids_by_accessibility(["1", "2", "3"], {"disabled"})
    today["value"] = "2026-12-25"
    accessibility.filter_content_ids_by_accessibility(["3", "4", "5"], {"disabled"})

    assert sorted(calls) == ["1", "2", "3", "4"]


def test_kst_day_starts_at_midnight_kst() -> None:
    assert accessibility.KST.utcoffset(None).total_seconds() == 9 * 3600


class FakeBodyResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.body


@pytest.mark.parametrize(
    "response",
    [
        "http_429",
        b"<OpenAPI_ServiceResponse><cmmMsgHeader><returnAuthMsg>LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR"
        b"</returnAuthMsg><returnReasonCode>22</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>",
        b'{"response":{"header":{"resultCode":"22","resultMsg":"daily limit"}}}',
    ],
)
def test_quota_response_marks_the_day_used_up_and_alerts_once(monkeypatch, response) -> None:
    def fake_urlopen(url, timeout):
        if response == "http_429":
            raise HTTPError(url, 429, "Too Many Requests", hdrs=None, fp=None)
        return FakeBodyResponse(response)

    alerts: list[str] = []
    monkeypatch.setattr(accessibility, "urlopen", fake_urlopen)
    monkeypatch.setattr(accessibility, "data_openapi_key", lambda: "plain-key")
    monkeypatch.setattr(accessibility, "notify_discord", lambda **kwargs: alerts.append(kwargs["event"]))

    with pytest.raises(accessibility.AccessibilityQuotaExceeded):
        accessibility.fetch_barrierfree_detail_items("1")
    first = accessibility.filter_content_ids_by_accessibility([str(index) for index in range(20)], {"disabled"})
    second = accessibility.filter_content_ids_by_accessibility(["99"], {"disabled"})

    assert first == second == []
    assert accessibility.daily_call_count() == accessibility.ACCESSIBILITY_DAILY_CALL_BUDGET
    assert alerts.count("accessibility_quota_exceeded") == 1
    assert alerts.count("accessibility_daily_budget_exhausted") == 1


def test_daily_count_is_saved_in_the_cache_file(monkeypatch, tmp_path) -> None:
    cache_file = tmp_path / "cache.json"
    fake_fetch, _ = counting_fetch({"1": DISABLED_ITEM})
    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", fake_fetch)
    accessibility.configure_accessibility_cache(cache_file)

    accessibility.filter_content_ids_by_accessibility(["1", "2"], {"disabled"})
    accessibility.clear_accessibility_cache()
    accessibility.configure_accessibility_cache(cache_file)

    assert accessibility.daily_call_count() == 2


def test_api_call_results_are_counted_in_metrics(monkeypatch) -> None:
    from src.core import metrics

    def value(result: str) -> float:
        return metrics.registry.get_sample_value("api_accessibility_api_calls_total", {"result": result}) or 0.0

    def flaky_fetch(content_id):
        if content_id == "2":
            raise RuntimeError("barrier-free API request failed")
        return DISABLED_ITEM

    monkeypatch.setattr(accessibility, "fetch_barrierfree_detail_items", flaky_fetch)
    before = {result: value(result) for result in ("ok", "error")}

    accessibility.filter_content_ids_by_accessibility(["1", "2", "3"], {"disabled"})

    assert value("ok") - before["ok"] == 2
    assert value("error") - before["error"] == 1
