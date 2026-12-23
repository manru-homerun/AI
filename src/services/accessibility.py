from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from src.core.alerting import notify_discord
from src.core.logging import get_logger
from src.core.metrics import record_accessibility_api_call
from src.fallback.travel import (
    FALLBACK_CONTENT_IDS_BY_AREA,
    build_openapi_url,
    data_openapi_key,
    parse_openapi_items,
)
from src.schemas.travel import RecommendItem


logger = get_logger(__name__)


BARRIERFREE_DETAIL_BASE_URL = "https://apis.data.go.kr/B551011/KorWithService2/detailWithTour2"
BARRIERFREE_MOBILE_APP = "kor_travel_recommendation"
BARRIERFREE_TIMEOUT_SECONDS = 5.0
ACCESSIBILITY_LOOKUP_WORKERS = 8
ACCESSIBILITY_LOOKUP_BUDGET_SECONDS = 8.0
# Stop a lookup run after this many failures in a row (the API is likely down).
ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES = 8
# Barrier-free details rarely change, and the API allows only 1000 calls a day.
ACCESSIBILITY_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
ACCESSIBILITY_CACHE_FILE_VERSION = 1
# Calls allowed per KST day; the rest of the API's 1000-call limit is headroom for other callers.
ACCESSIBILITY_DAILY_CALL_BUDGET = int(os.environ.get("ACCESSIBILITY_DAILY_CALL_BUDGET", "900"))
KST = timezone(timedelta(hours=9))
QUOTA_EXCEEDED_MARKER = "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS"
QUOTA_EXCEEDED_RESULT_CODE = "22"
# Startup warm-up: lookups allowed per KST day (part of the daily budget), and how often it saves.
ACCESSIBILITY_WARMUP_DAILY_BUDGET = 300
ACCESSIBILITY_WARMUP_SAVE_EVERY = 25

# content_id -> (features, fetched_at as wall-clock time, so it stays valid across restarts)
_features_cache: dict[str, tuple[frozenset[str], float]] = {}
_features_cache_lock = threading.Lock()
_cache_save_lock = threading.Lock()
_cache_path: Path | None = None
_cache_dirty = False
_daily_calls = {"date": "", "count": 0}
_warmup_calls = {"date": "", "count": 0}
_alerted: set[tuple[str, str]] = set()
_warmup_stop = threading.Event()
_warmup_thread: threading.Thread | None = None


class AccessibilityBudgetExhausted(RuntimeError):
    """Today's call budget is used up, so the API is not called."""


class AccessibilityQuotaExceeded(RuntimeError):
    """The API reported that the key's daily limit is exceeded."""

DISABLED_FIELDS = {
    "parking",
    "publictransport",
    "route",
    "ticketoffice",
    "promotion",
    "wheelchair",
    "exit",
    "elevator",
    "restroom",
    "guidesystem",
    "blindhandicapetc",
    "signguide",
    "videoguide",
    "hearingroom",
    "hearinghandicapetc",
    "handicapetc",
    "braileblock",
    "helpdog",
    "guidehuman",
    "audioguide",
    "bigprint",
    "brailepromotion",
}
ELDERLY_FIELDS = {
    "publictransport",
    "route",
    "wheelchair",
    "exit",
    "elevator",
    "restroom",
}
CHILD_FIELDS = {
    "stroller",
    "lactationroom",
    "babysparechair",
    "infantsfamilyetc",
}


def requested_accessibility_features(*, has_disabled: bool, has_elderly: bool, has_child: bool) -> set[str]:
    features: set[str] = set()
    if has_disabled:
        features.add("disabled")
    if has_elderly:
        features.add("elderly")
    if has_child:
        features.add("child")
    return features


def fetch_barrierfree_detail_items(
    content_id: str,
    service_key: str | None = None,
    base_url: str = BARRIERFREE_DETAIL_BASE_URL,
    timeout: float = BARRIERFREE_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    api_key = service_key or data_openapi_key()
    if not api_key:
        raise RuntimeError("DATA_OPENAPI_KEY is not configured")

    params: dict[str, Any] = {
        "serviceKey": api_key,
        "MobileOS": "ETC",
        "MobileApp": BARRIERFREE_MOBILE_APP,
        "_type": "json",
        "numOfRows": 10,
        "pageNo": 1,
        "contentId": str(content_id),
    }
    url = build_openapi_url(base_url, params)
    try:
        with urlopen(url, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        if exc.code == 429:
            raise AccessibilityQuotaExceeded("barrier-free API daily limit exceeded") from exc
        raise RuntimeError(f"barrier-free API request failed: {type(exc).__name__}") from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise RuntimeError(f"barrier-free API request failed: {type(exc).__name__}") from exc
    if QUOTA_EXCEEDED_MARKER in body:
        raise AccessibilityQuotaExceeded("barrier-free API daily limit exceeded")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"barrier-free API request failed: {type(exc).__name__}") from exc

    header = payload.get("response", {}).get("header", {})
    result_code = str(header.get("resultCode", ""))
    if result_code == QUOTA_EXCEEDED_RESULT_CODE:
        raise AccessibilityQuotaExceeded("barrier-free API daily limit exceeded")
    if result_code and result_code != "0000":
        raise RuntimeError("barrier-free API returned an error")
    return parse_openapi_items(payload)


def _has_accessibility_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_has_accessibility_value(nested_value) for nested_value in value.values())
    if isinstance(value, list):
        return any(_has_accessibility_value(nested_value) for nested_value in value)
    return bool(str(value).strip())


def _features_from_field_names(items: list[dict[str, Any]]) -> set[str]:
    features: set[str] = set()
    for item in items:
        for field_name, value in item.items():
            normalized_field_name = str(field_name).strip().lower()
            if normalized_field_name in DISABLED_FIELDS and _has_accessibility_value(value):
                features.add("disabled")
            if normalized_field_name in ELDERLY_FIELDS and _has_accessibility_value(value):
                features.add("elderly")
            if normalized_field_name in CHILD_FIELDS and _has_accessibility_value(value):
                features.add("child")
    return features


def accessibility_features_from_items(items: list[dict[str, Any]]) -> set[str]:
    return _features_from_field_names(items)


def clear_accessibility_cache() -> None:
    """Forget every cached lookup and the cache file path (used by tests)."""
    global _cache_path, _cache_dirty
    with _features_cache_lock:
        _features_cache.clear()
        _cache_path = None
        _cache_dirty = False
        _daily_calls.update(date="", count=0)
        _warmup_calls.update(date="", count=0)
        _alerted.clear()


def kst_today() -> str:
    return datetime.now(KST).date().isoformat()


def _reserve(counter: dict[str, Any], budget: int) -> bool:
    """Count one call for today in counter; False when today's budget is used up."""
    global _cache_dirty
    today = kst_today()
    with _features_cache_lock:
        if counter["date"] != today:
            counter.update(date=today, count=0)
        if counter["count"] >= budget:
            return False
        counter["count"] += 1
        _cache_dirty = True
        return True


def _reserve_api_call() -> bool:
    return _reserve(_daily_calls, ACCESSIBILITY_DAILY_CALL_BUDGET)


def _mark_budget_used_up() -> None:
    global _cache_dirty
    today = kst_today()
    with _features_cache_lock:
        if _daily_calls["date"] != today:
            _daily_calls.update(date=today, count=0)
        _daily_calls["count"] = max(_daily_calls["count"], ACCESSIBILITY_DAILY_CALL_BUDGET)
        _cache_dirty = True


def daily_call_count() -> int:
    with _features_cache_lock:
        return _daily_calls["count"] if _daily_calls["date"] == kst_today() else 0


def _alert_once_per_day(event: str, message: str) -> None:
    key = (event, kst_today())
    with _features_cache_lock:
        if key in _alerted:
            return
        _alerted.add(key)
    context = {
        "event": event,
        "daily_call_count": daily_call_count(),
        "daily_call_budget": ACCESSIBILITY_DAILY_CALL_BUDGET,
        "alert": True,
        "alert_severity": "HIGH",
    }
    logger.warning(message, extra=context)
    notify_discord(event=event, severity="HIGH", message=message, context=context)


def _entries_from_file(path: Path) -> dict[str, tuple[frozenset[str], float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != ACCESSIBILITY_CACHE_FILE_VERSION:
        raise ValueError("unknown accessibility cache file version")
    for key, counter in (("calls", _daily_calls), ("warmup_calls", _warmup_calls)):
        calls = payload.get(key)
        if isinstance(calls, dict) and isinstance(calls.get("date"), str) and isinstance(calls.get("count"), int):
            with _features_cache_lock:
                counter.update(date=calls["date"], count=calls["count"])
    entries: dict[str, tuple[frozenset[str], float]] = {}
    for content_id, entry in dict(payload.get("entries") or {}).items():
        try:
            features = entry["features"]
            if not isinstance(features, list):
                continue
            entries[str(content_id)] = (frozenset(str(feature) for feature in features), float(entry["fetched_at"]))
        except (KeyError, TypeError, ValueError):
            continue
    return entries


def configure_accessibility_cache(path: Path | None) -> None:
    """Keep lookups in this file across restarts and load what it already holds.

    A missing, unreadable or unknown file starts an empty cache.
    """
    global _cache_path
    _cache_path = path
    if path is None or not path.exists():
        return
    try:
        entries = _entries_from_file(path)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "accessibility cache file could not be read; starting with an empty cache",
            extra={"event": "accessibility_cache_load_failure", "error_type": type(exc).__name__},
        )
        return
    with _features_cache_lock:
        _features_cache.update(entries)
    logger.info("accessibility cache loaded", extra={"event": "accessibility_cache_loaded", "entries": len(entries)})


def save_accessibility_cache() -> None:
    global _cache_dirty
    path = _cache_path
    if path is None:
        return
    with _cache_save_lock:
        with _features_cache_lock:
            snapshot = {
                "version": ACCESSIBILITY_CACHE_FILE_VERSION,
                "entries": {
                    content_id: {"features": sorted(features), "fetched_at": fetched_at}
                    for content_id, (features, fetched_at) in _features_cache.items()
                },
                "calls": dict(_daily_calls),
                "warmup_calls": dict(_warmup_calls),
            }
            _cache_dirty = False
        temp_path = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            os.replace(temp_path, path)
        except OSError as exc:
            with _features_cache_lock:
                _cache_dirty = True
            logger.warning(
                "accessibility cache file could not be written",
                extra={"event": "accessibility_cache_save_failure", "error_type": type(exc).__name__},
            )


def save_accessibility_cache_if_changed() -> None:
    if _cache_dirty:
        save_accessibility_cache()


def _is_fresh(cached: tuple[frozenset[str], float] | None) -> bool:
    return cached is not None and time.time() - cached[1] < ACCESSIBILITY_CACHE_TTL_SECONDS


def content_accessibility_features(content_id: str) -> set[str]:
    global _cache_dirty
    with _features_cache_lock:
        cached = _features_cache.get(content_id)
    if _is_fresh(cached):
        return set(cached[0])
    # An expired entry is still a better answer than none when the API cannot be used.
    if not _reserve_api_call():
        record_accessibility_api_call("budget_exhausted")
        _alert_once_per_day(
            "accessibility_daily_budget_exhausted",
            "barrier-free API daily call budget is used up; using cached results only",
        )
        if cached is not None:
            return set(cached[0])
        raise AccessibilityBudgetExhausted("barrier-free API daily call budget is used up")
    try:
        items = fetch_barrierfree_detail_items(content_id)
    except AccessibilityQuotaExceeded:
        record_accessibility_api_call("quota_exceeded")
        _mark_budget_used_up()
        _alert_once_per_day(
            "accessibility_quota_exceeded",
            "barrier-free API daily limit exceeded; no more calls today",
        )
        if cached is not None:
            return set(cached[0])
        raise
    except Exception:
        record_accessibility_api_call("error")
        if cached is not None:
            return set(cached[0])
        raise
    record_accessibility_api_call("ok")
    features = accessibility_features_from_items(items)
    with _features_cache_lock:
        _features_cache[content_id] = (frozenset(features), time.time())
        _cache_dirty = True
    return features


def _log_lookup_failure(
    logger: Any,
    log_extra: Mapping[str, Any] | None,
    failure_event: str,
    content_id: str,
    error_type: str,
) -> None:
    if logger is None:
        return
    logger.warning(
        "barrier-free filtering dropped candidate after API failure",
        extra={
            **(dict(log_extra or {})),
            "event": failure_event,
            "content_id": content_id,
            "fallback_reason": "accessibility_api_error",
            "error_type": error_type,
        },
    )


def filter_content_ids_by_accessibility(
    content_ids: Iterable[str],
    required_features: set[str],
    *,
    max_results: int | None = None,
    log_extra: Mapping[str, Any] | None = None,
    logger: Any = None,
    failure_event: str = "accessibility_filter_failure",
) -> list[str]:
    """Return the content IDs that have every required feature, in input order.

    Up to ACCESSIBILITY_LOOKUP_WORKERS lookups run at once, taken in input order.
    It stops once max_results accessible IDs are found or the time budget runs
    out, or after ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES failures in a row;
    lookups still running then finish in the background and fill the cache.
    A failed lookup drops the ID.
    """
    content_ids = list(content_ids)
    if not required_features:
        return content_ids
    if max_results is not None and max_results <= 0:
        return []

    deadline = time.monotonic() + ACCESSIBILITY_LOOKUP_BUDGET_SECONDS
    accessible_indexes: list[int] = []
    pending: dict[Future, int] = {}
    next_index = 0
    consecutive_failures = 0
    api_unavailable = False
    executor = ThreadPoolExecutor(max_workers=ACCESSIBILITY_LOOKUP_WORKERS)
    try:
        while (
            (max_results is None or len(accessible_indexes) < max_results)
            and consecutive_failures < ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES
            and not api_unavailable
        ):
            while next_index < len(content_ids) and len(pending) < ACCESSIBILITY_LOOKUP_WORKERS:
                future = executor.submit(content_accessibility_features, content_ids[next_index])
                pending[future] = next_index
                next_index += 1
            if not pending:
                break
            done, _ = wait(pending, timeout=max(deadline - time.monotonic(), 0.0), return_when=FIRST_COMPLETED)
            if not done:
                for index in pending.values():
                    _log_lookup_failure(logger, log_extra, failure_event, content_ids[index], "TimeoutError")
                break
            for future in done:
                index = pending.pop(future)
                exc = future.exception()
                if exc is not None:
                    consecutive_failures += 1
                    api_unavailable = api_unavailable or isinstance(
                        exc, (AccessibilityBudgetExhausted, AccessibilityQuotaExceeded)
                    )
                    _log_lookup_failure(logger, log_extra, failure_event, content_ids[index], type(exc).__name__)
                    continue
                consecutive_failures = 0
                if required_features.issubset(future.result()):
                    accessible_indexes.append(index)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    save_accessibility_cache_if_changed()
    return [content_ids[index] for index in sorted(accessible_indexes)]


def filter_recommendations_by_accessibility(
    recommendations: list[RecommendItem],
    required_features: set[str],
    *,
    log_extra: Mapping[str, Any] | None = None,
    logger: Any = None,
) -> list[RecommendItem]:
    if not required_features:
        return recommendations

    accessible_ids = set(
        filter_content_ids_by_accessibility(
            [item.content_id for item in recommendations],
            required_features,
            log_extra=log_extra,
            logger=logger,
            failure_event="recommend_accessibility_filter_failure",
        )
    )
    return [item for item in recommendations if item.content_id in accessible_ids]


def warmup_content_ids(runtime: Any) -> list[str]:
    """Model candidates of every area, round-robin in popularity order, then the static fallback lists."""
    per_area = [runtime.candidate_content_ids_for_area(area_code) for area_code in FALLBACK_CONTENT_IDS_BY_AREA]
    ordered = [content_id for group in zip_longest(*per_area) for content_id in group if content_id is not None]
    ordered.extend(content_id for content_ids in FALLBACK_CONTENT_IDS_BY_AREA.values() for content_id in content_ids)
    return list(dict.fromkeys(ordered))


def warm_up_accessibility_cache(content_ids: Iterable[str]) -> dict[str, Any]:
    """Look up missing or expired IDs one at a time, within the warm-up and daily budgets."""
    checked = cached = failed = consecutive_failures = 0
    stop_reason = "done"
    for content_id in content_ids:
        if _warmup_stop.is_set():
            stop_reason = "shutdown"
            break
        with _features_cache_lock:
            entry = _features_cache.get(content_id)
        if _is_fresh(entry):
            continue
        if daily_call_count() >= ACCESSIBILITY_DAILY_CALL_BUDGET:
            stop_reason = "daily_budget"
            break
        if not _reserve(_warmup_calls, ACCESSIBILITY_WARMUP_DAILY_BUDGET):
            stop_reason = "warmup_budget"
            break
        checked += 1
        try:
            content_accessibility_features(content_id)
        except (AccessibilityBudgetExhausted, AccessibilityQuotaExceeded):
            failed += 1
            stop_reason = "daily_budget"
            break
        except Exception:
            failed += 1
            consecutive_failures += 1
            if consecutive_failures >= ACCESSIBILITY_MAX_CONSECUTIVE_FAILURES:
                stop_reason = "consecutive_failures"
                break
            continue
        consecutive_failures = 0
        cached += 1
        if cached % ACCESSIBILITY_WARMUP_SAVE_EVERY == 0:
            save_accessibility_cache()
    save_accessibility_cache_if_changed()
    summary = {
        "checked": checked,
        "cached": cached,
        "failed": failed,
        "stop_reason": stop_reason,
        "daily_call_count": daily_call_count(),
    }
    logger.info(
        "accessibility cache warm-up finished",
        extra={"event": "accessibility_warmup_finished", **summary},
    )
    return summary


def _run_warmup(runtime: Any) -> None:
    try:
        warm_up_accessibility_cache(warmup_content_ids(runtime))
    except Exception as exc:
        logger.exception(
            "accessibility cache warm-up failed",
            extra={"event": "accessibility_warmup_failure", "error_type": type(exc).__name__},
        )


def _api_key_configured() -> bool:
    try:
        return bool(data_openapi_key())
    except Exception:
        return False


def start_accessibility_cache(path: Path | None, runtime: Any) -> None:
    """Load the cache file and warm it up in a background thread; does nothing without a path."""
    global _warmup_thread
    if path is None:
        return
    configure_accessibility_cache(path)
    if runtime is None or not _api_key_configured():
        logger.info(
            "accessibility cache warm-up skipped",
            extra={"event": "accessibility_warmup_skipped", "runtime_loaded": runtime is not None},
        )
        return
    _warmup_stop.clear()
    _warmup_thread = threading.Thread(target=_run_warmup, args=(runtime,), name="accessibility-warmup", daemon=True)
    _warmup_thread.start()


def stop_accessibility_cache(timeout: float = 2.0) -> None:
    """Stop the warm-up and save what was looked up."""
    _warmup_stop.set()
    if _warmup_thread is not None:
        _warmup_thread.join(timeout)
    save_accessibility_cache_if_changed()
