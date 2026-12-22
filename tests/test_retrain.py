from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("torch")

from src.pipelines import retrain  # noqa: E402
from src.training import mlflow_tracking as tracking  # noqa: E402
from tests.test_mlflow_tracking import FakeS3  # noqa: E402
from tests.test_shared_next_poi_training import write_synthetic_final_dataset  # noqa: E402

BUCKET = "bucket"
TRIP_HEADER = "tripId,userId,completedAt,areaCode,travelDuration,travelPersona,ageGroup,gender,travelerStyle,preferredArea,residenceArea,hasChild,hasElderly,hasDisabled,companionCount"


class ListingS3(FakeS3):
    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        objects = self.objects

        class Paginator:
            def paginate(self, Bucket: str, Prefix: str):
                keys = sorted(key for bucket, key in objects if bucket == Bucket and key.startswith(Prefix))
                yield {"Contents": [{"Key": key} for key in keys]}

        return Paginator()


def upload_dir(s3: ListingS3, local: Path, prefix: str) -> None:
    for path in local.glob("*.csv"):
        s3.objects[(BUCKET, prefix + path.name)] = path.read_bytes()


def service_batch(day: dt.date, start: int, count: int) -> tuple[bytes, bytes]:
    trips, items = [TRIP_HEADER], ["tripId,dayIndex,visitOrder,contentId,title,itemSource"]
    for offset in range(count):
        idx = start + offset
        seoul = idx % 2 == 0
        area, pois = ("11000", [f"1{n:03d}" for n in range(12)]) if seoul else ("26000", [f"2{n:03d}" for n in range(12)])
        trips.append(f"t{idx},u{idx},{day.isoformat()}T{10 + offset % 10:02d}:00:00+09:00,{area},1,{1 + idx % 7},30,남,4,{area},11000,0,0,0,1")
        for order in range(3):
            items.append(f"t{idx},1,{order + 1},{pois[(idx + order * 5) % 12]},,ai_course")
    return ("\n".join(trips) + "\n").encode("utf-8-sig"), ("\n".join(items) + "\n").encode("utf-8-sig")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    for key in ("MLFLOW_TRACKING_URI", "MLFLOW_ARTIFACT_LOCATION", "MLFLOW_EXPERIMENT_NAME", "S3_MLFLOW_PREFIX", "DISCORD_WEBHOOK_URL", "RETRAIN_MIN_NEW_TRIPS", "RETRAIN_MIN_IMPROVEMENT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_LOCATION", (tmp_path / "mlartifacts").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "retrain-test")
    monkeypatch.setenv("S3_BUCKET_NAME", BUCKET)
    monkeypatch.setenv("S3_AIHUB_PREFIX", "datasets/aihub/final/")
    monkeypatch.setenv("S3_INCOMING_PREFIX", "incoming/")
    s3 = ListingS3()
    base = tmp_path / "final"
    write_synthetic_final_dataset(base)
    upload_dir(s3, base, "datasets/aihub/final/")
    return {"s3": s3, "tmp": tmp_path}


def add_batch(s3: ListingS3, day: dt.date, start: int, count: int) -> None:
    trips, items = service_batch(day, start, count)
    s3.objects[(BUCKET, f"incoming/trips_{day:%Y%m%d}.csv")] = trips
    s3.objects[(BUCKET, f"incoming/trip_items_{day:%Y%m%d}.csv")] = items


def run(env: dict, *extra: str) -> retrain.RetrainResult:
    args = retrain.parse_args(["--work-dir", str(env["tmp"] / "work"), "--env-path", str(env["tmp"] / "none.env"), "--no-notify", "--smoke", *extra])
    return retrain.run(args, s3=env["s3"])


def test_missing_batch_dates_cover_the_previous_week() -> None:
    today = dt.date(2026, 10, 19)  # Monday run; the newest batch is Sunday 20261018
    assert retrain.missing_batch_dates(["20261018", "20261016"], today, lookback_days=3) == ["20261017"]
    assert retrain.missing_batch_dates([], today, lookback_days=2) == ["20261018", "20261017"]


def test_decide_rules() -> None:
    gates = {"no_area_violation": True}
    with_champion = {"candidate": {"overall": {"samples": 300}}, "champion": {}, "delta": 0.01}
    assert retrain.decide({"no_area_violation": False}, with_champion, 0.0, None, 100)[0] == "held"
    assert retrain.decide(gates, {"candidate": {"overall": {"samples": 10}}}, 0.0, None, 100) == ("promoted", "champion 없음 (첫 승격)")
    assert retrain.decide(gates, with_champion, 0.0, None, 100)[0] == "promoted"
    assert retrain.decide(gates, with_champion, 0.02, None, 100)[0] == "held"
    assert retrain.decide(gates, {**with_champion, "delta": 0.0}, 0.0, None, 100)[0] == "held"  # ties stay with the champion
    assert retrain.decide(gates, with_champion, 0.0, None, 500)[0] == "held"
    assert retrain.decide(gates, with_champion, 0.0, False, 100)[0] == "held"


def test_decide_holds_when_recommendations_get_less_diverse() -> None:
    gates = {"no_area_violation": True}
    champion = {"samples": 300, "poi_coverage@4": 100, "rec_entropy@4": 6.0}
    comparison = {"candidate": {"overall": {**champion, "poi_coverage@4": 85}}, "champion": {"overall": champion}, "delta": 0.05}
    decision, reason = retrain.decide(gates, comparison, 0.0, None, 100, max_diversity_drop=0.1)
    assert decision == "held" and "poi_coverage@4" in reason
    assert retrain.decide(gates, comparison, 0.0, None, 100, max_diversity_drop=0.2)[0] == "promoted"
    comparison["candidate"]["overall"].update({"poi_coverage@4": 100, "rec_entropy@4": 5.0})
    assert "rec_entropy@4" in retrain.decide(gates, comparison, 0.0, None, 100, max_diversity_drop=0.1)[1]


class FakeRuntime:
    """Six POIs; the scores always rank a, b, c, d first, and f is never a candidate."""

    content_id_to_token = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5}

    def run_logits(self, request, prefix):
        return np.asarray([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

    def apply_candidate_mask(self, scores, area_code, prefix):
        scores = scores.copy()
        scores[5] = -np.inf
        for content_id in prefix:
            scores[self.content_id_to_token[content_id]] = -np.inf
        return scores


def test_runtime_metrics_report_recommendation_diversity(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.training import shared_next_poi_gru as training

    monkeypatch.setattr(training, "request_from_model_row", lambda row: {})
    frame = pd.DataFrame([{"content_sequence": ["a", "e"], "area_code": "11000", "source": "service", "source_split": pd.NA}])
    overall = retrain.runtime_ranking_metrics(FakeRuntime(), frame)["overall"]
    # Position 0 recommends a, b, c, d; position 1 (prefix a) recommends b, c, d, e.
    assert overall["poi_coverage@4"] == 5
    shares = np.asarray([1, 2, 2, 2, 1]) / 8
    assert overall["rec_entropy@4"] == pytest.approx(float(-(shares * np.log2(shares)).sum()))
    assert overall["masked_hit@1"] == 0.5  # a is ranked first; e comes fourth once a is excluded


def test_too_few_new_trips_skips_without_training(env: dict) -> None:
    today = dt.date(2026, 10, 19)
    add_batch(env["s3"], today - dt.timedelta(days=1), 0, 5)
    result = run(env, "--today", today.isoformat(), "--min-new-trips", "10")
    assert result.decision == "skipped"
    assert result.new_service_travels == 5
    assert "5건 < 기준 10건" in result.reason
    assert not (env["tmp"] / "work" / "artifacts").exists()
    assert any("20261017" in warning for warning in result.warnings)  # only the latest day was sent


def test_first_run_promotes_then_identical_retrain_is_held(env: dict) -> None:
    today = dt.date(2026, 10, 19)
    for offset in range(1, 8):
        add_batch(env["s3"], today - dt.timedelta(days=offset), offset * 10, 10)
    first = run(env, "--today", today.isoformat(), "--min-new-trips", "20")
    assert first.decision == "promoted", first.reason
    assert first.service_travels == 70 and first.previous_service_travels == 0
    assert first.warnings == []
    assert first.candidate_version == "1"

    settings = tracking.MlflowSettings.from_env()
    with tracking.tracking_session(settings) as client:
        assert tracking.champion_version(client).version == 1
        run_tags = client.get_run(first.run_id).data.tags
        assert run_tags["pipeline"] == "retrain"
        assert run_tags[retrain.SERVICE_COUNT_TAG] == "70"
        assert run_tags["retrain.decision"] == "promoted"

    # No new service data since the last retraining run: skipped.
    assert run(env, "--today", today.isoformat(), "--min-new-trips", "20").decision == "skipped"

    # Forced retrain on the same data and seed scores the same as the champion, so it is held.
    second = run(env, "--today", today.isoformat(), "--min-new-trips", "20", "--force", "--min-compare-samples", "1")
    assert second.decision == "held", second.reason
    assert second.champion_version == "1" and second.candidate_version == "2"
    assert second.comparison["delta"] == pytest.approx(0.0, abs=1e-6)
    assert second.comparison["excluded_champion_seen_travels"] == 0  # same split, champion never saw these test travels
    with tracking.tracking_session(settings) as client:
        assert tracking.champion_version(client).version == 1
        assert client.get_model_version(tracking.REGISTERED_MODEL_NAME, "2").tags["retrain.decision"] == "held"

    message = retrain.discord_message(second, "https://github.com/org/repo/actions/runs/1")
    assert "보류" in message and "champion v1" in message and "후보 v2" in message
    assert len(message) <= 2000


def test_dry_run_writes_nothing_to_mlflow(env: dict) -> None:
    today = dt.date(2026, 10, 19)
    add_batch(env["s3"], today - dt.timedelta(days=1), 0, 30)
    result = run(env, "--today", today.isoformat(), "--min-new-trips", "1", "--dry-run")
    assert result.decision == "promoted" and result.run_id is None and result.candidate_version is None
    settings = tracking.MlflowSettings.from_env()
    with tracking.tracking_session(settings) as client:
        assert tracking.champion_version(client) is None


def test_unpaired_batch_is_ignored_with_a_warning(env: dict) -> None:
    today = dt.date(2026, 10, 19)
    add_batch(env["s3"], today - dt.timedelta(days=1), 0, 3)
    trips, _ = service_batch(today - dt.timedelta(days=2), 100, 3)
    env["s3"].objects[(BUCKET, "incoming/trips_20261017.csv")] = trips  # items file never arrived
    result = run(env, "--today", today.isoformat(), "--min-new-trips", "100")
    assert result.service_travels == 3
    assert any("20261017" in warning and "짝" in warning for warning in result.warnings)
