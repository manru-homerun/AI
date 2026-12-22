"""Weekly retraining: S3 inputs -> merge -> train -> compare with champion -> register/promote -> Discord.

    uv run python -m src.pipelines.retrain                    # what .github/workflows/retrain.yml runs
    uv run python -m src.pipelines.retrain --force --dry-run  # train and compare, but write nothing to MLflow

Inputs in S3 (bucket S3_BUCKET_NAME):
    S3_AIHUB_PREFIX     AI Hub training set (final_*.csv + travel_sources.csv)
    S3_INCOMING_PREFIX  backend batches trips_YYYYMMDD.csv / trip_items_YYYYMMDD.csv, sent daily at 02:00 KST
                        for the previous day; every batch is kept and re-merged on each run

Decision:
    skipped   fewer than --min-new-trips service travels since the last retraining run (unless --force)
    promoted  rollout gates pass, recommendation diversity (poi_coverage@4, rec_entropy@4) does not fall more than
              --max-diversity-drop below the champion's, and the candidate beats the champion by more than
              --min-improvement on masked_mrr@4, all scored by the serving runtime on the same test rows
    held      otherwise (the candidate is still registered, without the champion alias)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from src.preprocess.config import (
    FINAL_SEQUENCE_FILENAME,
    FINAL_TRAVEL_FILENAME,
    FINAL_TRAVELER_FILENAME,
    ROOT,
    SERVICE_SOURCE,
    SOURCE_LABELS_FILENAME,
)
from src.preprocess.io import read_env_keys
from src.preprocess.service_data import ServiceDataError, build_merged_dataset
from src.training import mlflow_tracking as tracking


KST = dt.timezone(dt.timedelta(hours=9), "KST")
BATCH_PATTERN = re.compile(r"^(trips|trip_items)_(\d{8})\.csv$")
BASE_FILES = (FINAL_TRAVELER_FILENAME, FINAL_TRAVEL_FILENAME, FINAL_SEQUENCE_FILENAME, SOURCE_LABELS_FILENAME)
PIPELINE_TAG = "retrain"
SERVICE_COUNT_TAG = "data.service_travels"
COMPARISON_KS = (1, 4, 10)
COMPARISON_METRIC = "masked_mrr@4"
# Recommendation diversity over the same test samples. Absolute values, not shares of the catalog: a model that
# learned new destinations has more candidates, and a ratio would then punish it for knowing more.
DIVERSITY_METRICS = ("poi_coverage@4", "rec_entropy@4")
DIVERSITY_K = 4
BATCH_LOOKBACK_DAYS = 7
DISCORD_USER_AGENT = "travel-ai-retrain/1.0"
ENV_KEYS = ("S3_AIHUB_PREFIX", "S3_INCOMING_PREFIX", "DISCORD_WEBHOOK_URL", "RETRAIN_MIN_NEW_TRIPS", "RETRAIN_MIN_IMPROVEMENT")


@dataclass
class RetrainResult:
    decision: str  # skipped | promoted | held
    reason: str
    run_date: str
    service_travels: int = 0
    previous_service_travels: int = 0
    rejected_service_trips: int = 0
    travels_by_source: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    model_version: str | None = None
    dataset_sha256: str | None = None
    champion_version: str | None = None
    candidate_version: str | None = None
    run_id: str | None = None
    comparison: dict[str, Any] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    gates: dict[str, bool] = field(default_factory=dict)

    @property
    def new_service_travels(self) -> int:
        return self.service_travels - self.previous_service_travels


# ---------------------------------------------------------------------------
# S3 inputs
# ---------------------------------------------------------------------------


def list_keys(s3: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    return keys


def download_inputs(s3: Any, bucket: str, aihub_prefix: str, incoming_prefix: str, work_dir: Path) -> tuple[Path, Path, list[str]]:
    """Download the AI Hub set and every service batch. Returns (base_dir, service_dir, batch dates)."""
    base_dir, service_dir = work_dir / "aihub", work_dir / "service"
    base_dir.mkdir(parents=True, exist_ok=True)
    service_dir.mkdir(parents=True, exist_ok=True)
    for name in BASE_FILES:
        key = aihub_prefix.rstrip("/") + "/" + name
        try:
            s3.download_file(bucket, key, str(base_dir / name))
        except Exception as exc:
            raise RuntimeError(f"AI Hub training file s3://{bucket}/{key} could not be downloaded: {exc}") from exc
    dates: set[str] = set()
    for key in list_keys(s3, bucket, incoming_prefix):
        match = BATCH_PATTERN.match(key.rsplit("/", 1)[-1])
        if match:
            s3.download_file(bucket, key, str(service_dir / match.group(0)))
            dates.add(match.group(2))
    return base_dir, service_dir, sorted(dates)


def missing_batch_dates(dates: Iterable[str], today_kst: dt.date, lookback_days: int = BATCH_LOOKBACK_DAYS) -> list[str]:
    """Days in the last week without a batch. The backend sends day D's batch at 02:00 KST on D+1."""
    present = set(dates)
    expected = [(today_kst - dt.timedelta(days=offset)).strftime("%Y%m%d") for offset in range(1, lookback_days + 1)]
    return [day for day in expected if day not in present]


def paired_batch_dates(service_dir: Path) -> tuple[list[str], list[str]]:
    """Dates with both files, and dates where one file of the pair is missing."""
    found: dict[str, set[str]] = {}
    for path in service_dir.glob("*.csv"):
        match = BATCH_PATTERN.match(path.name)
        if match:
            found.setdefault(match.group(2), set()).add(match.group(1))
    complete = sorted(day for day, kinds in found.items() if kinds == {"trips", "trip_items"})
    return complete, sorted(set(found) - set(complete))


# ---------------------------------------------------------------------------
# Champion comparison (serving runtime on identical rows)
# ---------------------------------------------------------------------------


def test_frame(data_dir: Path, split_assignments: pd.DataFrame) -> pd.DataFrame:
    from src.training import shared_next_poi_gru as training

    traveler_df, travel_df, seq, _ = training.load_final_dataset(data_dir, data_dir / SOURCE_LABELS_FILENAME, require_source_labels=True)
    model_input, _ = training.build_model_input(seq, travel_df, traveler_df)
    test_ids = set(split_assignments.loc[split_assignments["split"].eq("test"), "travel_id"])
    return model_input.loc[model_input["travel_id"].isin(test_ids)].reset_index(drop=True)


def runtime_ranking_metrics(runtime: Any, frame: pd.DataFrame, ks: tuple[int, ...] = COMPARISON_KS) -> dict[str, Any]:
    """Next-POI ranking with the serving candidate mask. A label the model cannot rank (unknown POI) is a miss."""
    from src.inference.shared_next_poi import normalize_content_id
    from src.training.shared_next_poi_gru import request_from_model_row, source_key

    ranks: list[float] = []
    sources: list[str] = []
    recommended: dict[int, int] = {}
    for row in frame.itertuples(index=False):
        request = request_from_model_row(row)
        sequence = [normalize_content_id(value) for value in row.content_sequence]
        for position, label in enumerate(sequence):
            prefix = sequence[:position]
            scores = runtime.apply_candidate_mask(runtime.run_logits(request, prefix), str(row.area_code), prefix)
            finite = np.flatnonzero(np.isfinite(scores))
            for token in finite[np.argsort(-scores[finite], kind="stable")][:DIVERSITY_K]:
                recommended[int(token)] = recommended.get(int(token), 0) + 1
            token = runtime.content_id_to_token.get(label)
            if token is None or not np.isfinite(scores[token]):
                ranks.append(np.inf)
            else:
                ranks.append(1.0 + float(np.sum(scores > scores[token])))
            sources.append(source_key(row.source, row.source_split))
    rank_array, source_array = np.asarray(ranks), np.asarray(sources, dtype=object)

    def summarize(mask: np.ndarray) -> dict[str, float]:
        selected = rank_array[mask]
        if selected.size == 0:
            return {}
        metrics: dict[str, float] = {"samples": float(selected.size)}
        for k in ks:
            hit = selected <= k
            metrics[f"masked_hit@{k}"] = float(hit.mean())
            metrics[f"masked_mrr@{k}"] = float(np.where(hit, 1.0 / selected, 0.0).mean())
        return metrics

    overall = summarize(np.ones(rank_array.size, dtype=bool))
    if recommended:
        shares = np.asarray(list(recommended.values()), dtype=float) / sum(recommended.values())
        overall["poi_coverage@4"] = len(recommended)
        overall["rec_entropy@4"] = float(-(shares * np.log2(shares)).sum())
    return {
        "overall": overall,
        "by_source": {key: summarize(source_array == key) for key in sorted(set(sources))},
    }


def champion_overlap(champion_dir: Path, frame: pd.DataFrame) -> tuple[set[str], bool]:
    """Test travels the champion trained or validated on. Returns (travel_ids, champion_split_known)."""
    path = champion_dir / "split_assignments.csv"
    if not path.exists():
        return set(), False
    champion_split = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    seen = set(champion_split.loc[champion_split["split"].isin(["train", "valid"]), "travel_id"])
    return seen & set(frame["travel_id"]), True


def compare_with_champion(candidate_dir: Path, champion_dir: Path | None, data_dir: Path) -> dict[str, Any]:
    from src.inference.shared_next_poi import OnnxSharedNextPoiRuntime

    split = pd.read_csv(candidate_dir / "split_assignments.csv", dtype=str, encoding="utf-8-sig")
    frame = test_frame(data_dir, split)
    comparison: dict[str, Any] = {"metric": COMPARISON_METRIC, "test_travels": int(frame["travel_id"].nunique())}
    if champion_dir is not None:
        overlap, split_known = champion_overlap(champion_dir, frame)
        frame = frame.loc[~frame["travel_id"].isin(overlap)].reset_index(drop=True)
        comparison.update({"excluded_champion_seen_travels": len(overlap), "champion_split_known": split_known})
    comparison["compared_travels"] = int(frame["travel_id"].nunique())
    comparison["candidate"] = runtime_ranking_metrics(OnnxSharedNextPoiRuntime(candidate_dir), frame)
    if champion_dir is not None:
        comparison["champion"] = runtime_ranking_metrics(OnnxSharedNextPoiRuntime(champion_dir), frame)
        comparison["delta"] = comparison["candidate"]["overall"][COMPARISON_METRIC] - comparison["champion"]["overall"][COMPARISON_METRIC]
    return comparison


def rollout_gates(metrics: dict[str, Any]) -> dict[str, bool]:
    scenarios = metrics["rollout"]["test"].values()
    return {
        "no_area_violation": all(item["area_violation_rate"] == 0.0 for item in scenarios),
        "no_duplicate_poi": all(item["duplicate_poi_rate"] == 0.0 for item in scenarios),
        "required_pois_kept": all(item["required_recall"] == 1.0 for item in scenarios),
        "course_length_ok": all(item["course_length_success_rate"] == 1.0 for item in scenarios),
        "onnx_matches_torch": float(metrics["onnx_export"]["torch_onnx_max_abs_diff"] or 0.0) < 1e-3,
    }


def decide(
    gates: dict[str, bool],
    comparison: dict[str, Any],
    min_improvement: float,
    beats_popularity: bool | None,
    min_compare_samples: int,
    max_diversity_drop: float = 0.1,
) -> tuple[str, str]:
    failed = [name for name, ok in gates.items() if not ok]
    if failed:
        return "held", f"서빙 제약 실패: {', '.join(failed)}"
    if beats_popularity is False:
        return "held", "test에서 인기순 baseline보다 낫지 않음"
    if "champion" not in comparison:
        return "promoted", "champion 없음 (첫 승격)"
    samples = int(comparison["candidate"]["overall"].get("samples", 0))
    if samples < min_compare_samples:
        return "held", f"비교 표본 {samples}개 < 기준 {min_compare_samples}개 (champion이 학습한 test trip 제외 후)"
    candidate, champion = comparison["candidate"]["overall"], comparison["champion"].get("overall", {})
    for metric in DIVERSITY_METRICS:
        if metric in candidate and metric in champion and candidate[metric] < champion[metric] * (1.0 - max_diversity_drop):
            return "held", (
                f"추천 다양성 {metric} 후보 {candidate[metric]:.2f} < champion {champion[metric]:.2f}의 "
                f"{1.0 - max_diversity_drop:.0%}"
            )
    delta = comparison["delta"]
    if delta > min_improvement:
        return "promoted", f"{COMPARISON_METRIC} champion 대비 {delta:+.4f} (기준 {min_improvement:+.4f} 초과)"
    return "held", f"{COMPARISON_METRIC} champion 대비 {delta:+.4f} (기준 {min_improvement:+.4f} 이하)"


# ---------------------------------------------------------------------------
# MLflow lookups
# ---------------------------------------------------------------------------


def previous_service_travels(client: Any, settings: tracking.MlflowSettings) -> int:
    """Service travel count of the latest retraining run (promoted or held), else of the champion's run."""
    experiment = client.get_experiment_by_name(settings.experiment_name)
    if experiment is not None:
        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.pipeline = '{PIPELINE_TAG}'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if runs and SERVICE_COUNT_TAG in runs[0].data.tags:
            return int(runs[0].data.tags[SERVICE_COUNT_TAG])
    champion = tracking.champion_version(client)
    if champion is not None and champion.run_id:
        tags = client.get_run(champion.run_id).data.tags
        if SERVICE_COUNT_TAG in tags:
            return int(tags[SERVICE_COUNT_TAG])
        counts = json.loads(tags.get("data.travels_by_source", "{}"))
        return int(counts.get(SERVICE_SOURCE, 0))
    return 0


def download_champion(client: Any, work_dir: Path) -> tuple[Any | None, Path | None]:
    import mlflow

    champion = tracking.champion_version(client)
    if champion is None:
        return None, None
    local = mlflow.artifacts.download_artifacts(artifact_uri=champion.source, dst_path=str(work_dir / "champion"))
    return champion, Path(local)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


DECISION_LABELS = {"promoted": "승격 ✅", "held": "보류 ⏸️", "skipped": "건너뜀 ⏭️"}


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def discord_message(result: RetrainResult, run_url: str | None) -> str:
    lines = [f"**[재학습] {DECISION_LABELS[result.decision]}** ({result.run_date})", "", f"**사유:** {result.reason}"]
    sources = ", ".join(f"{key} {value:,}" for key, value in result.travels_by_source.items()) or "-"
    lines.append(f"**데이터:** {sources} | 신규 서비스 trip {result.new_service_travels:+,} | 거부 {result.rejected_service_trips:,}")
    if result.decision != "skipped":
        champion = f"v{result.champion_version}" if result.champion_version else "없음"
        candidate = f"v{result.candidate_version}" if result.candidate_version else "미등록(dry-run)"
        lines.append(f"**버전:** champion {champion} / 후보 {candidate} (`{result.model_version}`)")
        comparison = result.comparison
        candidate_overall = comparison.get("candidate", {}).get("overall", {})
        champion_overall = comparison.get("champion", {}).get("overall", {})
        lines.append(
            f"**test {COMPARISON_METRIC}** ({comparison.get('compared_travels', 0)} trips, "
            f"{int(candidate_overall.get('samples', 0))} samples): "
            f"후보 {_fmt(candidate_overall.get(COMPARISON_METRIC))} / champion {_fmt(champion_overall.get(COMPARISON_METRIC))} / "
            f"인기순 {_fmt(result.candidate_metrics.get('popularity_baseline.test.masked.overall.masked_mrr_at_4'))}"
        )
        lines.append(
            f"**test masked_hit@4:** 후보 {_fmt(candidate_overall.get('masked_hit@4'))} / champion {_fmt(champion_overall.get('masked_hit@4'))}"
        )
        lines.append(
            f"**추천 다양성 (top-4):** POI 수 후보 {_fmt(candidate_overall.get('poi_coverage@4'))} / champion {_fmt(champion_overall.get('poi_coverage@4'))}, "
            f"entropy 후보 {_fmt(candidate_overall.get('rec_entropy@4'))} / champion {_fmt(champion_overall.get('rec_entropy@4'))}"
        )
        if comparison.get("champion_split_known") is False:
            lines.append("**주의:** champion의 학습 split을 알 수 없어 겹치는 trip을 제외하지 못했습니다.")
        failed = [name for name, ok in result.gates.items() if not ok]
        lines.append(f"**서빙 제약:** {'통과' if not failed else '실패 ' + ', '.join(failed)}")
    if result.warnings:
        lines.append("**경고:** " + " / ".join(result.warnings))
    if result.run_id:
        lines.append(f"**MLflow run:** `{result.run_id}`")
    if run_url:
        lines.append(f"**실행 로그:** {run_url}")
    return "\n".join(lines)[:2000]


def send_discord(webhook_url: str | None, content: str) -> bool:
    if not webhook_url:
        return False
    request = Request(
        webhook_url,
        data=json.dumps({"content": content}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": DISCORD_USER_AGENT},
        method="POST",
    )
    with urlopen(request, timeout=10):
        return True


def write_summary(result: RetrainResult, work_dir: Path, run_url: str | None) -> None:
    payload = {**asdict(result), "new_service_travels": result.new_service_travels}
    with open(work_dir / "retrain_summary.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2, default=str)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fp:
            fp.write(discord_message(result, run_url).replace("\n", "  \n") + "\n")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def load_env(env_path: Path) -> None:
    tracking.load_env(env_path)
    for key, value in read_env_keys(env_path, ENV_KEYS):
        os.environ.setdefault(key, value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain the shared next-POI GRU from S3 data and promote it if it beats the champion.")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "build" / "retrain")
    parser.add_argument("--env-path", type=Path, default=ROOT / ".env")
    parser.add_argument("--min-new-trips", type=int, default=None, help="Default: RETRAIN_MIN_NEW_TRIPS or 100")
    parser.add_argument("--min-improvement", type=float, default=None, help="Default: RETRAIN_MIN_IMPROVEMENT or 0.0")
    parser.add_argument("--min-compare-samples", type=int, default=100, help="Hold when fewer next-POI samples remain for the champion comparison")
    parser.add_argument("--max-diversity-drop", type=float, default=0.1, help="Hold when poi_coverage@4 or rec_entropy@4 falls more than this share below the champion's")
    parser.add_argument("--require-beat-popularity", action="store_true", help="Also hold candidates that do not beat the popularity baseline")
    parser.add_argument("--force", action="store_true", help="Train even when there are too few new service travels")
    parser.add_argument("--dry-run", action="store_true", help="Train and compare, but write nothing to MLflow")
    parser.add_argument("--context-ablation", action="store_true", help="Also train the sequence-only ablation (slower)")
    parser.add_argument("--no-notify", dest="notify", action="store_false", help="Do not post to Discord")
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)  # tests: one-epoch training
    parser.add_argument("--today", default=None, help="KST date YYYY-MM-DD to run as (default: now)")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, s3: Any | None = None) -> RetrainResult:
    from src.training import shared_next_poi_gru as training

    load_env(args.env_path)
    min_new_trips = args.min_new_trips if args.min_new_trips is not None else int(os.environ.get("RETRAIN_MIN_NEW_TRIPS", "100"))
    min_improvement = args.min_improvement if args.min_improvement is not None else float(os.environ.get("RETRAIN_MIN_IMPROVEMENT", "0.0"))
    settings = tracking.MlflowSettings.from_env()
    bucket = os.environ["S3_BUCKET_NAME"]
    aihub_prefix = os.environ.get("S3_AIHUB_PREFIX", "datasets/aihub/final/")
    incoming_prefix = os.environ.get("S3_INCOMING_PREFIX", "incoming/")
    today = dt.date.fromisoformat(args.today) if args.today else dt.datetime.now(KST).date()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")

    result = RetrainResult(decision="skipped", reason="", run_date=today.isoformat())
    base_dir, service_dir, dates = download_inputs(s3, bucket, aihub_prefix, incoming_prefix, work_dir)
    complete_dates, unpaired = paired_batch_dates(service_dir)
    missing = missing_batch_dates(complete_dates, today)
    if missing:
        result.warnings.append(f"최근 {BATCH_LOOKBACK_DAYS}일 중 배치 없음: {', '.join(missing)}")
    if unpaired:
        result.warnings.append(f"짝이 맞지 않는 배치(무시): {', '.join(unpaired)}")
        for day in unpaired:
            for path in service_dir.glob(f"*_{day}.csv"):
                path.unlink()

    data_dir = base_dir
    if complete_dates:
        merged_dir = work_dir / "merged"
        try:
            manifest = build_merged_dataset(service_dir, base_dir, merged_dir)
        except ServiceDataError as exc:
            raise RuntimeError(f"service batches could not be merged: {exc}") from exc
        data_dir = merged_dir
        result.travels_by_source = manifest["counts"]["travels_by_source"]
        result.service_travels = int(result.travels_by_source.get(SERVICE_SOURCE, 0))
        result.rejected_service_trips = int(manifest["service"]["rejected_trips"])
        result.dataset_sha256 = manifest["dataset_sha256"]
        for batch_file, columns in manifest["service"].get("missing_optional_columns", {}).items():
            result.warnings.append(f"{batch_file}에 선택 컬럼 없음: {', '.join(columns)}")
        if manifest["service"]["rejected_trips"]:
            result.warnings.append(f"거부된 서비스 trip {manifest['service']['rejected_trips']}건 (rejected_service_trips.csv 참고)")
    else:
        labels = pd.read_csv(base_dir / SOURCE_LABELS_FILENAME, dtype=str, encoding="utf-8-sig")
        result.travels_by_source = {f"{s}/{p}": int(n) for (s, p), n in labels.groupby(["source", "source_split"]).size().items()}

    with tracking.tracking_session(settings, s3_client=s3, read_only=True) as client:
        result.previous_service_travels = previous_service_travels(client, settings)
        if result.new_service_travels < min_new_trips and not args.force:
            result.reason = f"신규 서비스 trip {result.new_service_travels}건 < 기준 {min_new_trips}건"
            return result
        champion, champion_dir = download_champion(client, work_dir)
    result.champion_version = str(champion.version) if champion is not None else None

    # Train on the merged data; registration happens below so the run carries the decision.
    result.model_version = f"retrain-{today:%Y%m%d}-{(result.dataset_sha256 or 'aihub')[:8]}"
    train_argv = [
        "--model-version", result.model_version,
        "--data-dir", str(data_dir),
        "--artifact-root", str(work_dir / "artifacts"),
        "--overwrite",
    ]
    if not args.context_ablation:
        train_argv.append("--skip-context-ablation")
    if args.smoke:
        train_argv.append("--smoke")
    train_args = training.parse_args(train_argv)
    started_at = dt.datetime.now().timestamp()
    metrics = training.main(train_argv)
    candidate_dir = work_dir / "artifacts" / result.model_version

    result.comparison = compare_with_champion(candidate_dir, champion_dir, data_dir)
    result.gates = rollout_gates(metrics)
    result.candidate_metrics = tracking.summary_metrics(metrics)
    beats_popularity = None
    if args.require_beat_popularity:
        beats_popularity = result.candidate_metrics.get("test.masked_mrr_at_4_minus_popularity", 0.0) > 0
    result.decision, result.reason = decide(
        result.gates, result.comparison, min_improvement, beats_popularity, args.min_compare_samples, args.max_diversity_drop
    )
    if args.dry_run:
        result.reason += " (dry-run: MLflow에 기록하지 않음)"
        return result

    run_metrics = dict(result.candidate_metrics)
    run_metrics.update(tracking.flatten_numbers({"compare": {key: result.comparison[key] for key in ("candidate", "champion") if key in result.comparison}}))
    if "delta" in result.comparison:
        run_metrics["compare.delta_masked_mrr_at_4"] = float(result.comparison["delta"])
    tags = {
        "pipeline": PIPELINE_TAG,
        "model_version": result.model_version,
        "split_strategy": train_args.split_strategy,
        "dataset_sha256": tracking.dataset_fingerprint(metrics),
        "data.travels_by_source": json.dumps(metrics["coverage"]["source_counts"], sort_keys=True),
        SERVICE_COUNT_TAG: str(result.service_travels),
        "retrain.decision": result.decision,
        "retrain.reason": result.reason,
        "retrain.champion_version": result.champion_version or "",
        **tracking.git_tags(),
    }
    with tracking.tracking_session(settings, s3_client=s3) as client:
        current = tracking.champion_version(client)
        if result.decision == "promoted" and (str(current.version) if current else None) != result.champion_version:
            result.decision, result.reason = "held", "학습 중 champion이 바뀜. 다음 실행에서 다시 비교"
            tags.update({"retrain.decision": result.decision, "retrain.reason": result.reason})
        result.run_id = tracking.log_training_run(
            client,
            settings,
            artifact_dir=candidate_dir,
            params=tracking.training_params(train_args, metrics),
            metrics=run_metrics,
            history=metrics["experiments"],
            tags=tags,
            run_name=result.model_version,
            started_at=started_at,
            finished_at=dt.datetime.now().timestamp(),
        )
        version = tracking.register_run(client, result.run_id, run_metrics, tags)
        result.candidate_version = str(version.version)
        client.set_model_version_tag(tracking.REGISTERED_MODEL_NAME, version.version, "retrain.decision", result.decision)
        if result.decision == "promoted":
            tracking.set_champion(client, result.candidate_version)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(args)
    run_url = None
    if os.environ.get("GITHUB_RUN_ID"):
        run_url = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ.get('GITHUB_REPOSITORY')}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    write_summary(result, args.work_dir.resolve(), run_url)
    message = discord_message(result, run_url)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles (cp949) cannot print the status emoji
    print(message)
    try:
        if args.notify:
            send_discord(os.environ.get("DISCORD_WEBHOOK_URL"), message)
    except Exception as exc:  # the retraining result stands even if the alert fails
        print(f"Discord delivery failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
