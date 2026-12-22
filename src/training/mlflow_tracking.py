"""MLflow tracking and Model Registry for the shared next-POI GRU, without an MLflow server.

Tracking and registry live in one SQLite file (MLFLOW_TRACKING_URI). When S3_BUCKET_NAME and
S3_MLFLOW_PREFIX are set, every session downloads s3://<bucket>/<prefix>mlflow.db first and uploads
it back afterwards, so S3 holds the shared copy. Artifacts go straight to MLFLOW_ARTIFACT_LOCATION.

SQLite in S3 allows one writer at a time. The upload refuses to replace a db that changed in S3 since
it was downloaded; the local copy is kept next to the db for a manual merge.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from src.preprocess.config import ROOT
from src.preprocess.io import read_env_keys


REGISTERED_MODEL_NAME = "shared-next-poi-gru"
CHAMPION_ALIAS = "champion"
SERVING_ARTIFACT_PATH = "serving"
DB_FILENAME = "mlflow.db"
DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
DEFAULT_EXPERIMENT_NAME = "shared-next-poi-gru"
ENV_KEYS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "S3_BUCKET_NAME",
    "S3_MLFLOW_PREFIX",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_ARTIFACT_LOCATION",
    "MLFLOW_EXPERIMENT_NAME",
)
# Metrics copied onto registered versions so `model_registry list` can compare them without opening runs.
VERSION_TAG_METRICS = (
    "test.masked.overall.masked_mrr_at_4",
    "test.masked.overall.masked_hit_at_4",
    "popularity_baseline.test.masked.overall.masked_mrr_at_4",
    "valid.masked.overall.masked_mrr_at_4",
)


class ConcurrentUpdateError(RuntimeError):
    """The S3 copy of mlflow.db changed while this session was writing to its local copy."""


def load_env(env_path: Path = ROOT / ".env") -> None:
    """Copy MLflow/AWS keys from .env into os.environ. Values already in the environment win."""
    for key, value in read_env_keys(env_path, ENV_KEYS):
        os.environ.setdefault(key, value)
    if "AWS_REGION" in os.environ:
        os.environ.setdefault("AWS_DEFAULT_REGION", os.environ["AWS_REGION"])


@dataclass(frozen=True)
class MlflowSettings:
    tracking_uri: str
    artifact_location: str | None
    experiment_name: str
    bucket: str | None
    db_prefix: str | None

    @classmethod
    def from_env(cls) -> "MlflowSettings":
        return cls(
            tracking_uri=resolve_sqlite_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)),
            artifact_location=os.environ.get("MLFLOW_ARTIFACT_LOCATION") or None,
            experiment_name=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME),
            bucket=os.environ.get("S3_BUCKET_NAME") or None,
            db_prefix=os.environ.get("S3_MLFLOW_PREFIX") or None,
        )

    @property
    def db_path(self) -> Path | None:
        if not self.tracking_uri.startswith("sqlite:///"):
            return None
        return Path(self.tracking_uri[len("sqlite:///") :])

    @property
    def db_key(self) -> str | None:
        if self.db_prefix is None:
            return None
        return f"{self.db_prefix.rstrip('/')}/{DB_FILENAME}"

    @property
    def syncs_with_s3(self) -> bool:
        return bool(self.bucket and self.db_key and self.db_path)


def resolve_sqlite_uri(uri: str) -> str:
    """Anchor a relative sqlite path at the repository root so the db does not depend on the cwd."""
    if not uri.startswith("sqlite:///"):
        return uri
    path = Path(uri[len("sqlite:///") :])
    if not path.is_absolute():
        path = ROOT / path
    return "sqlite:///" + path.resolve().as_posix()


# ---------------------------------------------------------------------------
# S3 sync of the SQLite file
# ---------------------------------------------------------------------------


class S3DbSync:
    def __init__(self, settings: MlflowSettings, s3_client: Any | None = None) -> None:
        import boto3

        self.settings = settings
        self.s3 = s3_client or boto3.client("s3")

    def _remote_etag(self) -> str | None:
        from botocore.exceptions import ClientError

        try:
            return self.s3.head_object(Bucket=self.settings.bucket, Key=self.settings.db_key)["ETag"]
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            if code in {"403", "AccessDenied", "Forbidden"}:
                # Without s3:ListBucket, S3 answers 403 instead of 404 for a key that does not exist yet.
                raise PermissionError(
                    f"S3 denied HeadObject on s3://{self.settings.bucket}/{self.settings.db_key}. The IAM user needs "
                    f"s3:ListBucket on arn:aws:s3:::{self.settings.bucket} and s3:GetObject/s3:PutObject on "
                    f"arn:aws:s3:::{self.settings.bucket}/{self.settings.db_prefix}*"
                ) from exc
            raise

    def pull(self) -> str | None:
        """Replace the local db with the S3 copy. Returns its ETag, or None when S3 has no db yet."""
        db_path = self.settings.db_path
        assert db_path is not None
        db_path.parent.mkdir(parents=True, exist_ok=True)
        etag = self._remote_etag()
        if etag is not None:
            self.s3.download_file(self.settings.bucket, self.settings.db_key, str(db_path))
        return etag

    def push(self, expected_etag: str | None) -> None:
        db_path = self.settings.db_path
        assert db_path is not None
        current = self._remote_etag()
        if current != expected_etag:
            kept = db_path.with_name(f"{db_path.stem}.conflict-{time.strftime('%Y%m%d-%H%M%S')}{db_path.suffix}")
            shutil.copy2(db_path, kept)
            raise ConcurrentUpdateError(
                f"s3://{self.settings.bucket}/{self.settings.db_key} changed during this session "
                f"(expected ETag {expected_etag}, found {current}). Local copy kept at {kept}; nothing was uploaded."
            )
        self.s3.upload_file(str(db_path), self.settings.bucket, self.settings.db_key)


@contextmanager
def tracking_session(settings: MlflowSettings, s3_client: Any | None = None, read_only: bool = False) -> Iterator[Any]:
    """Yield an MlflowClient bound to the synced SQLite store. read_only sessions never upload the db."""
    import mlflow
    from mlflow.tracking import MlflowClient

    sync = S3DbSync(settings, s3_client) if settings.syncs_with_s3 else None
    if settings.db_path is not None:
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    etag = sync.pull() if sync else None
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)
    client = MlflowClient(tracking_uri=settings.tracking_uri, registry_uri=settings.tracking_uri)
    try:
        yield client
    finally:
        # Push even after a failure: the db then records the run as FAILED instead of losing it.
        if sync and not read_only:
            sync.push(etag)


def get_or_create_experiment(client: Any, settings: MlflowSettings) -> str:
    experiment = client.get_experiment_by_name(settings.experiment_name)
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(settings.experiment_name, artifact_location=settings.artifact_location)


# ---------------------------------------------------------------------------
# What gets logged
# ---------------------------------------------------------------------------


def metric_key(key: str) -> str:
    """MLflow keys allow only [\\w.\\- /:]; '@' becomes '_at_' (masked_mrr@4 -> masked_mrr_at_4)."""
    return re.sub(r"[^\w.\- /:]", "_", key.replace("@", "_at_"))


def flatten_numbers(payload: Any, prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            flat.update(flatten_numbers(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        flat[metric_key(prefix)] = float(payload)
    return flat


def summary_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Run-level metrics from a metrics.json written by src.training.shared_next_poi_gru."""
    selected: dict[str, Any] = {
        "valid": {"masked": metrics["valid"]["masked"], "macro_area_masked_mrr@4": metrics["valid"]["macro_area_masked_mrr@4"]},
        "test": {
            "masked": metrics["test"]["masked"],
            "by_source": metrics["test"]["by_source"],
            "macro_area_masked_mrr@4": metrics["test"]["macro_area_masked_mrr@4"],
        },
        "popularity_baseline": {name: {"masked": value["masked"]} for name, value in metrics["popularity_baseline"].items()},
        "rollout": metrics["rollout"],
        "context_ablation": {key: value for key, value in metrics["context_ablation"].items() if key != "run"},
        "split": {"travel_counts": metrics["split"]["travel_counts"]},
        "sample_sizes": metrics["sample_sizes"],
        "onnx": {"torch_onnx_max_abs_diff": metrics["onnx_export"]["torch_onnx_max_abs_diff"]},
        "elapsed_seconds": metrics["elapsed_seconds"],
    }
    flat = flatten_numbers(selected)
    model_mrr = metrics["test"]["masked"]["overall"].get("masked_mrr@4")
    baseline_mrr = metrics["popularity_baseline"]["test"]["masked"]["overall"].get("masked_mrr@4")
    if model_mrr is not None and baseline_mrr is not None:
        flat["test.masked_mrr_at_4_minus_popularity"] = model_mrr - baseline_mrr
    return flat


def legacy_summary_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Run-level metrics from the notebook's metrics.json (shared-next-poi-gru-v1)."""
    selected = {
        "valid": {"masked": metrics.get("valid_metrics_by_kind", {})},
        "test": {"masked": metrics.get("test_metrics_by_kind", {})},
        "popularity_baseline": {"valid": {"masked": metrics.get("baseline_valid_masked", {})}},
        "context_ablation": {k: v for k, v in (metrics.get("context_ablation") or {}).items() if k not in {"run", "sequence_only_result"}},
    }
    return flatten_numbers(selected)


def training_params(args: Any, metrics: dict[str, Any]) -> dict[str, str]:
    params: dict[str, Any] = {
        "model_version": args.model_version,
        "data_dir": str(args.data_dir),
        "split_strategy": args.split_strategy,
        "valid_fraction": args.valid_fraction,
        "test_fraction": args.test_fraction,
        "service_holdout_fraction": args.service_holdout_fraction,
        "max_service_share": args.max_service_share,
        "user_added_weight": args.user_added_weight,
        "seed": args.seed,
        "smoke": args.smoke,
        "context_ablation": metrics["context_ablation"]["run"],
        "rollout_max_rows": args.rollout_max_rows,
        "vocab_version": metrics["vocab_version"],
        "config_grid": json.dumps([result["config"] for result in metrics["experiments"]]),
    }
    params.update({f"best.{key}": value for key, value in metrics["best_config"].items()})
    return {key: str(value) for key, value in params.items()}


def dataset_fingerprint(metrics: dict[str, Any]) -> str:
    """manifest dataset_sha256 for merged datasets, else a hash of the training files' hashes."""
    data = metrics["data"]
    if data.get("dataset_sha256"):
        return str(data["dataset_sha256"])
    import hashlib

    return hashlib.sha256(json.dumps(data["sha256"], sort_keys=True).encode("utf-8")).hexdigest()


def git_tags() -> dict[str, str]:
    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = git("rev-parse", "HEAD")
    if not commit:
        return {}
    return {"git.commit": commit, "git.branch": git("rev-parse", "--abbrev-ref", "HEAD"), "git.dirty": str(bool(git("status", "--porcelain")))}


def log_training_run(
    client: Any,
    settings: MlflowSettings,
    *,
    artifact_dir: Path,
    params: dict[str, str],
    metrics: dict[str, float],
    history: list[dict[str, Any]],
    tags: dict[str, str],
    run_name: str,
    started_at: float,
    finished_at: float,
) -> str:
    """Create a FINISHED run carrying params, metrics, per-epoch curves, tags, and the artifact folder."""
    from mlflow.entities import Metric, Param, RunTag

    experiment_id = get_or_create_experiment(client, settings)
    run = client.create_run(experiment_id, start_time=int(started_at * 1000), tags=tags, run_name=run_name)
    run_id = run.info.run_id
    try:
        timestamp = int(finished_at * 1000)
        metric_entities = [Metric(key, value, timestamp, 0) for key, value in metrics.items()]
        for config_index, result in enumerate(history):
            for row in result["history"]:
                for name in ("train_loss", "valid_loss", "masked_mrr@4"):
                    key = metric_key(f"epoch.config{config_index}.{'valid_' if name.startswith('masked') else ''}{name}")
                    metric_entities.append(Metric(key, float(row[name]), timestamp, int(row["epoch"])))
        param_entities = [Param(key, value) for key, value in params.items()]
        # log_batch accepts at most 1000 metrics and 100 params per call.
        for start in range(0, len(metric_entities), 1000):
            client.log_batch(run_id, metrics=metric_entities[start : start + 1000])
        for start in range(0, len(param_entities), 100):
            client.log_batch(run_id, params=param_entities[start : start + 100])
        client.log_batch(run_id, tags=[RunTag("mlflow.source.name", "src.training.shared_next_poi_gru")])
        client.log_artifacts(run_id, str(artifact_dir), SERVING_ARTIFACT_PATH)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED", end_time=timestamp)
    return run_id


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------


def register_run(client: Any, run_id: str, metrics: dict[str, float], tags: dict[str, str]) -> Any:
    """Add the run's serving folder as a new version of REGISTERED_MODEL_NAME (no alias is moved)."""
    from mlflow.exceptions import MlflowException

    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except MlflowException:
        client.create_registered_model(
            REGISTERED_MODEL_NAME,
            description="Shared next-POI GRU served by /recommend and /generate-course. "
            "Each version's source is the folder OnnxSharedNextPoiRuntime loads.",
        )
    run = client.get_run(run_id)
    version_tags = {key: tags[key] for key in ("model_version", "dataset_sha256", "split_strategy") if key in tags}
    version_tags.update({key: f"{metrics[key]:.6f}" for key in VERSION_TAG_METRICS if key in metrics})
    return client.create_model_version(
        REGISTERED_MODEL_NAME,
        source=f"{run.info.artifact_uri}/{SERVING_ARTIFACT_PATH}",
        run_id=run_id,
        tags=version_tags,
    )


def champion_version(client: Any) -> Any | None:
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None


def set_champion(client: Any, version: str) -> Any | None:
    """Point the champion alias at `version`. Returns the previous champion (for rollback)."""
    previous = champion_version(client)
    client.get_model_version(REGISTERED_MODEL_NAME, version)  # fail early on an unknown version
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version)
    return previous
