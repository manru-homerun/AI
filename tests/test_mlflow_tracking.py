from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("torch")

from botocore.exceptions import ClientError  # noqa: E402

from src.training import mlflow_tracking as tracking  # noqa: E402
from src.training import model_registry  # noqa: E402

MLFLOW_ENV = ("MLFLOW_TRACKING_URI", "MLFLOW_ARTIFACT_LOCATION", "MLFLOW_EXPERIMENT_NAME", "S3_BUCKET_NAME", "S3_MLFLOW_PREFIX")


class FakeS3:
    """Just enough of the boto3 S3 client for S3DbSync; ETag is the md5 of the stored bytes."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads = 0

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ETag": hashlib.md5(self.objects[(Bucket, Key)]).hexdigest()}

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.uploads += 1


@pytest.fixture
def local_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tracking.MlflowSettings:
    for key in MLFLOW_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_LOCATION", (tmp_path / "mlartifacts").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-experiment")
    return tracking.MlflowSettings.from_env()


def s3_settings(tmp_path: Path) -> tracking.MlflowSettings:
    return tracking.MlflowSettings(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_location=None,
        experiment_name="x",
        bucket="bucket",
        db_prefix="mlflow/",
    )


def test_metric_keys_are_valid_for_mlflow() -> None:
    assert tracking.metric_key("test.masked.overall.masked_mrr@4") == "test.masked.overall.masked_mrr_at_4"
    assert tracking.metric_key("by_source.aihub_VL.masked_hit@10") == "by_source.aihub_VL.masked_hit_at_10"
    assert tracking.flatten_numbers({"a": {"b@4": 1, "flag": True, "name": "x"}}) == {"a.b_at_4": 1.0}


def test_relative_sqlite_path_is_anchored_at_repo_root() -> None:
    uri = tracking.resolve_sqlite_uri("sqlite:///mlruns/mlflow.db")
    assert uri == "sqlite:///" + (tracking.ROOT / "mlruns" / "mlflow.db").resolve().as_posix()
    assert tracking.resolve_sqlite_uri("databricks") == "databricks"


def test_load_env_keeps_existing_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("MLFLOW_EXPERIMENT_NAME=from-file\nAWS_REGION=ap-northeast-2\nUNRELATED=1\n", encoding="utf-8")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("UNRELATED", raising=False)
    tracking.load_env(env)
    assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "from-env"
    assert os.environ["AWS_DEFAULT_REGION"] == "ap-northeast-2"
    assert "UNRELATED" not in os.environ


def test_s3_sync_round_trip(tmp_path: Path) -> None:
    settings, s3 = s3_settings(tmp_path), FakeS3()
    sync = tracking.S3DbSync(settings, s3)
    assert sync.pull() is None  # first session: nothing in S3 yet
    settings.db_path.write_bytes(b"v1")
    sync.push(None)
    assert s3.objects[("bucket", "mlflow/mlflow.db")] == b"v1"

    settings.db_path.write_bytes(b"stale local copy")
    etag = sync.pull()
    assert settings.db_path.read_bytes() == b"v1"  # S3 is the source of truth
    settings.db_path.write_bytes(b"v2")
    sync.push(etag)
    assert s3.objects[("bucket", "mlflow/mlflow.db")] == b"v2"


def test_s3_sync_refuses_to_overwrite_a_concurrent_update(tmp_path: Path) -> None:
    settings, s3 = s3_settings(tmp_path), FakeS3()
    s3.objects[("bucket", "mlflow/mlflow.db")] = b"base"
    sync = tracking.S3DbSync(settings, s3)
    etag = sync.pull()
    s3.objects[("bucket", "mlflow/mlflow.db")] = b"someone else's run"
    settings.db_path.write_bytes(b"my run")
    with pytest.raises(tracking.ConcurrentUpdateError):
        sync.push(etag)
    assert s3.objects[("bucket", "mlflow/mlflow.db")] == b"someone else's run"
    assert [path.read_bytes() for path in tmp_path.glob("mlflow.conflict-*.db")] == [b"my run"]


def test_tracking_session_pushes_even_when_the_body_fails(tmp_path: Path) -> None:
    settings, s3 = s3_settings(tmp_path), FakeS3()
    with pytest.raises(RuntimeError, match="boom"):
        with tracking.tracking_session(settings, s3_client=s3):
            raise RuntimeError("boom")
    assert s3.uploads == 1


def write_dataset(tmp_path: Path) -> Path:
    from tests.test_shared_next_poi_training import write_synthetic_final_dataset

    data_dir = tmp_path / "final"
    write_synthetic_final_dataset(data_dir)
    return data_dir


def test_training_run_is_logged_and_registry_flow_works(tmp_path: Path, local_store: tracking.MlflowSettings) -> None:
    from mlflow.tracking import MlflowClient

    from src.inference.shared_next_poi import OnnxSharedNextPoiRuntime
    from src.training import shared_next_poi_gru as training

    data_dir = write_dataset(tmp_path)
    no_env = tmp_path / "missing.env"
    common = ["--data-dir", str(data_dir), "--artifact-root", str(tmp_path / "artifacts"), "--mlflow", "--env-path", str(no_env)]
    training.main(["--model-version", "smoke-a", "--smoke", *common])

    client = MlflowClient(tracking_uri=local_store.tracking_uri, registry_uri=local_store.tracking_uri)
    experiment = client.get_experiment_by_name("test-experiment")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    assert run.data.params["split_strategy"] == "official"
    assert run.data.params["best.hidden_dim"] == "48"
    assert "test.masked.overall.masked_mrr_at_4" in run.data.metrics
    assert "test.masked_mrr_at_4_minus_popularity" in run.data.metrics
    assert "test.by_source.aihub_VL.masked_mrr_at_4" in run.data.metrics
    assert len(run.data.tags["dataset_sha256"]) == 64
    history = client.get_metric_history(run.info.run_id, "epoch.config0.valid_masked_mrr_at_4")
    assert [metric.step for metric in history] == [1]
    artifact_names = {item.path.split("/")[-1] for item in client.list_artifacts(run.info.run_id, tracking.SERVING_ARTIFACT_PATH)}
    assert {"model.onnx", "feature_encoder.pkl", "content_id_vocab.json", "metrics.json"} <= artifact_names
    # Smoke runs are never registered.
    assert model_registry.list_versions(client) == []

    # Register two folders, promote, roll back, and download the champion.
    with tracking.tracking_session(local_store) as session:
        first = model_registry.register_dir(session, local_store, tmp_path / "artifacts" / "smoke-a", None)
        second = model_registry.register_dir(session, local_store, tmp_path / "artifacts" / "smoke-a", "again")
        assert tracking.set_champion(session, str(first.version)) is None
        assert tracking.set_champion(session, str(second.version)).version == first.version
        assert tracking.set_champion(session, str(first.version)).version == second.version
        rows = model_registry.list_versions(session)
        assert [row["aliases"] for row in rows] == [["champion"], []]
        assert rows[0]["test_mrr@4"] is not None
        version, local = model_registry.download(session, tmp_path / "champion", None)
    assert version == str(first.version)
    runtime = OnnxSharedNextPoiRuntime(local)
    assert runtime.vocab["model_version"] == "smoke-a"


def test_register_dir_reads_the_notebook_metrics_format(tmp_path: Path, local_store: tracking.MlflowSettings) -> None:
    v1 = tracking.ROOT / "artifacts" / "shared_next_poi_gru_experiment" / "shared-next-poi-gru-v1"
    if not (v1 / "metrics.json").exists():
        pytest.skip("v1 artifacts not present")
    with tracking.tracking_session(local_store) as client:
        version = model_registry.register_dir(client, local_store, v1, None)
        assert version.tags["model_version"] == "shared-next-poi-gru-v1"
        assert float(version.tags["test.masked.overall.masked_mrr_at_4"]) == pytest.approx(0.2136, abs=1e-4)
