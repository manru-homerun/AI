from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("torch")

from src.pipelines import package_model  # noqa: E402
from src.training import mlflow_tracking as tracking  # noqa: E402
from src.training import model_registry  # noqa: E402
from tests.test_mlflow_tracking import local_store  # noqa: E402,F401

ARTIFACTS = tracking.ROOT / "artifacts" / "shared_next_poi_gru_experiment"


def register(settings: tracking.MlflowSettings, artifact_dir: Path, promote: bool) -> str:
    with tracking.tracking_session(settings) as client:
        version = str(model_registry.register_dir(client, settings, artifact_dir, None).version)
        if promote:
            tracking.set_champion(client, version)
    return version


def package(tmp_path: Path, *extra: str) -> int:
    return package_model.main(["--out-dir", str(tmp_path / "out"), "--env-path", str(tmp_path / "none.env"), *extra])


@pytest.mark.parametrize("name", ["shared-next-poi-gru-v1", "shared-next-poi-gru-v2"])
def test_repo_models_pass_validation(name: str) -> None:
    model_version, problems = package_model.validate_artifact(ARTIFACTS / name)
    assert problems == []
    assert model_version == name


def test_champion_is_packaged_with_its_release_env(tmp_path: Path, local_store: tracking.MlflowSettings) -> None:  # noqa: F811
    register(local_store, ARTIFACTS / "shared-next-poi-gru-v1", promote=True)
    assert package(tmp_path) == 0

    out = tmp_path / "out"
    tarball = out / "v1-shared-next-poi-gru-v1.tar.gz"
    with tarfile.open(tarball) as archive:
        names = archive.getnames()
    assert set(package_model.REQUIRED_FILES) <= set(names)
    assert all("/" not in name for name in names)  # files at the archive root
    assert (out / "release.env").read_text(encoding="utf-8") == (
        "RELEASE_NAME=v1-shared-next-poi-gru-v1\nMODEL_VERSION=shared-next-poi-gru-v1\nREGISTRY_VERSION=1\n"
    )
    assert not (out / "download").exists()


def test_broken_model_is_never_packaged(tmp_path: Path, local_store: tracking.MlflowSettings, capsys: pytest.CaptureFixture) -> None:  # noqa: F811
    broken = tmp_path / "broken"
    shutil.copytree(ARTIFACTS / "shared-next-poi-gru-v1", broken)
    (broken / "model.onnx").write_bytes(b"not an onnx model")
    register(local_store, ARTIFACTS / "shared-next-poi-gru-v1", promote=True)
    version = register(local_store, broken, promote=False)

    assert package(tmp_path, "--version", version) == 1
    assert "runtime failed to load" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*.tar.gz"))
    assert not (tmp_path / "out" / "release.env").exists()


def test_missing_file_is_reported() -> None:
    model_version, problems = package_model.validate_artifact(ARTIFACTS / "shared-next-poi-gru-v1-missing")
    assert model_version is None and problems == [f"missing files: {', '.join(package_model.REQUIRED_FILES)}"]
