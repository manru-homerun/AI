"""Package a registered model for EC2: download it, validate it with the serving runtime, write a tarball.

    uv run python -m src.pipelines.package_model                # the champion
    uv run python -m src.pipelines.package_model --version 3    # a given registry version (e.g. a rollback)

Output in --out-dir (default build/model):
    <release>.tar.gz   the serving folder, files at the archive root; release = v<registry version>-<model_version>
    release.env        RELEASE_NAME, MODEL_VERSION, REGISTRY_VERSION for the deploy step

Validation loads the model the way ai-api does and asks it for a course and a recommendation in every supported
area. If anything fails, the command exits 1 and writes nothing, so a broken model never reaches EC2.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

from src.core.config import BACKEND_RECOMMENDATION_TOP_K, COURSE_POIS_PER_DAY
from src.fallback.travel import FALLBACK_CONTENT_IDS_BY_AREA
from src.preprocess.config import ROOT
from src.training import mlflow_tracking as tracking


# Keep in sync with REQUIRED_FILES in scripts/ec2/model_release.sh.
REQUIRED_FILES = (
    "model.onnx",
    "content_id_vocab.json",
    "train_config.json",
    "model_known_pois.json",
    "feature_encoder.pkl",
    "poi_master.csv",
    "model_version.json",
)
SAMPLE_REQUEST = {
    "travelDuration": "1",
    "travelPersona": 3,
    "ageGroup": "30",
    "gender": "남",
    "travelerStyle": "4",
    "preferredArea": ["11000"],
    "residenceArea": "11000",
    "hasChild": False,
    "hasElderly": False,
    "hasDisabled": False,
    "companionCount": 1,
}


def validate_artifact(artifact_dir: Path) -> tuple[str | None, list[str]]:
    """Returns (model_version, problems). No problems means ai-api can serve this folder."""
    from src.inference.shared_next_poi import OnnxSharedNextPoiRuntime
    from src.schemas.travel import TravelBackendRequest
    from src.services.travel_service import travel_generate_request_to_user_features

    missing = [name for name in REQUIRED_FILES if not (artifact_dir / name).is_file()]
    if missing:
        return None, [f"missing files: {', '.join(missing)}"]
    try:
        runtime = OnnxSharedNextPoiRuntime(artifact_dir)
    except Exception as exc:
        return None, [f"runtime failed to load: {type(exc).__name__}: {exc}"]

    problems: list[str] = []
    for area in sorted(FALLBACK_CONTENT_IDS_BY_AREA):
        try:
            features, trip_days = travel_generate_request_to_user_features(TravelBackendRequest(areaCode=area, **SAMPLE_REQUEST))
            course, _ = runtime.generate(features, trip_days=trip_days)
            expected = trip_days * COURSE_POIS_PER_DAY
            outside = [content_id for content_id in course if runtime.content_id_to_area_code.get(content_id) != area]
            if len(course) != expected or len(set(course)) != expected or outside:
                problems.append(f"{area}: course has {len(course)} POIs ({len(set(course))} distinct, {len(outside)} outside the area), expected {expected}")
                continue
            prefix = course[:2]
            items = runtime.recommend(user_features=features, area_code=area, content_id_sequence=prefix, top_k=BACKEND_RECOMMENDATION_TOP_K)
            bad = [item.content_id for item in items if item.content_id in prefix or runtime.content_id_to_area_code.get(item.content_id) != area]
            if len(items) != BACKEND_RECOMMENDATION_TOP_K or bad or not all(np.isfinite(item.score) for item in items):
                problems.append(f"{area}: {len(items)} recommendations, {len(bad)} repeated or outside the area")
        except Exception as exc:
            problems.append(f"{area}: {type(exc).__name__}: {exc}")
    return runtime.model_version, problems


def release_name(registry_version: str, model_version: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"v{registry_version}-{model_version}")


def write_package(artifact_dir: Path, out_dir: Path, registry_version: str, model_version: str) -> Path:
    name = release_name(registry_version, model_version)
    tarball = out_dir / f"{name}.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        for path in sorted(artifact_dir.iterdir()):
            if path.is_file():
                archive.add(path, arcname=path.name)
    with open(out_dir / "release.env", "w", encoding="utf-8", newline="\n") as fp:
        fp.write(f"RELEASE_NAME={name}\nMODEL_VERSION={model_version}\nREGISTRY_VERSION={registry_version}\n")
    return tarball


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, validate, and package a registered model for EC2.")
    parser.add_argument("--version", default=None, help="Registry version (default: the champion)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build" / "model")
    parser.add_argument("--env-path", type=Path, default=ROOT / ".env")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from src.training import model_registry

    args = parse_args(argv)
    tracking.load_env(args.env_path)
    out_dir = args.out_dir.resolve()
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    with tracking.tracking_session(tracking.MlflowSettings.from_env(), read_only=True) as client:
        registry_version, artifact_dir = model_registry.download(client, out_dir / "download", args.version)

    model_version, problems = validate_artifact(artifact_dir)
    if problems:
        print(f"version {registry_version} failed validation; nothing was packaged:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    assert model_version is not None
    tarball = write_package(artifact_dir, out_dir, registry_version, model_version)
    shutil.rmtree(out_dir / "download")
    print(f"packaged version {registry_version} ({model_version}) -> {tarball}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
