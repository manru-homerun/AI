"""Inspect and operate the `shared-next-poi-gru` Model Registry (champion alias).

    uv run python -m src.training.model_registry list
    uv run python -m src.training.model_registry promote --version 3
    uv run python -m src.training.model_registry register-dir --artifact-dir artifacts/shared_next_poi_gru_experiment/shared-next-poi-gru-v1 --promote
    uv run python -m src.training.model_registry download --dst build/champion

Every command runs in a tracking session, so the S3 copy of mlflow.db is pulled first and pushed after.
`promote` moves the alias only; deciding whether a version deserves it is the retraining gate's job.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.preprocess.config import ROOT
from src.training import mlflow_tracking as tracking


def _version_row(version: Any, aliases: list[str]) -> dict[str, Any]:
    return {
        "version": version.version,
        "aliases": aliases,
        "model_version": version.tags.get("model_version"),
        "split_strategy": version.tags.get("split_strategy"),
        "dataset_sha256": (version.tags.get("dataset_sha256") or "")[:12],
        "test_mrr@4": version.tags.get("test.masked.overall.masked_mrr_at_4"),
        "popularity_test_mrr@4": version.tags.get("popularity_baseline.test.masked.overall.masked_mrr_at_4"),
        "run_id": version.run_id,
    }


def list_versions(client: Any) -> list[dict[str, Any]]:
    from mlflow.exceptions import MlflowException

    try:
        model = client.get_registered_model(tracking.REGISTERED_MODEL_NAME)
    except MlflowException:
        return []
    aliases_by_version: dict[str, list[str]] = {}
    for alias, version in (model.aliases or {}).items():
        aliases_by_version.setdefault(str(version), []).append(alias)
    versions = client.search_model_versions(f"name='{tracking.REGISTERED_MODEL_NAME}'")
    rows = [_version_row(version, sorted(aliases_by_version.get(str(version.version), []))) for version in versions]
    return sorted(rows, key=lambda row: int(row["version"]))


def register_dir(client: Any, settings: tracking.MlflowSettings, artifact_dir: Path, run_name: str | None) -> Any:
    """Log an artifact folder that was not produced with --mlflow (e.g. the notebook-trained v1) and register it."""
    artifact_dir = artifact_dir.resolve()
    with open(artifact_dir / "metrics.json", encoding="utf-8") as fp:
        metrics = json.load(fp)
    if "test" in metrics and "popularity_baseline" in metrics:
        run_metrics = tracking.summary_metrics(metrics)
        history = metrics.get("experiments", [])
    else:
        run_metrics = tracking.legacy_summary_metrics(metrics)
        history = []
    model_version = str(metrics.get("model_version") or artifact_dir.name)
    tags = {"model_version": model_version, "imported_from": str(artifact_dir.relative_to(ROOT) if artifact_dir.is_relative_to(ROOT) else artifact_dir)}
    if metrics.get("data"):
        tags["dataset_sha256"] = tracking.dataset_fingerprint(metrics)
    if metrics.get("split", {}).get("strategy"):
        tags["split_strategy"] = metrics["split"]["strategy"]
    tags.update(tracking.git_tags())
    now = time.time()
    run_id = tracking.log_training_run(
        client,
        settings,
        artifact_dir=artifact_dir,
        params={"model_version": model_version, "imported": "true"},
        metrics=run_metrics,
        history=history,
        tags=tags,
        run_name=run_name or model_version,
        started_at=now,
        finished_at=now,
    )
    return tracking.register_run(client, run_id, run_metrics, tags)


def download(client: Any, dst: Path, version: str | None) -> tuple[str, Path]:
    import mlflow

    model_version = (
        client.get_model_version(tracking.REGISTERED_MODEL_NAME, version)
        if version
        else tracking.champion_version(client)
    )
    if model_version is None:
        raise SystemExit(f"{tracking.REGISTERED_MODEL_NAME} has no '{tracking.CHAMPION_ALIAS}' alias yet")
    dst.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(artifact_uri=model_version.source, dst_path=str(dst))
    return str(model_version.version), Path(local)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Operate the {tracking.REGISTERED_MODEL_NAME} Model Registry.")
    parser.add_argument("--env-path", type=Path, default=ROOT / ".env")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show versions, aliases, and test metrics")
    promote = commands.add_parser("promote", help=f"Point the {tracking.CHAMPION_ALIAS} alias at a version")
    promote.add_argument("--version", required=True)
    register = commands.add_parser("register-dir", help="Log and register an existing artifact folder")
    register.add_argument("--artifact-dir", type=Path, required=True)
    register.add_argument("--run-name", default=None)
    register.add_argument("--promote", action="store_true", help=f"Also make it the {tracking.CHAMPION_ALIAS}")
    fetch = commands.add_parser("download", help="Download a version's serving folder (default: champion)")
    fetch.add_argument("--dst", type=Path, required=True)
    fetch.add_argument("--version", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tracking.load_env(args.env_path)
    settings = tracking.MlflowSettings.from_env()
    with tracking.tracking_session(settings) as client:
        if args.command == "list":
            print(json.dumps(list_versions(client), ensure_ascii=False, indent=2))
        elif args.command == "promote":
            previous = tracking.set_champion(client, args.version)
            print(f"{tracking.CHAMPION_ALIAS}: {previous.version if previous else None} -> {args.version}")
        elif args.command == "register-dir":
            version = register_dir(client, settings, args.artifact_dir, args.run_name)
            print(f"registered {tracking.REGISTERED_MODEL_NAME} version {version.version} (run {version.run_id})")
            if args.promote:
                previous = tracking.set_champion(client, str(version.version))
                print(f"{tracking.CHAMPION_ALIAS}: {previous.version if previous else None} -> {version.version}")
        elif args.command == "download":
            version, local = download(client, args.dst, args.version)
            print(f"downloaded version {version} to {local}")


if __name__ == "__main__":
    main()
