from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.preprocess.config import SOURCE_LABELS_FILENAME
from src.preprocess.io import build_source_labels, source_split_from_path

pytest.importorskip("torch")
pytest.importorskip("onnx")

from src.training import shared_next_poi_gru as training  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def travel_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["travel_id", "user_id", "source", "source_split", "completed_at"])


def aihub_rows(prefix: str, count: int, source_split: str) -> list[dict]:
    return [
        {"travel_id": f"{prefix}{idx}", "user_id": f"{prefix}u{idx}", "source": "aihub", "source_split": source_split, "completed_at": pd.NaT}
        for idx in range(count)
    ]


def service_rows() -> list[dict]:
    # u0 travels early and late, so its early travel must be dropped once the late one is held out.
    rows = []
    for idx in range(10):
        rows.append(
            {
                "travel_id": f"svc{idx}",
                "user_id": "u0" if idx in {0, 9} else f"u{idx}",
                "source": "service",
                "source_split": pd.NA,
                "completed_at": f"2026-10-{idx + 1:02d}T12:00:00+09:00",
            }
        )
    return rows


def test_source_split_from_path_reads_training_and_validation_dirs() -> None:
    assert source_split_from_path(Path("raw/central/1.데이터/Training/02.라벨링데이터/TL_csv.zip")) == "TL"
    assert source_split_from_path(Path("raw/central/1.데이터/Validation/02.라벨링데이터/VL_csv.zip")) == "VL"
    with pytest.raises(ValueError):
        source_split_from_path(Path("raw/central/TL_csv.zip"))


def test_build_source_labels_rejects_travel_in_two_zips() -> None:
    travel = pd.DataFrame({"TRAVEL_ID": ["a", "a"], "__source_split": ["TL", "VL"]})
    with pytest.raises(ValueError, match="more than one label zip"):
        build_source_labels(travel)


def test_official_split_puts_vl_and_latest_service_travels_in_test() -> None:
    model_input = travel_frame([*aihub_rows("tl", 40, "TL"), *aihub_rows("vl", 8, "VL"), *service_rows()])
    assignments, report = training.split_travels(model_input, "official", service_holdout_fraction=0.2, seed=0)
    split_of = dict(zip(assignments["travel_id"], assignments["split"]))

    assert {split_of[f"vl{idx}"] for idx in range(8)} == {"test"}
    assert all(split_of[f"tl{idx}"] in {"train", "valid"} for idx in range(40))
    # The latest 20% of service travels (svc8, svc9) are the time-based holdout.
    assert split_of["svc8"] == split_of["svc9"] == "test"
    assert all(split_of[f"svc{idx}"] != "test" for idx in range(1, 8))
    # svc0 belongs to a held-out user, so it is dropped instead of leaking that user into training.
    assert "svc0" not in split_of
    assert report["dropped_service_travels_of_holdout_users"] == 1
    assert report["service_holdout_cutoff"].startswith("2026-10-09")
    assert report["user_overlap"] == {"train_valid": 0, "train_test": 0, "valid_test": 0}


def test_service_holdout_keeps_its_fraction_when_timestamps_tie() -> None:
    # The backend's first batch stamped every travel with the same completedAt.
    rows = [
        {"travel_id": f"svc{idx:02d}", "user_id": f"u{idx}", "source": "service", "source_split": pd.NA, "completed_at": "2026-09-29T00:00:00+09:00"}
        for idx in range(20)
    ]
    assignments, _ = training.split_travels(travel_frame([*rows, *aihub_rows("tl", 10, "TL"), *aihub_rows("vl", 2, "VL")]), "official", service_holdout_fraction=0.15)
    held_out = assignments.loc[assignments["source"].eq("service") & assignments["split"].eq("test"), "travel_id"].tolist()
    assert held_out == ["svc17", "svc18", "svc19"]


def test_official_split_keeps_every_trip_of_a_user_in_one_split() -> None:
    rows = [
        {"travel_id": f"t{idx}", "user_id": f"u{idx // 3}", "source": "service", "source_split": pd.NA, "completed_at": f"2026-09-{idx % 28 + 1:02d}"}
        for idx in range(60)
    ]
    assignments, _ = training.split_travels(travel_frame([*rows, *aihub_rows("vl", 4, "VL")]), "official", seed=1)
    service = assignments.loc[assignments["source"].eq("service")]
    assert (service.groupby("user_id")["split"].nunique() == 1).all()


def test_official_split_requires_tl_vl_labels() -> None:
    model_input = travel_frame(aihub_rows("tl", 10, "TL"))
    model_input["source_split"] = pd.NA
    with pytest.raises(ValueError, match="TL/VL"):
        training.split_travels(model_input, "official")


def test_random_split_is_deterministic_and_disjoint() -> None:
    model_input = travel_frame(aihub_rows("t", 100, "TL"))
    first, _ = training.split_travels(model_input, "random", seed=42)
    second, report = training.split_travels(model_input, "random", seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert report["travel_counts"] == {"train": 70, "valid": 15, "test": 15}


def write_synthetic_final_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True)
    areas = {"서울": [f"1{idx:03d}" for idx in range(12)], "부산": [f"2{idx:03d}" for idx in range(12)]}
    traveler_rows, travel_rows, sequence_rows, label_rows = [], [], [], []
    for idx in range(60):
        traveler_id = f"p{idx:03d}"
        travel_id = f"t_{traveler_id}"
        area_name = "서울" if idx % 2 == 0 else "부산"
        pois = areas[area_name]
        traveler_rows.append(
            {
                "traveler_id": traveler_id,
                "residence_code": 11 if idx % 3 else 26,
                "gender": "남" if idx % 2 else "여",
                "age_grp": 20 + 10 * (idx % 4),
                "travel_style": 1 + idx % 7,
                "travel_like_code": 11 if idx % 2 == 0 else 26,
            }
        )
        travel_rows.append({"travel_id": travel_id, "traveler_id": traveler_id, "companion_count": idx % 4, "theme": [1, 3, 22, 21][idx % 4]})
        label_rows.append({"travel_id": travel_id, "source": "aihub", "source_split": "VL" if idx % 5 == 0 else "TL"})
        for order in range(4):
            content_id = pois[(idx + order * 3) % len(pois)]
            sequence_rows.append(
                {"travel_id": travel_id, "day_index": 1, "visit_order": order + 1, "visit_area_nm": f"poi {content_id}", "content_id": content_id, "area": area_name}
            )
    pd.DataFrame(traveler_rows).to_csv(data_dir / training.TRAVELER_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame(travel_rows).to_csv(data_dir / training.TRAVEL_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame(sequence_rows).to_csv(data_dir / training.SEQUENCE_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame(label_rows).to_csv(data_dir / SOURCE_LABELS_FILENAME, index=False, encoding="utf-8-sig")


def test_smoke_run_writes_artifacts_the_serving_runtime_can_load(tmp_path: Path) -> None:
    data_dir = tmp_path / "final"
    write_synthetic_final_dataset(data_dir)
    metrics = training.main(
        ["--model-version", "smoke", "--data-dir", str(data_dir), "--artifact-root", str(tmp_path / "artifacts"), "--smoke"]
    )
    artifact_dir = tmp_path / "artifacts" / "smoke"

    expected = {
        "best_shared_next_poi_gru.pt",
        "content_id_vocab.json",
        "feature_encoder.pkl",
        "metrics.json",
        "model.onnx",
        "model_known_pois.json",
        "model_version.json",
        "onnx_export.json",
        "poi_master.csv",
        "split_assignments.csv",
        "train_config.json",
    }
    assert expected <= {path.name for path in artifact_dir.iterdir()}
    assert metrics["split"]["source_counts"]["test"] == {"aihub/VL": 12}
    assert set(metrics["test"]["by_source"]) == {"aihub_VL"}
    assert metrics["onnx_export"]["torch_onnx_max_abs_diff"] < 1e-4
    assert json.loads((artifact_dir / "model_version.json").read_text(encoding="utf-8"))["split_strategy"] == "official"

    # Serving has no torch: the encoder pickle must resolve to the torch-free runtime module.
    assert b"src.inference.shared_next_poi" in (artifact_dir / "feature_encoder.pkl").read_bytes()
    script = (
        "import sys; from pathlib import Path\n"
        "from src.inference.shared_next_poi import OnnxSharedNextPoiRuntime\n"
        f"runtime = OnnxSharedNextPoiRuntime(Path({str(artifact_dir)!r}))\n"
        "items = runtime.recommend(user_features={'areaCode': '11000', 'travelPersona': 3}, area_code='11000', "
        "content_id_sequence=sorted(runtime.train_known_input_content_ids)[:1], top_k=2)\n"
        "assert 'torch' not in sys.modules, 'runtime imported torch'\n"
        "print(len(items))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_main_refuses_to_overwrite_existing_artifacts(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "taken").mkdir(parents=True)
    (tmp_path / "artifacts" / "taken" / "model.onnx").write_bytes(b"")
    with pytest.raises(FileExistsError):
        training.main(["--model-version", "taken", "--artifact-root", str(tmp_path / "artifacts"), "--smoke"])


def test_pickled_encoder_round_trips(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {column: ["1", "2"] for column in training.SCALAR_CONTEXT_COLUMNS} | {training.PREFERRED_AREA_COLUMN: [["11000"], ["26000", "11000"]]}
    )
    encoder = training.ContextFeatureEncoder(training.SCALAR_CONTEXT_COLUMNS, training.PREFERRED_AREA_COLUMN).fit(frame)
    path = tmp_path / "encoder.pkl"
    path.write_bytes(pickle.dumps(encoder))
    from src.inference.shared_next_poi import load_pickle_compat

    restored = load_pickle_compat(path)
    assert (restored.transform(frame) == encoder.transform(frame)).all()
    assert encoder.output_dim == restored.transform(frame).shape[1]


def capped_split(max_service_share: float) -> tuple[pd.DataFrame, dict]:
    service = [
        {"travel_id": f"svc{idx:02d}", "user_id": f"s{idx}", "source": "service", "source_split": pd.NA, "completed_at": f"2026-10-{idx + 1:02d}T12:00:00+09:00"}
        for idx in range(30)
    ]
    rows = [*service, *aihub_rows("tl", 10, "TL"), *aihub_rows("vl", 2, "VL")]
    return training.split_travels(travel_frame(rows), "official", service_holdout_fraction=0.1, max_service_share=max_service_share)


def test_service_share_cap_keeps_all_aihub_and_the_newest_service_travels() -> None:
    uncapped, uncapped_report = capped_split(1.0)
    capped, report = capped_split(0.5)
    assert uncapped_report["capped_service_travels"] == 0

    pool = capped.loc[capped["split"].isin(["train", "valid"])]
    service_pool = pool.loc[pool["source"].eq("service"), "travel_id"]
    assert pool["source_split"].eq("TL").sum() == 10  # every TL travel stays
    assert len(service_pool) == 10 and report["capped_service_travels"] == 17  # 27 service in the pool, capped at 10
    assert sorted(service_pool) == [f"svc{idx:02d}" for idx in range(17, 27)]  # the oldest are left out
    test_ids = lambda frame: sorted(frame.loc[frame["split"].eq("test"), "travel_id"])  # noqa: E731
    assert test_ids(capped) == test_ids(uncapped)  # the fixed test set does not move


class FixedLogits(training.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = training.nn.Parameter(training.torch.tensor([2.0, 0.5, -1.0]))

    def forward(self, user_features, sequences, lengths):
        return self.logits.expand(user_features.size(0), -1)


def epoch_loss(samples: list[dict]) -> float:
    return training.run_epoch(FixedLogits(), training.make_loader(samples, batch_size=8, shuffle=False), training.torch.device("cpu"))


def test_user_added_weight_scales_only_the_weighted_labels() -> None:
    samples = [{"prefix": [1], "user_features": training.np.zeros(2, dtype="float32"), "label": label} for label in (0, 1, 2)]
    per_sample = -training.torch.log_softmax(training.torch.tensor([2.0, 0.5, -1.0]), dim=0).numpy()
    assert epoch_loss(samples) == pytest.approx(per_sample.mean(), rel=1e-6)
    assert epoch_loss([{**sample, "weight": 1.0} for sample in samples]) == pytest.approx(per_sample.mean(), rel=1e-6)
    weighted = [{**sample, "weight": 3.0 if sample["label"] == 2 else 1.0} for sample in samples]
    assert epoch_loss(weighted) == pytest.approx((per_sample[0] + per_sample[1] + 3 * per_sample[2]) / 5, rel=1e-6)


def test_user_added_labels_get_the_weight_in_training(tmp_path: Path) -> None:
    data_dir = tmp_path / "final"
    write_synthetic_final_dataset(data_dir)
    sequence_path = data_dir / training.SEQUENCE_FILENAME
    sequence = pd.read_csv(sequence_path, dtype=str, encoding="utf-8-sig")
    sequence["item_source"] = sequence["visit_order"].map({"1": "ai_course", "2": "ai_course", "3": "user_added", "4": "ai_suggestion"})
    sequence.to_csv(sequence_path, index=False, encoding="utf-8-sig")
    args = ["--model-version", "weighted", "--data-dir", str(data_dir), "--artifact-root", str(tmp_path / "artifacts"), "--smoke"]

    metrics = training.main([*args, "--user-added-weight", "2.0"])
    # One user_added label per train travel day (visit 3 of 4).
    assert metrics["loss_weighting"] == {"user_added_weight": 2.0, "weighted_train_samples": metrics["sample_sizes"]["train"] // 4}
    assert training.main([*args, "--overwrite"])["loss_weighting"]["weighted_train_samples"] == 0
