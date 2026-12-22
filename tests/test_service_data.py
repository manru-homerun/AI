from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import service_data
from src.preprocess.config import (
    FINAL_SEQUENCE_FILENAME,
    FINAL_TRAVEL_FILENAME,
    FINAL_TRAVELER_FILENAME,
    MANIFEST_FILENAME,
    SOURCE_LABELS_FILENAME,
)
from src.preprocess.personas import map_raw_theme_to_persona, parse_service_persona


TRIP_HEADER = "tripId,userId,completedAt,areaCode,travelDuration,travelPersona,ageGroup,gender,travelerStyle,preferredArea,residenceArea,hasChild,hasElderly,hasDisabled,companionCount"
ITEM_HEADER = "tripId,dayIndex,visitOrder,contentId,title,itemSource"
VALID_TRIP = "trp_1,u_a,2026-10-01T14:32:10+09:00,41110,1,3,30,남,4,41110;11000,11000,0,0,0,1"
VALID_ITEMS = [
    "trp_1,1,1,129437,화성행궁,ai_course",
    "trp_1,1,2,264394,수원 화성 화홍문,ai_course",
    "trp_1,1,3,264392,창룡문,user_added",
]


def write_base(base_dir: Path) -> None:
    base_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "traveler_id": ["e1", "e2"],
            "residence_code": ["41", "11"],
            "gender": ["남", "여"],
            "age_grp": ["40", "20"],
            "travel_style": ["5", "6"],
            "travel_like_code": ["50", "11"],
        }
    ).to_csv(base_dir / FINAL_TRAVELER_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {"travel_id": ["e_e1", "e_e2"], "traveler_id": ["e1", "e2"], "companion_count": ["2", "1"], "theme": ["22", "7"]}
    ).to_csv(base_dir / FINAL_TRAVEL_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame(
        {
            "travel_id": ["e_e1", "e_e1", "e_e2"],
            "day_index": ["1", "1", "1"],
            "visit_order": ["3", "4", "2"],
            "visit_area_nm": ["창룡문", "수원 화성 화홍문", "경복궁"],
            "content_id": ["264392", "264394", "126508"],
            "area": ["수원", "수원", "서울"],
        }
    ).to_csv(base_dir / FINAL_SEQUENCE_FILENAME, index=False, encoding="utf-8-sig")
    pd.DataFrame({"travel_id": ["e_e1", "e_e2"], "source": ["aihub", "aihub"], "source_split": ["TL", "VL"]}).to_csv(
        base_dir / SOURCE_LABELS_FILENAME, index=False, encoding="utf-8-sig"
    )


def write_batch(service_dir: Path, batch: str, trips: list[str], items: list[str]) -> None:
    service_dir.mkdir(parents=True, exist_ok=True)
    (service_dir / f"trips_{batch}.csv").write_text("\n".join([TRIP_HEADER, *trips]) + "\n", encoding="utf-8-sig")
    (service_dir / f"trip_items_{batch}.csv").write_text("\n".join([ITEM_HEADER, *items]) + "\n", encoding="utf-8-sig")


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    paths = {"base": tmp_path / "final", "service": tmp_path / "service", "out": tmp_path / "merged"}
    write_base(paths["base"])
    return paths


def build(dirs: dict[str, Path]) -> dict:
    return service_data.build_merged_dataset(dirs["service"], dirs["base"], dirs["out"])


def read_out(dirs: dict[str, Path], name: str) -> pd.DataFrame:
    return pd.read_csv(dirs["out"] / name, dtype=str, encoding="utf-8-sig")


def test_persona_codes_share_one_table() -> None:
    assert map_raw_theme_to_persona("22") == 1
    assert map_raw_theme_to_persona("1.0") == 2
    assert map_raw_theme_to_persona("7") is None
    assert parse_service_persona("7") == 7
    assert parse_service_persona("8") is None
    assert parse_service_persona("") is None


def test_valid_batch_is_merged_after_ai_hub_rows(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], VALID_ITEMS)
    manifest = build(dirs)

    travel = read_out(dirs, FINAL_TRAVEL_FILENAME)
    assert travel["travel_id"].tolist() == ["e_e1", "e_e2", "svc_trp_1"]
    # AI Hub themes and service personas land in the same 1-7 column; theme 7 has no persona.
    assert travel["travel_persona"].fillna("").tolist() == ["1", "", "3"]
    assert travel.loc[2, ["has_child", "has_elderly", "has_disabled", "companion_count"]].tolist() == ["0", "0", "0", "1"]

    traveler = read_out(dirs, FINAL_TRAVELER_FILENAME).set_index("traveler_id")
    assert traveler.loc["svc_trp_1", "travel_like_code"] == "41110;11000"
    assert traveler.loc["svc_trp_1", "residence_code"] == "11000"

    sequence = read_out(dirs, FINAL_SEQUENCE_FILENAME)
    service_rows = sequence[sequence["travel_id"].eq("svc_trp_1")]
    assert service_rows["content_id"].tolist() == ["129437", "264394", "264392"]
    assert set(service_rows["area"]) == {"수원"}
    assert service_rows["item_source"].tolist() == ["ai_course", "ai_course", "user_added"]

    sources = read_out(dirs, SOURCE_LABELS_FILENAME).set_index("travel_id")
    assert sources.loc["svc_trp_1", "user_id"] == "u_a"
    assert sources.loc["svc_trp_1", "completed_at"] == "2026-10-01T14:32:10+09:00"
    assert sources.loc["e_e1", "user_id"] == "e1"

    assert manifest["counts"]["travels_by_source"] == {"aihub/TL": 1, "aihub/VL": 1, "service": 1}
    assert manifest["counts"]["sequence_rows_by_source"] == {"aihub": 3, "service": 3}
    assert json.loads((dirs["out"] / MANIFEST_FILENAME).read_text(encoding="utf-8"))["dataset_sha256"] == manifest["dataset_sha256"]


def test_dataset_hash_is_stable_and_tracks_content(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], VALID_ITEMS)
    first = build(dirs)["dataset_sha256"]
    assert build(dirs)["dataset_sha256"] == first
    write_batch(dirs["service"], "20261002", [VALID_TRIP.replace("trp_1", "trp_2")], [item.replace("trp_1", "trp_2") for item in VALID_ITEMS])
    assert build(dirs)["dataset_sha256"] != first


def test_resent_trip_keeps_latest_copy_and_its_items(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], VALID_ITEMS)
    resent = VALID_TRIP.replace("2026-10-01T14:32:10", "2026-10-02T09:00:00").replace("41110;11000", "41110;11000;28000;30000")
    write_batch(dirs["service"], "20261002", [resent], ["trp_1,1,1,129437,화성행궁,ai_course", "trp_1,1,2,264392,창룡문,user_added"])
    manifest = build(dirs)

    sequence = read_out(dirs, FINAL_SEQUENCE_FILENAME)
    assert sequence.loc[sequence["travel_id"].eq("svc_trp_1"), "content_id"].tolist() == ["129437", "264392"]
    traveler = read_out(dirs, FINAL_TRAVELER_FILENAME).set_index("traveler_id")
    assert traveler.loc["svc_trp_1", "travel_like_code"] == "41110;11000;28000"  # truncated to 3 like the API
    assert manifest["service"]["superseded_trip_rows"] == 1
    assert manifest["service"]["stale_item_rows"] == 3
    assert manifest["service"]["preferred_area_truncated"] == 1


def test_invalid_trip_fields_reject_only_that_trip(dirs: dict[str, Path]) -> None:
    bad = "trp_bad,u_b,not-a-date,99999,4,9,25,M,8,1100,1,2,0,0,-1"
    write_batch(dirs["service"], "20261001", [VALID_TRIP, bad], [*VALID_ITEMS, "trp_bad,1,1,126508,경복궁,ai_course"])
    manifest = build(dirs)

    assert read_out(dirs, FINAL_TRAVEL_FILENAME)["travel_id"].tolist()[-1] == "svc_trp_1"
    rejected = read_out(dirs, service_data.REJECTED_FILENAME)
    assert rejected["tripId"].tolist() == ["trp_bad"]
    reasons = rejected.loc[0, "reasons"]
    for field in ["completedAt", "areaCode", "travelDuration", "travelPersona", "ageGroup", "gender", "travelerStyle", "preferredArea", "residenceArea", "hasChild", "companionCount"]:
        assert f"{field}:" in reasons
    assert manifest["service"]["accepted_trips"] == 1
    assert manifest["service"]["rejected_trips"] == 1


@pytest.mark.parametrize(
    ("items", "reason"),
    [
        (["trp_1,1,1,129437,a,ai_course", "trp_1,1,3,264394,b,ai_course"], "visitOrder"),
        (["trp_1,2,1,129437,a,ai_course"], "dayIndex"),
        (["trp_1,1,1,129437,a,ai_course", "trp_1,1,2,129437,a,ai_course"], "contentId: repeated"),
        (["trp_1,1,1,129437,a,recommended"], "itemSource"),
        (["trp_1,1,1,12943x,a,ai_course"], "contentId: must be a digit string"),
        ([], "items: travel has no trip_items rows"),
    ],
)
def test_item_rules_reject_the_travel(dirs: dict[str, Path], items: list[str], reason: str) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], items)
    manifest = build(dirs)
    assert manifest["service"]["accepted_trips"] == 0
    assert reason in read_out(dirs, service_data.REJECTED_FILENAME).loc[0, "reasons"]


def test_batch_without_optional_flag_columns_is_merged(dirs: dict[str, Path]) -> None:
    # The backend's first real batch omitted hasChild/hasElderly/hasDisabled; they are not model inputs.
    columns = [column for column in TRIP_HEADER.split(",") if column not in service_data.FLAG_COLUMNS]
    values = dict(zip(TRIP_HEADER.split(","), VALID_TRIP.split(",")))
    dirs["service"].mkdir(parents=True)
    trips = [",".join(columns), ",".join(values[column] for column in columns)]
    (dirs["service"] / "trips_20261001.csv").write_text("\n".join(trips) + "\n", encoding="utf-8-sig")
    (dirs["service"] / "trip_items_20261001.csv").write_text("\n".join([ITEM_HEADER, *VALID_ITEMS]) + "\n", encoding="utf-8-sig")
    manifest = build(dirs)
    assert manifest["service"]["accepted_trips"] == 1
    assert manifest["service"]["missing_optional_columns"] == {"trips_20261001.csv": ["hasChild", "hasElderly", "hasDisabled"]}
    travel = read_out(dirs, FINAL_TRAVEL_FILENAME).set_index("travel_id")
    assert travel.loc["svc_trp_1", ["has_child", "has_elderly", "has_disabled"]].isna().all()


def test_items_without_a_trip_are_counted_as_orphans(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], [*VALID_ITEMS, "trp_missing,1,1,126508,경복궁,ai_course"])
    assert build(dirs)["service"]["orphan_item_rows"] == 1


def test_completed_at_falls_back_to_the_batch_date(dirs: dict[str, Path]) -> None:
    # completedAt is not a model input; without it the batch date (day of completion) orders travels.
    columns = [column for column in TRIP_HEADER.split(",") if column != "completedAt"]
    values = dict(zip(TRIP_HEADER.split(","), VALID_TRIP.split(",")))
    dirs["service"].mkdir(parents=True)
    trips = [",".join(columns), ",".join(values[column] for column in columns)]
    (dirs["service"] / "trips_20261001.csv").write_text("\n".join(trips) + "\n", encoding="utf-8-sig")
    (dirs["service"] / "trip_items_20261001.csv").write_text("\n".join([ITEM_HEADER, *VALID_ITEMS]) + "\n", encoding="utf-8-sig")
    resent = VALID_TRIP.replace("2026-10-01T14:32:10+09:00", "").replace("41110;11000", "28000")
    write_batch(dirs["service"], "20261002", [resent], VALID_ITEMS)
    manifest = build(dirs)

    assert manifest["service"]["missing_optional_columns"] == {"trips_20261001.csv": ["completedAt"]}
    assert manifest["service"]["completed_at_from_batch_date"] == 1
    assert manifest["service"]["superseded_trip_rows"] == 1
    traveler = read_out(dirs, FINAL_TRAVELER_FILENAME).set_index("traveler_id")
    assert traveler.loc["svc_trp_1", "travel_like_code"] == "28000"  # the later batch wins
    sources = read_out(dirs, SOURCE_LABELS_FILENAME).set_index("travel_id")
    assert sources.loc["svc_trp_1", "completed_at"] == "2026-10-02T00:00:00+09:00"


def test_naive_completed_at_is_read_as_kst(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP.replace("+09:00", "")], VALID_ITEMS)
    build(dirs)
    sources = read_out(dirs, SOURCE_LABELS_FILENAME).set_index("travel_id")
    assert sources.loc["svc_trp_1", "completed_at"] == "2026-10-01T14:32:10+09:00"


def test_structural_problems_fail_the_whole_run(dirs: dict[str, Path]) -> None:
    with pytest.raises(service_data.ServiceDataError, match="No trips_"):
        build(dirs)
    dirs["service"].mkdir(exist_ok=True)
    (dirs["service"] / "trips_20261001.csv").write_text(TRIP_HEADER + "\n" + VALID_TRIP + "\n", encoding="utf-8-sig")
    with pytest.raises(service_data.ServiceDataError, match="no matching trip_items_20261001.csv"):
        build(dirs)
    (dirs["service"] / "trip_items_20261001.csv").write_text("tripId,dayIndex\ntrp_1,1\n", encoding="utf-8-sig")
    with pytest.raises(service_data.ServiceDataError, match="missing columns"):
        build(dirs)


def test_base_and_output_are_protected(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], VALID_ITEMS)
    with pytest.raises(service_data.ServiceDataError, match="must differ"):
        service_data.build_merged_dataset(dirs["service"], dirs["base"], dirs["base"])
    build(dirs)
    # A merged directory already holds service travels and must not be merged again.
    with pytest.raises(service_data.ServiceDataError, match="AI Hub travels only"):
        service_data.build_merged_dataset(dirs["service"], dirs["out"], dirs["out"].parent / "again")


def test_strict_mode_exits_nonzero_on_rejections(dirs: dict[str, Path]) -> None:
    write_batch(dirs["service"], "20261001", [VALID_TRIP], ["trp_1,1,2,129437,a,ai_course"])
    argv = ["--service-dir", str(dirs["service"]), "--base-dir", str(dirs["base"]), "--output-dir", str(dirs["out"])]
    assert service_data.main(argv) == 0
    assert service_data.main([*argv, "--strict"]) == 1


def test_training_loader_reads_merged_dataset(dirs: dict[str, Path]) -> None:
    pytest.importorskip("torch")
    from src.training import shared_next_poi_gru as training

    write_batch(dirs["service"], "20261001", [VALID_TRIP], VALID_ITEMS)
    build(dirs)
    traveler_df, travel_df, seq, coverage = training.load_final_dataset(dirs["out"], dirs["out"] / SOURCE_LABELS_FILENAME, True)
    travel = travel_df.set_index("travel_id")
    assert travel.loc["e_e1", "travel_persona"] == "1"
    assert travel.loc["e_e2", "travel_persona"] == training.MISSING_CONTEXT_TOKEN
    assert travel.loc["svc_trp_1", ["source", "user_id", "completed_at", "travel_persona"]].tolist() == [
        "service",
        "u_a",
        "2026-10-01T14:32:10+09:00",
        "3",
    ]
    preferred = traveler_df.set_index("traveler_id")["preferred_area_codes"]
    assert preferred["svc_trp_1"] == ["41110", "11000"]
    assert preferred["e1"] == ["50000"]
    assert coverage["source_counts"] == {"aihub/TL": 1, "aihub/VL": 1, "service": 1}
