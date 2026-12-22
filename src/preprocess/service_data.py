"""Validate completed service travels from the backend and merge them with the AI Hub training set.

Input batches (backend CSV export, one pair per day or week):
    <service-dir>/trips_YYYYMMDD.csv        one row per completed travel
    <service-dir>/trip_items_YYYYMMDD.csv   one row per visited POI

Output (<output-dir>, the layout of data/processed/final plus service columns):
    final_traveler_features.csv, final_travel_features.csv, final_travel_sequence.csv,
    travel_sources.csv, rejected_service_trips.csv, manifest.json

    uv run python -m src.preprocess.service_data
    uv run python -m src.training.shared_next_poi_gru --data-dir data/processed/merged --model-version <name>

A travel with any invalid field is rejected as a whole and listed in rejected_service_trips.csv; the
rest of the batch is still merged. A tripId sent again replaces the earlier copy (latest completedAt wins).
completedAt is optional: without it a travel is dated by its batch (YYYYMMDD, the day it was completed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    AIHUB_SOURCE,
    FINAL_DATA_DIR,
    FINAL_SEQUENCE_FILENAME,
    FINAL_TRAVEL_FILENAME,
    FINAL_TRAVELER_FILENAME,
    MANIFEST_FILENAME,
    MERGED_DATA_DIR,
    MERGED_SOURCE_LABEL_COLUMNS,
    SERVICE_RAW_DIR,
    SERVICE_SOURCE,
    SOURCE_LABELS_FILENAME,
)
from .personas import SERVICE_AREA_CODE_TO_NAME, map_raw_theme_to_persona, parse_service_persona


SERVICE_ID_PREFIX = "svc_"
SERVICE_TIMEZONE = "Asia/Seoul"
MAX_PREFERRED_AREAS = 3
TRIP_COLUMNS = [
    "tripId",
    "userId",
    "areaCode",
    "travelDuration",
    "travelPersona",
    "ageGroup",
    "gender",
    "travelerStyle",
    "preferredArea",
    "residenceArea",
    "companionCount",
]
# Not model inputs, so a batch without them is still merged (noted in the manifest). completedAt only orders
# resent copies and the time-based test holdout; the batch date stands in for it.
FLAG_COLUMNS = ["hasChild", "hasElderly", "hasDisabled"]
OPTIONAL_TRIP_COLUMNS = ["completedAt", *FLAG_COLUMNS]
ITEM_COLUMNS = ["tripId", "dayIndex", "visitOrder", "contentId", "itemSource"]
OPTIONAL_ITEM_COLUMNS = ["title"]
ITEM_SOURCES = {"ai_course", "ai_suggestion", "user_added", "unknown"}
GENDERS = {"남", "여"}
BOOLEAN_VALUES = {"0": 0, "1": 1, "false": 0, "true": 1}
REJECTED_FILENAME = "rejected_service_trips.csv"

TRAVELER_COLUMNS = ["traveler_id", "residence_code", "gender", "age_grp", "travel_style", "travel_like_code"]
TRAVEL_COLUMNS = ["travel_id", "traveler_id", "companion_count", "theme", "travel_persona", "has_child", "has_elderly", "has_disabled"]
SEQUENCE_COLUMNS = ["travel_id", "day_index", "visit_order", "visit_area_nm", "content_id", "area", "item_source"]


class ServiceDataError(ValueError):
    """The batch files themselves are unusable (missing pair, missing columns)."""


@dataclass
class ServiceBatches:
    trips: pd.DataFrame
    items: pd.DataFrame
    files: list[Path]
    missing_optional_columns: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class ServiceTravels:
    traveler: pd.DataFrame
    travel: pd.DataFrame
    sequence: pd.DataFrame
    sources: pd.DataFrame
    rejected: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


def _text(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip()


def _small_int(value: Any) -> int | None:
    text = _text(value)
    return int(text) if text.isdigit() else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _read_batch_csv(path: Path, required: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ServiceDataError(f"{path.name} is missing columns: {missing}")
    return frame


def read_service_batches(service_dir: Path) -> ServiceBatches:
    trip_paths = sorted(service_dir.glob("trips_*.csv"))
    if not trip_paths:
        raise ServiceDataError(f"No trips_*.csv files found in {service_dir}")
    trips, items, files = [], [], []
    missing_optional: dict[str, list[str]] = {}
    for trip_path in trip_paths:
        batch = trip_path.stem[len("trips_") :]
        item_path = trip_path.with_name(f"trip_items_{batch}.csv")
        if not item_path.exists():
            raise ServiceDataError(f"{trip_path.name} has no matching {item_path.name}")
        trip_frame = _read_batch_csv(trip_path, TRIP_COLUMNS)
        item_frame = _read_batch_csv(item_path, ITEM_COLUMNS)
        absent = [column for column in OPTIONAL_TRIP_COLUMNS if column not in trip_frame.columns]
        if absent:
            missing_optional[trip_path.name] = absent
        for column in absent:
            trip_frame[column] = ""
        for column in OPTIONAL_ITEM_COLUMNS:
            if column not in item_frame.columns:
                item_frame[column] = ""
        trip_frame["batch"] = batch
        trip_frame["row_number"] = range(len(trip_frame))
        item_frame["batch"] = batch
        trips.append(trip_frame[[*TRIP_COLUMNS, *OPTIONAL_TRIP_COLUMNS, "batch", "row_number"]])
        items.append(item_frame[[*ITEM_COLUMNS, *OPTIONAL_ITEM_COLUMNS, "batch"]])
        files.extend([trip_path, item_path])
    return ServiceBatches(pd.concat(trips, ignore_index=True), pd.concat(items, ignore_index=True), files, missing_optional)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def parse_completed_at(value: Any) -> pd.Timestamp | None:
    text = _text(value)
    if not text:
        return None
    try:
        timestamp = pd.Timestamp(text)
    except (ValueError, TypeError):
        return None
    if pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(SERVICE_TIMEZONE)
    return timestamp.tz_convert(SERVICE_TIMEZONE)


def batch_date(batch: str) -> pd.Timestamp | None:
    """Midnight KST of a YYYYMMDD batch name, or None for other names."""
    if not re.fullmatch(r"\d{8}", batch):
        return None
    try:
        return pd.Timestamp(f"{batch[:4]}-{batch[4:6]}-{batch[6:]}").tz_localize(SERVICE_TIMEZONE)
    except ValueError:
        return None


def resolve_completed_at(value: Any, batch: str) -> tuple[pd.Timestamp | None, bool]:
    """Returns (timestamp, from_batch). An empty completedAt falls back to the batch date."""
    if _text(value):
        return parse_completed_at(value), False
    return batch_date(batch), True


def parse_preferred_area(value: Any) -> tuple[list[str] | None, bool]:
    """Returns (codes, truncated). Like the API, keeps the first three codes."""
    codes = [part for part in re.split(r"[;,\s]+", _text(value)) if part]
    if not codes or not all(re.fullmatch(r"\d{5}", code) for code in codes):
        return None, False
    unique = list(dict.fromkeys(codes))
    return unique[:MAX_PREFERRED_AREAS], len(unique) > MAX_PREFERRED_AREAS


def validate_trip_row(row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Normalize one trips row. Returns (normalized fields, reasons the row is invalid)."""
    reasons: list[str] = []
    normalized: dict[str, Any] = {"tripId": _text(row["tripId"]), "userId": _text(row["userId"])}
    if not normalized["tripId"]:
        reasons.append("tripId: empty")
    if not normalized["userId"]:
        reasons.append("userId: empty")

    completed_at, from_batch = resolve_completed_at(row["completedAt"], str(row.get("batch", "")))
    if completed_at is None:
        reasons.append(
            "completedAt: empty and the batch name is not YYYYMMDD" if from_batch else "completedAt: not an ISO 8601 datetime"
        )
    normalized["completedAt"] = completed_at
    normalized["completedAtFromBatch"] = from_batch

    area_code = _text(row["areaCode"])
    if area_code not in SERVICE_AREA_CODE_TO_NAME:
        reasons.append(f"areaCode: {area_code!r} is not a service area")
    normalized["areaCode"] = area_code

    duration = _small_int(row["travelDuration"])
    if duration not in {1, 2, 3}:
        reasons.append("travelDuration: must be 1, 2 or 3")
    normalized["travelDuration"] = duration

    persona = parse_service_persona(row["travelPersona"])
    if persona is None:
        reasons.append("travelPersona: must be 1-7")
    normalized["travelPersona"] = persona

    age_group = _small_int(row["ageGroup"])
    if age_group is None or age_group % 10 or not 10 <= age_group <= 90:
        reasons.append("ageGroup: must be a decade such as 20, 30")
    normalized["ageGroup"] = age_group

    gender = _text(row["gender"])
    if gender not in GENDERS:
        reasons.append("gender: must be 남 or 여")
    normalized["gender"] = gender

    style = _small_int(row["travelerStyle"])
    if style is None or not 1 <= style <= 7:
        reasons.append("travelerStyle: must be one code 1-7")
    normalized["travelerStyle"] = style

    preferred, truncated = parse_preferred_area(row["preferredArea"])
    if preferred is None:
        reasons.append("preferredArea: must be 1-3 five-digit codes separated by ';'")
    normalized["preferredArea"] = preferred
    normalized["preferredAreaTruncated"] = truncated

    residence = _text(row["residenceArea"])
    if not re.fullmatch(r"\d{2}|\d{5}", residence):
        reasons.append("residenceArea: must be a 2- or 5-digit code")
    normalized["residenceArea"] = residence

    for column in FLAG_COLUMNS:
        text = _text(row[column]).lower()
        flag = BOOLEAN_VALUES.get(text)
        if text and flag is None:
            reasons.append(f"{column}: must be 0 or 1")
        normalized[column] = flag if flag is not None else pd.NA

    companions = _small_int(row["companionCount"])
    if companions is None:
        reasons.append("companionCount: must be an integer >= 0")
    normalized["companionCount"] = companions
    return normalized, reasons


def validate_trip_items(items: pd.DataFrame, travel_duration: int | None) -> tuple[pd.DataFrame, list[str]]:
    """Validate one travel's items. Returns (normalized items, reasons the travel is invalid)."""
    if items.empty:
        return items, ["items: travel has no trip_items rows"]
    reasons: list[str] = []
    normalized = pd.DataFrame(
        {
            "dayIndex": items["dayIndex"].map(_small_int),
            "visitOrder": items["visitOrder"].map(_small_int),
            "contentId": items["contentId"].map(_text),
            "itemSource": items["itemSource"].map(lambda value: _text(value).lower()),
            "title": items["title"].map(_text),
        }
    )
    if normalized["dayIndex"].isna().any() or normalized["visitOrder"].isna().any():
        reasons.append("dayIndex/visitOrder: must be integers")
        return normalized, reasons
    if travel_duration is not None and not normalized["dayIndex"].between(1, travel_duration).all():
        reasons.append(f"dayIndex: must be between 1 and travelDuration ({travel_duration})")
    for day_index, day in normalized.groupby("dayIndex"):
        if sorted(day["visitOrder"]) != list(range(1, len(day) + 1)):
            reasons.append(f"visitOrder: day {day_index} is not 1..n without gaps or repeats")
    if not normalized["contentId"].map(lambda value: bool(re.fullmatch(r"\d+", value))).all():
        reasons.append("contentId: must be a digit string")
    if not normalized["itemSource"].isin(ITEM_SOURCES).all():
        reasons.append(f"itemSource: must be one of {sorted(ITEM_SOURCES)}")
    if normalized["contentId"].duplicated().any():
        reasons.append("contentId: repeated within the travel")
    return normalized.sort_values(["dayIndex", "visitOrder"], kind="mergesort"), reasons


def latest_trip_rows(trips: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep one row per tripId: latest completedAt, then later batch, then later row."""
    ordered = trips.assign(_completed=[resolve_completed_at(value, batch)[0] for value, batch in zip(trips["completedAt"], trips["batch"])])
    ordered["_sortable"] = ordered["_completed"].map(lambda ts: ts.value if ts is not None else -1)
    ordered = ordered.sort_values(["tripId", "_sortable", "batch", "row_number"], kind="mergesort")
    latest = ordered.drop_duplicates("tripId", keep="last").drop(columns=["_completed", "_sortable"])
    return latest.sort_values(["batch", "row_number"], kind="mergesort").reset_index(drop=True), len(trips) - len(latest)


def build_service_travels(batches: ServiceBatches) -> ServiceTravels:
    trips = batches.trips.assign(tripId=batches.trips["tripId"].map(_text))
    items = batches.items.assign(tripId=batches.items["tripId"].map(_text))
    latest, superseded = latest_trip_rows(trips)
    kept_keys = set(zip(latest["tripId"], latest["batch"]))
    item_keys = list(zip(items["tripId"], items["batch"]))
    known_trip_ids = set(trips["tripId"])
    orphan_items = int(sum(trip_id not in known_trip_ids for trip_id, _ in item_keys))
    items_by_key = {key: group for key, group in items.groupby(["tripId", "batch"], sort=False)}

    traveler_rows, travel_rows, sequence_rows, source_rows, rejected_rows = [], [], [], [], []
    truncated_preferred = 0
    dated_by_batch = 0
    item_source_counts: dict[str, int] = {}
    for row in latest.to_dict("records"):
        trip, reasons = validate_trip_row(row)
        trip_items = items_by_key.get((trip["tripId"], row["batch"]), items.iloc[0:0])
        normalized_items, item_reasons = validate_trip_items(trip_items, trip["travelDuration"])
        reasons.extend(item_reasons)
        if reasons:
            rejected_rows.append({"tripId": trip["tripId"], "batch": row["batch"], "reasons": "; ".join(reasons)})
            continue

        travel_id = SERVICE_ID_PREFIX + trip["tripId"]
        truncated_preferred += int(trip["preferredAreaTruncated"])
        dated_by_batch += int(trip["completedAtFromBatch"])
        traveler_rows.append(
            {
                "traveler_id": travel_id,  # service preferences are recorded per travel
                "residence_code": trip["residenceArea"],
                "gender": trip["gender"],
                "age_grp": trip["ageGroup"],
                "travel_style": trip["travelerStyle"],
                "travel_like_code": ";".join(trip["preferredArea"]),
            }
        )
        travel_rows.append(
            {
                "travel_id": travel_id,
                "traveler_id": travel_id,
                "companion_count": trip["companionCount"],
                "theme": pd.NA,
                "travel_persona": trip["travelPersona"],
                "has_child": trip["hasChild"],
                "has_elderly": trip["hasElderly"],
                "has_disabled": trip["hasDisabled"],
            }
        )
        area_name = SERVICE_AREA_CODE_TO_NAME[trip["areaCode"]]
        for item in normalized_items.to_dict("records"):
            item_source_counts[item["itemSource"]] = item_source_counts.get(item["itemSource"], 0) + 1
            sequence_rows.append(
                {
                    "travel_id": travel_id,
                    "day_index": item["dayIndex"],
                    "visit_order": item["visitOrder"],
                    "visit_area_nm": item["title"] or item["contentId"],
                    "content_id": item["contentId"],
                    "area": area_name,
                    "item_source": item["itemSource"],
                }
            )
        source_rows.append(
            {
                "travel_id": travel_id,
                "source": SERVICE_SOURCE,
                "source_split": pd.NA,
                "user_id": trip["userId"],
                "completed_at": trip["completedAt"].isoformat(),
            }
        )

    rejected = pd.DataFrame(rejected_rows, columns=["tripId", "batch", "reasons"])
    reason_counts: dict[str, int] = {}
    for reasons in rejected["reasons"]:
        for reason in reasons.split("; "):
            key = reason.split(":", 1)[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
    stats = {
        "batches": sorted(trips["batch"].unique().tolist()),
        "trip_rows_read": len(trips),
        "item_rows_read": len(items),
        "superseded_trip_rows": superseded,
        "unique_trips": len(latest),
        "accepted_trips": len(travel_rows),
        "rejected_trips": len(rejected),
        "rejected_by_field": dict(sorted(reason_counts.items())),
        "orphan_item_rows": orphan_items,
        "stale_item_rows": int(sum(key not in kept_keys for key in item_keys)) - orphan_items,
        "preferred_area_truncated": truncated_preferred,
        "completed_at_from_batch_date": dated_by_batch,
        "item_source_counts": dict(sorted(item_source_counts.items())),
        "missing_optional_columns": batches.missing_optional_columns,
    }
    return ServiceTravels(
        traveler=pd.DataFrame(traveler_rows, columns=TRAVELER_COLUMNS),
        travel=pd.DataFrame(travel_rows, columns=TRAVEL_COLUMNS),
        sequence=pd.DataFrame(sequence_rows, columns=SEQUENCE_COLUMNS),
        sources=pd.DataFrame(source_rows, columns=MERGED_SOURCE_LABEL_COLUMNS),
        rejected=rejected,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Merge with AI Hub
# ---------------------------------------------------------------------------


def read_base_dataset(base_dir: Path) -> dict[str, pd.DataFrame]:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(base_dir / name, encoding="utf-8-sig", dtype=str)

    labels_path = base_dir / SOURCE_LABELS_FILENAME
    if not labels_path.exists():
        raise ServiceDataError(
            f"{labels_path} is missing; create the AI Hub TL/VL labels with `python -m src.preprocess.source_labels`"
        )
    base = {
        "traveler": read(FINAL_TRAVELER_FILENAME),
        "travel": read(FINAL_TRAVEL_FILENAME),
        "sequence": read(FINAL_SEQUENCE_FILENAME),
        "sources": read(SOURCE_LABELS_FILENAME),
    }
    if not base["sources"]["source"].eq(AIHUB_SOURCE).all():
        raise ServiceDataError(f"{base_dir} must contain AI Hub travels only; pass the original final/ directory as --base-dir")
    return base


def merge_datasets(base: dict[str, pd.DataFrame], service: ServiceTravels) -> dict[str, pd.DataFrame]:
    """AI Hub rows first in their original order, then service travels ordered by completion time."""
    travel = base["travel"].copy()
    if "travel_persona" not in travel.columns:
        travel["travel_persona"] = travel["theme"].map(map_raw_theme_to_persona).astype("Int64")
    sources = base["sources"].copy()
    sources["user_id"] = sources["travel_id"].map(dict(zip(travel["travel_id"], travel["traveler_id"])))
    sources["completed_at"] = pd.NA

    order = service.sources.sort_values(["completed_at", "travel_id"], kind="mergesort")["travel_id"].tolist()
    rank = {travel_id: idx for idx, travel_id in enumerate(order)}

    def service_sorted(frame: pd.DataFrame, key: str) -> pd.DataFrame:
        return frame.assign(_rank=frame[key].map(rank)).sort_values("_rank", kind="mergesort").drop(columns="_rank")

    collisions = set(travel["travel_id"]) & set(service.travel["travel_id"])
    if collisions:
        raise ServiceDataError(f"Service travel IDs collide with AI Hub IDs: {sorted(collisions)[:10]}")

    def concat(left: pd.DataFrame, right: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        # object dtype keeps integer codes as "1", not "1.0", when the other source leaves the column empty.
        frames = [frame.reindex(columns=columns).astype(object) for frame in (left, right) if not frame.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    traveler_columns = list(dict.fromkeys([*base["traveler"].columns, *TRAVELER_COLUMNS]))
    travel_columns = list(dict.fromkeys([*travel.columns, *TRAVEL_COLUMNS]))
    sequence_columns = list(dict.fromkeys([*base["sequence"].columns, *SEQUENCE_COLUMNS]))
    return {
        FINAL_TRAVELER_FILENAME: concat(base["traveler"], service_sorted(service.traveler, "traveler_id"), traveler_columns),
        FINAL_TRAVEL_FILENAME: concat(travel, service_sorted(service.travel, "travel_id"), travel_columns),
        FINAL_SEQUENCE_FILENAME: concat(base["sequence"], service_sorted(service.sequence, "travel_id"), sequence_columns),
        SOURCE_LABELS_FILENAME: concat(sources, service_sorted(service.sources, "travel_id"), MERGED_SOURCE_LABEL_COLUMNS),
    }


def dataset_counts(merged: dict[str, pd.DataFrame]) -> dict[str, Any]:
    sources = merged[SOURCE_LABELS_FILENAME]
    key = sources["source"].astype(str) + sources["source_split"].map(lambda split: "" if pd.isna(split) else f"/{split}")
    source_of = dict(zip(sources["travel_id"], sources["source"]))
    sequence_source = merged[FINAL_SEQUENCE_FILENAME]["travel_id"].map(source_of)
    return {
        "travels_by_source": {str(name): int(count) for name, count in key.value_counts().sort_index().items()},
        "sequence_rows_by_source": {str(name): int(count) for name, count in sequence_source.value_counts().sort_index().items()},
        "service_users": int(sources.loc[sources["source"].eq(SERVICE_SOURCE), "user_id"].nunique()),
    }


def write_merged_dataset(
    output_dir: Path,
    merged: dict[str, pd.DataFrame],
    service: ServiceTravels,
    input_files: list[Path],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in merged.items():
        frame.to_csv(output_dir / name, index=False, encoding="utf-8-sig")
    service.rejected.to_csv(output_dir / REJECTED_FILENAME, index=False, encoding="utf-8-sig")
    output_hashes = {name: sha256_file(output_dir / name) for name in sorted(merged)}
    manifest = {
        # Hash of the four training files only, so it identifies the dataset regardless of when it was built.
        "dataset_sha256": hashlib.sha256(json.dumps(output_hashes, sort_keys=True).encode("utf-8")).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "counts": dataset_counts(merged),
        "service": service.stats,
        "outputs": output_hashes,
        "inputs": {str(path): sha256_file(path) for path in input_files},
    }
    with open(output_dir / MANIFEST_FILENAME, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)
    return manifest


def build_merged_dataset(service_dir: Path, base_dir: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.resolve() == base_dir.resolve():
        raise ServiceDataError("--output-dir must differ from --base-dir so the AI Hub set is never overwritten")
    base = read_base_dataset(base_dir)
    batches = read_service_batches(service_dir)
    service = build_service_travels(batches)
    merged = merge_datasets(base, service)
    base_files = [base_dir / name for name in (FINAL_TRAVELER_FILENAME, FINAL_TRAVEL_FILENAME, FINAL_SEQUENCE_FILENAME, SOURCE_LABELS_FILENAME)]
    return write_merged_dataset(output_dir, merged, service, [*base_files, *batches.files])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate service travel CSVs and merge them with the AI Hub training set.")
    parser.add_argument("--service-dir", type=Path, default=SERVICE_RAW_DIR)
    parser.add_argument("--base-dir", type=Path, default=FINAL_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MERGED_DATA_DIR)
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 when any service travel is rejected")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_merged_dataset(args.service_dir, args.base_dir, args.output_dir)
    service = manifest["service"]
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "dataset_sha256": manifest["dataset_sha256"],
                "travels_by_source": manifest["counts"]["travels_by_source"],
                "accepted_trips": service["accepted_trips"],
                "rejected_trips": service["rejected_trips"],
                "rejected_by_field": service["rejected_by_field"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.strict and service["rejected_trips"]:
        print(f"{service['rejected_trips']} travels rejected; see {args.output_dir / REJECTED_FILENAME}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
