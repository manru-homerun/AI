from __future__ import annotations

from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from .config import (
    AIHUB_SOURCE,
    REGIONS,
    SOURCE_LABEL_COLUMNS,
    SOURCE_LABELS_FILENAME,
    SPLIT_DIR_TO_SOURCE_SPLIT,
    TABLE_PREFIXES,
    ZIP_NAMES,
)


def read_csv_from_zip(zip_path: Path, filename_prefix: str) -> pd.DataFrame:
    with ZipFile(zip_path) as zf:
        matches = [
            name
            for name in zf.namelist()
            if PurePosixPath(name).name.startswith(filename_prefix)
            and PurePosixPath(name).suffix.lower() == ".csv"
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one {filename_prefix!r} CSV in {zip_path}, "
                f"found {len(matches)}: {matches}"
            )
        with zf.open(matches[0]) as fp:
            return pd.read_csv(fp, encoding="utf-8-sig", dtype="string")


def region_from_path(path: Path) -> str:
    for part in path.parts:
        if part in REGIONS:
            return part
    raise ValueError(f"Could not infer region from path: {path}")


def source_split_from_path(path: Path) -> str:
    for part in path.parts:
        if part in SPLIT_DIR_TO_SOURCE_SPLIT:
            return SPLIT_DIR_TO_SOURCE_SPLIT[part]
    raise ValueError(f"Could not infer TL/VL split from path: {path}")


def find_label_zip_paths(raw_root: Path) -> list[Path]:
    zip_paths = [
        path
        for path in sorted(raw_root.rglob("*_csv.zip"))
        if path.name in ZIP_NAMES and {"Training", "Validation"}.intersection(path.parts)
    ]
    if not zip_paths:
        raise FileNotFoundError(f"No TL_csv.zip or VL_csv.zip files found under {raw_root}")
    return zip_paths


def load_all_tables(raw_root: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, list[pd.DataFrame]] = {key: [] for key in TABLE_PREFIXES}

    for zip_path in find_label_zip_paths(raw_root):
        region = region_from_path(zip_path)
        source_split = source_split_from_path(zip_path)
        for table_name, prefix in TABLE_PREFIXES.items():
            table = read_csv_from_zip(zip_path, prefix)
            table["__region"] = region
            table["__source_split"] = source_split
            table["__source_zip"] = str(zip_path)
            tables[table_name].append(table)

    return {
        table_name: pd.concat(parts, ignore_index=True)
        for table_name, parts in tables.items()
    }


def build_source_labels(travel: pd.DataFrame) -> pd.DataFrame:
    """One row per AI Hub travel: which release split (TL/VL) it came from."""
    labels = pd.DataFrame(
        {
            "travel_id": travel["TRAVEL_ID"].astype("string"),
            "source": AIHUB_SOURCE,
            "source_split": travel["__source_split"].astype("string"),
        }
    )
    duplicated = labels["travel_id"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "TRAVEL_ID appears in more than one label zip: "
            f"{sorted(labels.loc[duplicated, 'travel_id'].unique())[:10]}"
        )
    return labels[SOURCE_LABEL_COLUMNS]


def load_source_labels_from_raw(raw_root: Path) -> pd.DataFrame:
    travel_parts = []
    for zip_path in find_label_zip_paths(raw_root):
        travel = read_csv_from_zip(zip_path, TABLE_PREFIXES["travel"])
        travel["__source_split"] = source_split_from_path(zip_path)
        travel_parts.append(travel)
    return build_source_labels(pd.concat(travel_parts, ignore_index=True))


def save_source_labels(labels: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels[SOURCE_LABEL_COLUMNS].to_csv(output_path, index=False, encoding="utf-8-sig")


def read_env_key(env_path: Path, key_name: str = "DATA_OPENAPI_KEY") -> str | None:
    if not env_path.exists():
        return None

    raw = env_path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Windows editors often save .env with Korean comments as CP949.
        text = raw.decode("cp949")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != key_name:
            continue
        return value.strip().strip('"').strip("'")
    return None


def read_env_keys(env_path: Path, key_names: list[str] | tuple[str, ...]) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for key_name in key_names:
        value = read_env_key(env_path, key_name)
        if value:
            keys.append((key_name, value))
    return keys


def save_outputs(
    input_df: pd.DataFrame,
    travel_seq: pd.DataFrame,
    output_root: Path,
    source_labels: pd.DataFrame | None = None,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    input_df.to_csv(output_root / "total_input.csv", index=False, encoding="utf-8-sig")
    travel_seq.to_csv(output_root / "total_travel_seq.csv", index=False, encoding="utf-8-sig")
    # Kept out of total_input.csv: the legacy trainers treat every non-trip_id column as a feature.
    if source_labels is not None:
        save_source_labels(source_labels, output_root / SOURCE_LABELS_FILENAME)
