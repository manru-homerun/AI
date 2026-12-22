"""Write travel_sources.csv (travel_id, source, source_split) for an existing travel feature CSV.

The final/ training set was built outside this repository, so its TL/VL origin is recovered by
looking every travel_id up in the raw AI Hub label zips.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import FINAL_DATA_DIR, RAW_ROOT, SOURCE_LABELS_FILENAME
from .io import load_source_labels_from_raw, save_source_labels


def label_travels(travel_ids: pd.Series, raw_root: Path) -> pd.DataFrame:
    raw_labels = load_source_labels_from_raw(raw_root)
    wanted = pd.DataFrame({"travel_id": travel_ids.astype("string").drop_duplicates()})
    labels = wanted.merge(raw_labels, on="travel_id", how="left", validate="one_to_one")
    missing = labels["source_split"].isna()
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} travel_id values were not found in the raw label zips under {raw_root}: "
            f"{labels.loc[missing, 'travel_id'].head(10).tolist()}"
        )
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label travels with their AI Hub source split (TL/VL).")
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--travel-path", type=Path, default=FINAL_DATA_DIR / "final_travel_features.csv")
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_path or args.travel_path.parent / SOURCE_LABELS_FILENAME
    travel = pd.read_csv(args.travel_path, encoding="utf-8-sig", dtype="string")
    labels = label_travels(travel["travel_id"], args.raw_root)
    save_source_labels(labels, output_path)
    counts = labels.groupby(["source", "source_split"]).size().to_dict()
    print(f"wrote {len(labels):,} rows to {output_path}: {counts}")


if __name__ == "__main__":
    main()
