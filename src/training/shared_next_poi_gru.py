"""Train the shared next-POI GRU served by /recommend and /generate-course.

Ported from notebooks/gru_shared_next_poi_masked_experiment.ipynb. One run builds the full-data
vocabulary, splits travels, trains the config grid, exports ONNX, and evaluates the exported
artifact through the serving runtime (OnnxSharedNextPoiRuntime).

    uv run python -m src.training.shared_next_poi_gru --model-version shared-next-poi-gru-v2

Split strategies:
    official  AI Hub VL and the latest service travels (by completed_at) form the test set; the
              rest is split into train/valid by user, so no user appears in two splits.
    random    The notebook's travel_id-level 70/15/15 split, kept to reproduce v1 numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.core.config import COURSE_POIS_PER_DAY
from src.inference.export_shared_next_poi_gru_onnx import export_onnx
from src.inference.shared_next_poi import (
    BOS_TOKEN,
    MISSING_CONTEXT_TOKEN,
    PAD_TOKEN,
    ContextFeatureEncoder,
    OnnxSharedNextPoiRuntime,
    cap_companion_count,
    normalize_area_code_5digit,
    normalize_content_id,
    normalize_context,
    normalize_preferred_area_list,
    normalize_service_persona,
)
from src.model.gru_content import GRUContentConfig, GRUContentRecommender
from src.preprocess.config import (
    AIHUB_SOURCE,
    FINAL_DATA_DIR,
    FINAL_SEQUENCE_FILENAME,
    FINAL_TRAVEL_FILENAME,
    FINAL_TRAVELER_FILENAME,
    MANIFEST_FILENAME,
    ROOT,
    SERVICE_SOURCE,
    SOURCE_LABELS_FILENAME,
)
from src.preprocess.personas import RAW_THEME_TO_PERSONA, SERVICE_AREA_NAME_TO_CODE, map_raw_theme_to_persona


SEED = 42
DEFAULT_ARTIFACT_ROOT = ROOT / "artifacts" / "shared_next_poi_gru_experiment"
CHECKPOINT_NAME = "best_shared_next_poi_gru.pt"
SPECIAL_TOKEN_IDS = [0, 1]
MIN_SEQUENCE_LEN = 1
MAX_SEQUENCE_LEN = 20
SERVICE_TOP_K = 4
REPORT_KS = (1, 4, 10)
PRIMARY_METRIC = "masked_mrr@4"
SELECTION_METRIC = "valid.overall.masked_mrr@4"
SPLIT_STRATEGIES = ("official", "random")
SPLIT_NAMES = ("train", "valid", "test")
# Feedback-loop guard: service travels may be at most this share of the train/valid pool (AI Hub TL is always kept
# in full), so the model keeps learning from data it did not influence.
MAX_SERVICE_SHARE = 0.5
USER_ADDED_SOURCE = "user_added"

TRAVELER_FILENAME = FINAL_TRAVELER_FILENAME
TRAVEL_FILENAME = FINAL_TRAVEL_FILENAME
SEQUENCE_FILENAME = FINAL_SEQUENCE_FILENAME
SCALAR_CONTEXT_COLUMNS = [
    "companion_count_bucket",
    "travel_persona",
    "residence_area_code",
    "gender",
    "age_grp",
    "traveler_style",
]
PREFERRED_AREA_COLUMN = "preferred_area_codes"
EXPERIMENT_GRID = (
    GRUContentConfig(embedding_dim=16, hidden_dim=48, dropout=0.2, learning_rate=1e-3, batch_size=64, epochs=8),
    GRUContentConfig(embedding_dim=16, hidden_dim=64, dropout=0.2, learning_rate=1e-3, batch_size=64, epochs=8),
    GRUContentConfig(embedding_dim=32, hidden_dim=64, dropout=0.2, learning_rate=1e-3, batch_size=64, epochs=8),
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def persona_from_theme(value: Any) -> str:
    persona = map_raw_theme_to_persona(value)
    return MISSING_CONTEXT_TOKEN if persona is None else str(persona)


def source_label(source: Any, source_split: Any) -> str:
    """"aihub/TL", "aihub/VL", "service" (service travels have no release split)."""
    return str(source) if pd.isna(source_split) else f"{source}/{source_split}"


def mode_or_first(values: pd.Series) -> str:
    clean = values.dropna().astype(str)
    if clean.empty:
        return ""
    modes = clean.mode()
    return str(modes.iloc[0] if not modes.empty else clean.iloc[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 1. Load CSVs and normalize service context
# ---------------------------------------------------------------------------


def load_source_labels(path: Path | None, travel_ids: pd.Series, required: bool) -> pd.DataFrame:
    if path is None or not path.exists():
        if required:
            raise FileNotFoundError(
                f"Source labels not found at {path}. The official split needs TL/VL labels; create them with "
                "`python -m src.preprocess.source_labels`."
            )
        return pd.DataFrame({"travel_id": travel_ids, "source": pd.NA, "source_split": pd.NA, "user_id": pd.NA, "completed_at": pd.NA})
    labels = pd.read_csv(path, encoding="utf-8-sig", dtype="string")
    missing = sorted(set(travel_ids) - set(labels["travel_id"]))
    if missing:
        raise ValueError(f"{len(missing)} travel_id values have no source label in {path}: {missing[:10]}")
    # Merged datasets (src.preprocess.service_data) add the service user and completion time.
    for column in ["user_id", "completed_at"]:
        if column not in labels.columns:
            labels[column] = pd.NA
    return labels[["travel_id", "source", "source_split", "user_id", "completed_at"]]


def load_final_dataset(
    data_dir: Path,
    source_labels_path: Path | None,
    require_source_labels: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    # Read as text: ID codes are categorical, and service rows must not turn integer columns into floats.
    traveler_raw = pd.read_csv(data_dir / TRAVELER_FILENAME, encoding="utf-8-sig", dtype=str)
    travel_raw = pd.read_csv(data_dir / TRAVEL_FILENAME, encoding="utf-8-sig", dtype=str)
    sequence_raw = pd.read_csv(data_dir / SEQUENCE_FILENAME, encoding="utf-8-sig", dtype=str)
    required = {
        TRAVELER_FILENAME: (traveler_raw, {"traveler_id", "residence_code", "gender", "age_grp", "travel_style", "travel_like_code"}),
        TRAVEL_FILENAME: (travel_raw, {"travel_id", "traveler_id", "companion_count", "theme"}),
        SEQUENCE_FILENAME: (sequence_raw, {"travel_id", "day_index", "visit_order", "visit_area_nm", "content_id", "area"}),
    }
    for filename, (frame, columns) in required.items():
        missing_columns = columns - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{filename} is missing columns: {sorted(missing_columns)}")

    traveler_df = traveler_raw.copy()
    traveler_df["residence_area_code"] = traveler_df["residence_code"].map(normalize_area_code_5digit)
    # AI Hub stores one sido code; service travels store up to three 5-digit codes joined by ';'.
    traveler_df["preferred_area_codes"] = traveler_df["travel_like_code"].map(normalize_preferred_area_list)
    traveler_df["gender"] = traveler_df["gender"].map(normalize_context)
    traveler_df["age_grp"] = traveler_df["age_grp"].map(normalize_context)
    traveler_df["traveler_style"] = traveler_df["travel_style"].map(normalize_context)
    traveler_df = traveler_df[["traveler_id", "residence_area_code", "preferred_area_codes", "gender", "age_grp", "traveler_style"]]

    travel_df = travel_raw.copy()
    raw_theme_codes = travel_df["theme"].dropna().map(normalize_content_id)
    unmapped_theme_counts = raw_theme_codes.loc[~raw_theme_codes.isin(RAW_THEME_TO_PERSONA)].value_counts().sort_index()
    if "travel_persona" in travel_df.columns:
        # Merged datasets already hold personas 1-7 for both sources (see src.preprocess.personas).
        travel_df["travel_persona"] = travel_df["travel_persona"].map(normalize_service_persona)
    else:
        travel_df["travel_persona"] = travel_df["theme"].map(persona_from_theme)
    travel_df["companion_count_bucket"] = travel_df["companion_count"].map(cap_companion_count)
    labels = load_source_labels(source_labels_path, travel_df["travel_id"], required=require_source_labels)
    travel_df = travel_df.merge(labels, on="travel_id", how="left", validate="one_to_one")
    travel_df["user_id"] = travel_df["user_id"].fillna(travel_df["traveler_id"]).astype(str)
    travel_df = travel_df[
        ["travel_id", "traveler_id", "companion_count_bucket", "travel_persona", "source", "source_split", "user_id", "completed_at"]
    ]

    seq = sequence_raw.copy()
    seq["content_id"] = seq["content_id"].map(normalize_content_id)
    seq["area_name"] = seq["area"].astype(str).str.strip()
    seq["content_name"] = seq["visit_area_nm"].astype(str).str.strip()
    seq["area_code"] = seq["area_name"].map(SERVICE_AREA_NAME_TO_CODE).fillna(MISSING_CONTEXT_TOKEN)
    seq["day_index"] = pd.to_numeric(seq["day_index"], errors="coerce").astype("Int64")
    seq["visit_order"] = pd.to_numeric(seq["visit_order"], errors="coerce").astype("Int64")
    if "item_source" not in seq.columns:  # AI Hub-only datasets
        seq["item_source"] = pd.NA
    seq = seq.loc[seq["content_id"].ne("") & seq["area_code"].ne(MISSING_CONTEXT_TOKEN)].copy()
    seq = seq.sort_values(["travel_id", "day_index", "visit_order"], kind="mergesort")

    coverage = {
        "traveler_rows": len(traveler_raw),
        "travel_rows": len(travel_raw),
        "sequence_rows": len(sequence_raw),
        "supported_sequence_rows": len(seq),
        "service_persona_unique": sorted(travel_df["travel_persona"].unique()),
        "unmapped_raw_theme_counts": {str(key): int(value) for key, value in unmapped_theme_counts.items()},
        "companion_bucket_counts": {str(key): int(value) for key, value in travel_df["companion_count_bucket"].value_counts().sort_index().items()},
        "source_counts": {
            source_label(source, split): int(count)
            for (source, split), count in travel_df.groupby(["source", "source_split"], dropna=False).size().items()
        },
    }
    return traveler_df, travel_df, seq, coverage


# ---------------------------------------------------------------------------
# 2. (travel_id, day_index, area_code) sequences and full-data POI vocabulary
# ---------------------------------------------------------------------------


class Vocabulary:
    """Token IDs over every supported POI, built before splitting so IDs are stable across splits."""

    def __init__(self, seq: pd.DataFrame, model_version: str) -> None:
        poi_master = (
            seq.groupby("content_id", as_index=False)
            .agg(
                area_code=("area_code", mode_or_first),
                area_name=("area_name", mode_or_first),
                content_name=("content_name", mode_or_first),
                visit_count=("travel_id", "size"),
            )
            .sort_values(["area_code", "content_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        content_ids = sorted(poi_master["content_id"].astype(str).tolist())
        self.version = "content-vocab-" + hashlib.sha256(",".join(content_ids).encode("utf-8")).hexdigest()[:12]
        self.content_id_to_token: dict[str, int] = {PAD_TOKEN: 0, BOS_TOKEN: 1}
        self.content_id_to_token.update({content_id: idx + 2 for idx, content_id in enumerate(content_ids)})
        self.token_to_content_id = {token_id: content_id for content_id, token_id in self.content_id_to_token.items()}
        self.master_content_ids = set(content_ids)
        poi_master["token_id"] = poi_master["content_id"].map(self.content_id_to_token).astype("Int64")
        poi_master["model_version"] = model_version
        poi_master["vocab_version"] = self.version
        self.poi_master = poi_master

    @property
    def size(self) -> int:
        return len(self.content_id_to_token)


def build_model_input(seq: pd.DataFrame, travel_df: pd.DataFrame, traveler_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    # Deduplicate repeated POIs inside a travel day/area. Sequences stay per travel day so the model
    # never learns a transition from yesterday's last POI to today's first one.
    day_seq_source = (
        seq.sort_values(["travel_id", "day_index", "visit_order", "content_id"], kind="mergesort")
        .drop_duplicates(["travel_id", "day_index", "area_code", "content_id"], keep="first")
    )
    travel_day_area_counts = day_seq_source.groupby(["travel_id", "day_index"])["area_code"].nunique()
    same_day_as_previous = day_seq_source[["travel_id", "day_index"]].eq(day_seq_source[["travel_id", "day_index"]].shift()).all(axis=1)
    diagnostics = {
        "mixed_travel_day_count": int((travel_day_area_counts > 1).sum()),
        "cross_area_transition_count": int((same_day_as_previous & day_seq_source["area_code"].ne(day_seq_source["area_code"].shift())).sum()),
    }
    day_sequences = (
        day_seq_source.groupby(["travel_id", "day_index", "area_code"], sort=False)
        .agg(content_sequence=("content_id", list), area_sequence=("area_code", list), item_source_sequence=("item_source", list))
        .reset_index()
    )
    day_sequences["sequence_len"] = day_sequences["content_sequence"].map(len)

    trip_features = travel_df.merge(traveler_df, on="traveler_id", how="inner", validate="many_to_one")
    model_input = trip_features.merge(day_sequences, on="travel_id", how="inner", validate="one_to_many")
    model_input = model_input.loc[model_input["sequence_len"] >= MIN_SEQUENCE_LEN].copy()
    model_input["travel_day_id"] = (
        model_input["travel_id"].astype(str) + "::" + model_input["day_index"].astype(str) + "::" + model_input["area_code"].astype(str)
    )
    if model_input.duplicated(["travel_id", "day_index", "area_code"]).any():
        raise AssertionError("model_input must have one row per (travel_id, day_index, area_code)")
    diagnostics["model_input_day_rows"] = len(model_input)
    return model_input.reset_index(drop=True), diagnostics


# ---------------------------------------------------------------------------
# 3. Split
# ---------------------------------------------------------------------------


def _travel_table(model_input: pd.DataFrame) -> pd.DataFrame:
    travels = model_input.drop_duplicates("travel_id")[["travel_id", "user_id", "source", "source_split", "completed_at"]].copy()
    # Namespace user IDs by source so AI Hub and service IDs can never collide.
    travels["user_key"] = travels["source"].astype(str) + ":" + travels["user_id"].astype(str)
    return travels.reset_index(drop=True)


def _cap_service_travels(pool: pd.DataFrame, max_service_share: float) -> set[str]:
    """Service travel_ids to leave out so service is at most max_service_share of the pool. Oldest go first.
    A pool without AI Hub travels has nothing to anchor the share to and is left as it is."""
    is_service = pool["source"].eq(SERVICE_SOURCE)
    n_service, n_other = int(is_service.sum()), int((~is_service).sum())
    if max_service_share >= 1.0 or n_service == 0 or n_other == 0:
        return set()
    allowed = int(np.floor(max_service_share * n_other / (1.0 - max_service_share)))
    if n_service <= allowed:
        return set()
    service = pool.loc[is_service].assign(_completed=pd.to_datetime(pool.loc[is_service, "completed_at"], errors="coerce", utc=True))
    service = service.sort_values(["_completed", "travel_id"], kind="mergesort", na_position="first")
    return set(service["travel_id"].iloc[: n_service - allowed])


def _official_split(
    travels: pd.DataFrame,
    valid_fraction: float,
    service_holdout_fraction: float,
    seed: int,
    max_service_share: float = MAX_SERVICE_SHARE,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    is_aihub = travels["source"].eq(AIHUB_SOURCE)
    is_service = travels["source"].eq(SERVICE_SOURCE)
    unknown_source = ~(is_aihub | is_service)
    if unknown_source.any():
        raise ValueError(f"Unknown source values: {sorted(travels.loc[unknown_source, 'source'].astype(str).unique())}")
    bad_aihub = is_aihub & ~travels["source_split"].isin(["TL", "VL"])
    if bad_aihub.any():
        raise ValueError(f"AI Hub travels need source_split TL/VL: {travels.loc[bad_aihub, 'travel_id'].head(10).tolist()}")

    test_ids = set(travels.loc[is_aihub & travels["source_split"].eq("VL"), "travel_id"])
    dropped_ids: set[str] = set()
    report: dict[str, Any] = {"service_holdout_cutoff": None, "dropped_service_travels_of_holdout_users": 0}

    service = travels.loc[is_service].copy()
    if not service.empty and service_holdout_fraction > 0:
        service["completed_at"] = pd.to_datetime(service["completed_at"], errors="coerce", utc=True)
        if service["completed_at"].isna().any():
            raise ValueError("Service travels need a parseable completed_at for the time-based holdout")
        n_holdout = max(1, int(round(len(service) * service_holdout_fraction)))
        # Take exactly n_holdout travels; travel_id breaks ties so equal timestamps cannot pull a whole day into test.
        holdout = service.sort_values(["completed_at", "travel_id"], kind="mergesort").tail(n_holdout)
        cutoff = holdout["completed_at"].min()
        test_ids |= set(holdout["travel_id"])
        # Older travels of held-out users would leak the user into training, so they are dropped.
        holdout_users = set(holdout["user_key"])
        leaked = service.loc[~service["travel_id"].isin(test_ids) & service["user_key"].isin(holdout_users)]
        dropped_ids = set(leaked["travel_id"])
        report["service_holdout_cutoff"] = cutoff.isoformat()
        report["dropped_service_travels_of_holdout_users"] = len(dropped_ids)

    pool = travels.loc[(is_service | travels["source_split"].eq("TL")) & ~travels["travel_id"].isin(test_ids | dropped_ids)]
    capped_ids = _cap_service_travels(pool, max_service_share)
    pool = pool.loc[~pool["travel_id"].isin(capped_ids)]
    report["max_service_share"] = max_service_share
    report["capped_service_travels"] = len(capped_ids)
    users = sorted(pool["user_key"].unique())
    if len(users) < 2:
        raise ValueError("Need at least two users outside the test set to build train/valid splits")
    train_users, valid_users = train_test_split(users, test_size=valid_fraction, random_state=seed, shuffle=True)
    valid_users = set(valid_users)
    split_sets = {
        "train": set(pool.loc[~pool["user_key"].isin(valid_users), "travel_id"]),
        "valid": set(pool.loc[pool["user_key"].isin(valid_users), "travel_id"]),
        "test": test_ids,
    }
    return split_sets, report


def split_travels(
    model_input: pd.DataFrame,
    strategy: str,
    valid_fraction: float = 0.15,
    test_fraction: float = 0.15,
    service_holdout_fraction: float = 0.15,
    seed: int = SEED,
    max_service_share: float = MAX_SERVICE_SHARE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign every travel to train/valid/test. Returns (assignments, report)."""
    travels = _travel_table(model_input)
    if strategy == "random":
        unique_travel_ids = pd.Series(model_input["travel_id"].unique())
        train_ids, temp_ids = train_test_split(unique_travel_ids, test_size=valid_fraction + test_fraction, random_state=seed, shuffle=True)
        valid_ids, test_ids = train_test_split(temp_ids, test_size=test_fraction / (valid_fraction + test_fraction), random_state=seed, shuffle=True)
        split_sets = {"train": set(train_ids), "valid": set(valid_ids), "test": set(test_ids)}
        report: dict[str, Any] = {}
    elif strategy == "official":
        split_sets, report = _official_split(travels, valid_fraction, service_holdout_fraction, seed, max_service_share)
    else:
        raise ValueError(f"Unknown split strategy {strategy!r}; expected one of {SPLIT_STRATEGIES}")

    for left, right in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        if not split_sets[left].isdisjoint(split_sets[right]):
            raise AssertionError(f"{left} and {right} share travel_id values")
    for name in SPLIT_NAMES:
        if not split_sets[name]:
            raise ValueError(f"The {name} split is empty")

    split_by_travel = {travel_id: name for name, ids in split_sets.items() for travel_id in ids}
    travels["split"] = travels["travel_id"].map(split_by_travel)
    assignments = travels.loc[travels["split"].notna(), ["travel_id", "split", "source", "source_split", "user_id"]]
    users_by_split = {name: set(travels.loc[travels["split"].eq(name), "user_key"]) for name in SPLIT_NAMES}
    report.update(
        {
            "strategy": strategy,
            "travel_counts": {name: len(split_sets[name]) for name in SPLIT_NAMES},
            "source_counts": {
                name: {
                    source_label(source, source_split): int(count)
                    for (source, source_split), count in assignments.loc[assignments["split"].eq(name)]
                    .groupby(["source", "source_split"], dropna=False)
                    .size()
                    .items()
                }
                for name in SPLIT_NAMES
            },
            "user_overlap": {
                "train_valid": len(users_by_split["train"] & users_by_split["valid"]),
                "train_test": len(users_by_split["train"] & users_by_split["test"]),
                "valid_test": len(users_by_split["valid"] & users_by_split["test"]),
            },
        }
    )
    if strategy == "official" and any(report["user_overlap"].values()):
        raise AssertionError(f"official split leaked users across splits: {report['user_overlap']}")
    return assignments.reset_index(drop=True), report


# ---------------------------------------------------------------------------
# 4. Next-POI samples, candidate masks, metrics
# ---------------------------------------------------------------------------


def source_key(source: Any, source_split: Any) -> str:
    if pd.isna(source):
        return "unknown"
    return str(source) if pd.isna(source_split) else f"{source}_{source_split}"


class CandidateSpace:
    """Train-known POIs and the serving candidate mask (same area, seen as a train label, not yet used)."""

    def __init__(self, vocab: Vocabulary, train_df: pd.DataFrame) -> None:
        self.vocab = vocab
        self.train_known_input_content_ids: set[str] = set()
        self.train_output_candidate_content_ids: set[str] = set()
        for sequence in train_df["content_sequence"]:
            normalized = [normalize_content_id(value) for value in sequence]
            self.train_known_input_content_ids.update(cid for cid in normalized[:-1] if cid in vocab.master_content_ids)
            self.train_output_candidate_content_ids.update(cid for cid in normalized if cid in vocab.master_content_ids)

        output_mask = np.zeros(vocab.size, dtype=bool)
        for content_id in self.train_output_candidate_content_ids:
            output_mask[vocab.content_id_to_token[content_id]] = True
        output_mask[SPECIAL_TOKEN_IDS] = False
        token_area_code = np.full(vocab.size, "", dtype=object)
        for row in vocab.poi_master.itertuples(index=False):
            token_area_code[int(row.token_id)] = str(row.area_code)
        self.area_masks = {
            area_code: output_mask & (token_area_code == area_code)
            for area_code in vocab.poi_master["area_code"].astype(str).unique()
        }
        self.empty_mask = np.zeros(vocab.size, dtype=bool)

    def tokens_for_model_prefix(self, content_ids: Iterable[Any]) -> list[int]:
        known = [
            self.vocab.content_id_to_token[content_id]
            for content_id in map(normalize_content_id, content_ids)
            if content_id in self.train_known_input_content_ids
        ]
        return [self.vocab.content_id_to_token[BOS_TOKEN], *known[-(MAX_SEQUENCE_LEN - 1) :]]

    def masked_scores(self, scores: np.ndarray, samples: list[dict[str, Any]]) -> np.ndarray:
        masked = np.asarray(scores, dtype=np.float32).copy()
        for row, sample in zip(masked, samples):
            row[~self.area_masks.get(normalize_area_code_5digit(sample["area_code"]), self.empty_mask)] = -np.inf
            for content_id in sample["prefix_content_ids"]:
                token_id = self.vocab.content_id_to_token.get(normalize_content_id(content_id))
                if token_id is not None:
                    row[token_id] = -np.inf
        return masked

    def metadata(self, model_version: str) -> dict[str, Any]:
        return {
            "model_version": model_version,
            "vocab_version": self.vocab.version,
            "master_content_id_count": len(self.vocab.master_content_ids),
            "train_known_input_content_id_count": len(self.train_known_input_content_ids),
            "train_output_candidate_content_id_count": len(self.train_output_candidate_content_ids),
            "unseen_by_train_sample_content_id_count": len(
                self.vocab.master_content_ids - self.train_known_input_content_ids - self.train_output_candidate_content_ids
            ),
            "train_known_input_definition": "content_id appears in at least one train prefix position before a next-POI label",
            "train_output_candidate_definition": "content_id appears in at least one train label, including BOS-to-first-POI labels",
        }


def make_next_poi_samples(df: pd.DataFrame, encoder: ContextFeatureEncoder, space: CandidateSpace) -> list[dict[str, Any]]:
    encoded = encoder.transform(df)
    samples: list[dict[str, Any]] = []
    for row_idx, row in enumerate(df.itertuples(index=False)):
        content_sequence = [normalize_content_id(value) for value in row.content_sequence]
        item_sources = getattr(row, "item_source_sequence", None) or [pd.NA] * len(content_sequence)
        for target_pos, label_content_id in enumerate(content_sequence):
            prefix_content_ids = content_sequence[:target_pos]
            samples.append(
                {
                    "travel_id": row.travel_id,
                    "travel_day_id": row.travel_day_id,
                    "area_code": str(row.area_code),
                    "source_key": source_key(row.source, row.source_split),
                    "user_features": encoded[row_idx],
                    "prefix_content_ids": prefix_content_ids,
                    "prefix": space.tokens_for_model_prefix(prefix_content_ids),
                    "label": int(space.vocab.content_id_to_token[label_content_id]),
                    "label_content_id": label_content_id,
                    "sample_kind": "first_poi" if target_pos == 0 else "next_poi",
                    "item_source": item_sources[target_pos],
                }
            )
    return samples


def ranking_metric_at_k(labels: np.ndarray, scores: np.ndarray, ks: tuple[int, ...] = REPORT_KS, prefix: str = "") -> dict[str, float]:
    if len(labels) == 0:
        return {}
    order = np.argsort(-scores, axis=1)
    metrics = {}
    for k in ks:
        hits = order[:, : min(k, scores.shape[1])] == labels[:, None]
        found = hits.any(axis=1)
        rank = hits.argmax(axis=1) + 1  # 1-based rank of the first hit; only meaningful where found
        metrics[f"{prefix}hit@{k}"] = float(found.mean())
        metrics[f"{prefix}mrr@{k}"] = float(np.where(found, 1.0 / rank, 0.0).mean())
        metrics[f"{prefix}ndcg@{k}"] = float(np.where(found, 1.0 / np.log2(rank + 1), 0.0).mean())
    return metrics


def _sample_kind_ids(samples: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([0 if sample["sample_kind"] == "first_poi" else 1 for sample in samples], dtype=np.int64)


def metrics_by_sample_kind(labels: np.ndarray, scores: np.ndarray, kind_ids: np.ndarray, prefix: str) -> dict[str, dict[str, float]]:
    metrics = {"overall": ranking_metric_at_k(labels, scores, prefix=prefix)}
    for kind_id, kind_name in [(0, "first_poi"), (1, "next_poi")]:
        mask = kind_ids == kind_id
        metrics[kind_name] = ranking_metric_at_k(labels[mask], scores[mask], prefix=prefix) if mask.any() else {}
    return metrics


def evaluate_scores(samples: list[dict[str, Any]], scores: np.ndarray, space: CandidateSpace) -> dict[str, Any]:
    labels = np.asarray([sample["label"] for sample in samples], dtype=np.int64)
    kind_ids = _sample_kind_ids(samples)
    masked = space.masked_scores(scores, samples)
    areas = np.asarray([sample["area_code"] for sample in samples], dtype=object)
    sources = np.asarray([sample["source_key"] for sample in samples], dtype=object)
    by_area = {str(area): ranking_metric_at_k(labels[areas == area], masked[areas == area], prefix="masked_") for area in sorted(set(areas))}
    area_mrr = [metrics["masked_mrr@4"] for metrics in by_area.values() if "masked_mrr@4" in metrics]
    return {
        "masked": metrics_by_sample_kind(labels, masked, kind_ids, prefix="masked_"),
        "raw": metrics_by_sample_kind(labels, scores, kind_ids, prefix="raw_"),
        "by_source": {
            str(key): ranking_metric_at_k(labels[sources == key], masked[sources == key], prefix="masked_") for key in sorted(set(sources))
        },
        "by_area": by_area,
        "macro_area_masked_mrr@4": float(np.mean(area_mrr)) if area_mrr else 0.0,
    }


def popularity_scores(train_samples: list[dict[str, Any]], n_rows: int, vocab_size: int) -> np.ndarray:
    counts = np.full(vocab_size, 1e-6, dtype=np.float32)
    counts[SPECIAL_TOKEN_IDS] = -np.inf
    for sample in train_samples:
        counts[sample["label"]] += 1.0
    return np.repeat(counts[None, :], repeats=n_rows, axis=0)


# ---------------------------------------------------------------------------
# 5. Training
# ---------------------------------------------------------------------------


class TravelSequenceDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor([len(item["prefix"]) for item in batch], dtype=torch.long)
    sequences = torch.zeros((len(batch), int(lengths.max().item())), dtype=torch.long)
    for idx, item in enumerate(batch):
        sequences[idx, : len(item["prefix"])] = torch.tensor(item["prefix"], dtype=torch.long)
    collated = {
        "user_features": torch.tensor(np.stack([item["user_features"] for item in batch]), dtype=torch.float32),
        "sequences": sequences,
        "lengths": lengths,
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
    }
    if "weight" in batch[0]:
        collated["weights"] = torch.tensor([item["weight"] for item in batch], dtype=torch.float32)
    return collated


def make_loader(samples: list[dict[str, Any]], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TravelSequenceDataset(samples), batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    loss_fn = nn.CrossEntropyLoss()
    weighted_loss_fn = nn.CrossEntropyLoss(reduction="none")
    total_loss, total_rows = 0.0, 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.set_grad_enabled(is_train):
            logits = model(batch["user_features"], batch["sequences"], batch["lengths"])
            if "weights" in batch:
                weights = batch["weights"]
                loss = (weighted_loss_fn(logits, batch["labels"]) * weights).sum() / weights.sum()
            else:
                loss = loss_fn(logits, batch["labels"])
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        rows = int(batch["labels"].size(0))
        total_loss += float(loss.item()) * rows
        total_rows += rows
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def predict_scores(model: nn.Module, samples: list[dict[str, Any]], batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    scores = []
    for batch in make_loader(samples, batch_size, shuffle=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        scores.append(model(batch["user_features"], batch["sequences"], batch["lengths"]).cpu().numpy())
    return np.concatenate(scores)


def zero_context_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**sample, "user_features": np.zeros_like(sample["user_features"])} for sample in samples]


def train_one_config(
    config: GRUContentConfig,
    vocab_size: int,
    user_feature_dim: int,
    train_samples: list[dict[str, Any]],
    valid_samples: list[dict[str, Any]],
    space: CandidateSpace,
    device: torch.device,
    seed: int,
) -> tuple[GRUContentRecommender, dict[str, Any]]:
    seed_everything(seed)
    model = GRUContentRecommender(vocab_size, user_feature_dim, config.embedding_dim, config.hidden_dim, config.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = make_loader(train_samples, config.batch_size, shuffle=True)
    valid_loader = make_loader(valid_samples, config.batch_size, shuffle=False)
    history, best_state, best_score, best_eval = [], None, -1.0, None
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        train_loss = run_epoch(model, train_loader, device, optimizer)
        valid_loss = run_epoch(model, valid_loader, device)
        valid_eval = evaluate_scores(valid_samples, predict_scores(model, valid_samples, config.batch_size, device), space)
        score = valid_eval["masked"]["overall"][PRIMARY_METRIC]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "epoch_seconds": time.perf_counter() - started,
            PRIMARY_METRIC: score,
            "valid_masked": valid_eval["masked"],
        }
        history.append(row)
        print(json.dumps({"config": asdict(config), "epoch": epoch, "train_loss": round(train_loss, 4), "valid_loss": round(valid_loss, 4), PRIMARY_METRIC: round(score, 4)}))
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_eval = valid_eval
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "config": asdict(config),
        "history": history,
        "best_primary_metric": best_score,
        "primary_metric_name": PRIMARY_METRIC,
        "selection_metric": SELECTION_METRIC,
        "best_valid_eval": best_eval,
    }


# ---------------------------------------------------------------------------
# 6. Course rollout through the serving runtime
# ---------------------------------------------------------------------------


def lcs_length(left: list[str], right: list[str]) -> int:
    dp = [0] * (len(right) + 1)
    for left_item in left:
        prev = 0
        for idx, right_item in enumerate(right, start=1):
            current = dp[idx]
            dp[idx] = prev + 1 if left_item == right_item else max(dp[idx], dp[idx - 1])
            prev = current
    return dp[-1]


def required_scenarios_for_target(target_ids: list[str]) -> dict[str, list[str]]:
    if not target_ids:
        return {"empty": []}
    partial_count = min(max(2, len(target_ids) // 2), len(target_ids))
    return {
        "empty": [],
        "one": target_ids[:1],
        "partial": target_ids[:partial_count],
        "near_all": target_ids[: max(len(target_ids) - 1, 1)],
        "all": target_ids,
    }


def request_from_model_row(row: Any) -> dict[str, Any]:
    return {
        "areaCode": str(row.area_code),
        "travelPersona": row.travel_persona,
        "companionCount": row.companion_count_bucket,
        "preferredArea": row.preferred_area_codes,
        "residenceArea": row.residence_area_code,
        "gender": row.gender,
        "ageGroup": row.age_grp,
        "travelerStyle": row.traveler_style,
    }


def rollout_evaluation(runtime: OnnxSharedNextPoiRuntime, df: pd.DataFrame, max_rows: int | None = None) -> dict[str, Any]:
    """Generate one-day courses with the exported artifact and compare them with the real day sequence."""
    rows = df.head(max_rows) if max_rows is not None else df
    records: dict[str, list[dict[str, float]]] = {}
    rejected: dict[str, int] = {}
    for row in rows.itertuples(index=False):
        target_ids = [normalize_content_id(value) for value in row.content_sequence][:COURSE_POIS_PER_DAY]
        request = request_from_model_row(row)
        for scenario, required_ids in required_scenarios_for_target(target_ids).items():
            try:
                generated, _ = runtime.generate(user_features=request, trip_days=1, forced_content_ids=required_ids)
            except ValueError:
                # The runtime rejects required POIs whose poi_master area differs from this day's area.
                rejected[scenario] = rejected.get(scenario, 0) + 1
                continue
            required = set(required_ids)
            records.setdefault(scenario, []).append(
                {
                    "course_recall": len(set(generated) & set(target_ids)) / float(len(set(target_ids))),
                    "lcs_recall": lcs_length(generated, target_ids) / float(len(target_ids)),
                    "exact_sequence_accuracy": float(generated[: len(target_ids)] == target_ids),
                    "area_violation_rate": float(any(runtime.content_id_to_area_code.get(cid) != str(row.area_code) for cid in generated)),
                    "unknown_poi_rate": float(any(cid not in runtime.master_content_ids for cid in generated)),
                    "duplicate_poi_rate": float(len(generated) != len(set(generated))),
                    "required_recall": 1.0 if not required else len(set(generated) & required) / float(len(required)),
                    "course_length_success_rate": float(len(generated) == COURSE_POIS_PER_DAY),
                }
            )
    return {
        scenario: {
            "rows": len(values),
            "rejected_rows": rejected.get(scenario, 0),
            **{key: float(np.mean([value[key] for value in values])) for key in values[0]},
        }
        for scenario, values in records.items()
    }


# ---------------------------------------------------------------------------
# 7. Artifacts
# ---------------------------------------------------------------------------


def write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2, default=str)


def save_training_artifacts(
    artifact_dir: Path,
    model: GRUContentRecommender,
    best_result: dict[str, Any],
    vocab: Vocabulary,
    space: CandidateSpace,
    encoder: ContextFeatureEncoder,
    model_version: str,
) -> None:
    known_metadata = space.metadata(model_version)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_class": "GRUContentRecommender",
            "model_version": model_version,
            "vocab_version": vocab.version,
            "vocab_size": vocab.size,
            "user_feature_dim": int(encoder.output_dim or 0),
            "config": best_result["config"],
            "max_sequence_len": MAX_SEQUENCE_LEN,
            "pad_token_id": vocab.content_id_to_token[PAD_TOKEN],
            "bos_token_id": vocab.content_id_to_token[BOS_TOKEN],
            "scalar_context_columns": SCALAR_CONTEXT_COLUMNS,
            "preferred_area_column": PREFERRED_AREA_COLUMN,
            "missing_context_token": MISSING_CONTEXT_TOKEN,
            "model_known_poi_metadata": known_metadata,
            "primary_metric_name": PRIMARY_METRIC,
            "primary_metric_value": best_result["best_primary_metric"],
            "selection_metric": SELECTION_METRIC,
            "report_ks": REPORT_KS,
            "service_top_k": SERVICE_TOP_K,
        },
        artifact_dir / CHECKPOINT_NAME,
    )
    write_json(
        artifact_dir / "content_id_vocab.json",
        {
            "model_version": model_version,
            "vocab_version": vocab.version,
            "content_id_to_token": vocab.content_id_to_token,
            "token_to_content_id": vocab.token_to_content_id,
            "pad_token": PAD_TOKEN,
            "bos_token": BOS_TOKEN,
            "master_content_id_count": len(vocab.master_content_ids),
        },
    )
    write_json(
        artifact_dir / "model_known_pois.json",
        {
            **known_metadata,
            "train_known_input_content_ids": sorted(space.train_known_input_content_ids),
            "train_output_candidate_content_ids": sorted(space.train_output_candidate_content_ids),
        },
    )
    vocab.poi_master.to_csv(artifact_dir / "poi_master.csv", index=False, encoding="utf-8-sig")
    with open(artifact_dir / "feature_encoder.pkl", "wb") as fp:
        pickle.dump(encoder, fp)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, export, and evaluate the shared next-POI GRU.")
    parser.add_argument("--model-version", required=True, help="Artifact folder name, e.g. shared-next-poi-gru-v2")
    parser.add_argument("--data-dir", type=Path, default=FINAL_DATA_DIR)
    parser.add_argument("--source-labels-path", type=Path, default=None, help=f"Defaults to <data-dir>/{SOURCE_LABELS_FILENAME}")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="official")
    parser.add_argument("--valid-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15, help="random strategy only")
    parser.add_argument("--service-holdout-fraction", type=float, default=0.15, help="official strategy only")
    parser.add_argument("--max-service-share", type=float, default=MAX_SERVICE_SHARE, help="official strategy only: cap on service travels in train/valid (1.0 = no cap)")
    parser.add_argument("--user-added-weight", type=float, default=1.0, help="Loss weight of train labels the user added (itemSource=user_added); 1.0 = off")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-context-ablation", action="store_true")
    parser.add_argument("--rollout-max-rows", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="One config, one epoch, no ablation, 8 rollout rows")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="Log the run to MLflow and register a model version (settings from .env)")
    parser.add_argument("--no-register", dest="register", action="store_false", help="With --mlflow, log the run without registering a version")
    parser.add_argument("--env-path", type=Path, default=ROOT / ".env")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if not 0.0 < args.max_service_share <= 1.0:
        raise ValueError("--max-service-share must be in (0, 1]")
    if args.user_added_weight <= 0.0:
        raise ValueError("--user-added-weight must be positive")
    started = time.perf_counter()
    started_at = time.time()
    artifact_dir = (args.artifact_root / args.model_version).resolve()
    if artifact_dir.exists() and any(artifact_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{artifact_dir} already has files; pass --overwrite or choose another --model-version")
        shutil.rmtree(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    grid = (replace(EXPERIMENT_GRID[0], epochs=1),) if args.smoke else EXPERIMENT_GRID
    run_ablation = not (args.smoke or args.skip_context_ablation)
    rollout_max_rows = 8 if args.smoke else args.rollout_max_rows
    device = torch.device(args.device)
    seed_everything(args.seed)

    source_labels_path = args.source_labels_path or args.data_dir / SOURCE_LABELS_FILENAME
    traveler_df, travel_df, seq, coverage = load_final_dataset(
        args.data_dir, source_labels_path, require_source_labels=args.split_strategy == "official"
    )
    vocab = Vocabulary(seq, args.model_version)
    model_input, sequence_diagnostics = build_model_input(seq, travel_df, traveler_df)
    assignments, split_report = split_travels(
        model_input,
        args.split_strategy,
        valid_fraction=args.valid_fraction,
        test_fraction=args.test_fraction,
        service_holdout_fraction=args.service_holdout_fraction,
        seed=args.seed,
        max_service_share=args.max_service_share,
    )
    assignments.to_csv(artifact_dir / "split_assignments.csv", index=False, encoding="utf-8-sig")
    split_of = dict(zip(assignments["travel_id"], assignments["split"]))
    frames = {
        name: model_input.loc[model_input["travel_id"].map(split_of).eq(name)].reset_index(drop=True)
        for name in SPLIT_NAMES
    }
    print(json.dumps({"split": split_report["travel_counts"], "sources": split_report["source_counts"]}, ensure_ascii=False))

    encoder = ContextFeatureEncoder(SCALAR_CONTEXT_COLUMNS, PREFERRED_AREA_COLUMN).fit(frames["train"])
    user_feature_dim = int(encoder.output_dim or 0)
    space = CandidateSpace(vocab, frames["train"])
    samples = {name: make_next_poi_samples(frame, encoder, space) for name, frame in frames.items()}
    label_counts = pd.Series([sample["label_content_id"] for sample in samples["train"]]).value_counts()
    weighted_train_samples = 0
    if args.user_added_weight != 1.0:
        for sample in samples["train"]:
            is_user_added = sample["item_source"] == USER_ADDED_SOURCE
            sample["weight"] = args.user_added_weight if is_user_added else 1.0
            weighted_train_samples += int(is_user_added)

    results, best_model, best_result = [], None, None
    for config in grid:
        model, result = train_one_config(config, vocab.size, user_feature_dim, samples["train"], samples["valid"], space, device, args.seed)
        results.append(result)
        if best_result is None or result["best_primary_metric"] > best_result["best_primary_metric"]:
            best_model, best_result = model, result
    assert best_model is not None and best_result is not None
    batch_size = int(best_result["config"]["batch_size"])
    test_eval = evaluate_scores(samples["test"], predict_scores(best_model, samples["test"], batch_size, device), space)
    baseline_eval = {
        name: evaluate_scores(samples[name], popularity_scores(samples["train"], len(samples[name]), vocab.size), space)
        for name in ("valid", "test")
    }

    context_ablation: dict[str, Any] = {"run": False}
    if run_ablation:
        _, sequence_only = train_one_config(
            GRUContentConfig(**best_result["config"]),
            vocab.size,
            user_feature_dim,
            zero_context_samples(samples["train"]),
            zero_context_samples(samples["valid"]),
            space,
            device,
            args.seed,
        )
        context_ablation = {
            "run": True,
            "full_context_masked_mrr@4": best_result["best_primary_metric"],
            "sequence_only_masked_mrr@4": sequence_only["best_primary_metric"],
            "personalization_gain_masked_mrr@4": best_result["best_primary_metric"] - sequence_only["best_primary_metric"],
        }

    save_training_artifacts(artifact_dir, best_model.cpu(), best_result, vocab, space, encoder, args.model_version)
    onnx_export = export_onnx(artifact_dir, CHECKPOINT_NAME)
    runtime = OnnxSharedNextPoiRuntime(artifact_dir)
    rollout = {name: rollout_evaluation(runtime, frames[name], rollout_max_rows) for name in ("valid", "test")}

    data_files = [args.data_dir / name for name in (TRAVELER_FILENAME, TRAVEL_FILENAME, SEQUENCE_FILENAME)]
    if source_labels_path.exists():
        data_files.append(source_labels_path)
    data_info: dict[str, Any] = {"data_dir": str(args.data_dir), "sha256": {path.name: sha256_file(path) for path in data_files}}
    manifest_path = args.data_dir / MANIFEST_FILENAME
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as fp:
            manifest = json.load(fp)
        data_info["dataset_sha256"] = manifest.get("dataset_sha256")
        data_info["manifest_counts"] = manifest.get("counts")
    metrics = {
        "model_version": args.model_version,
        "vocab_version": vocab.version,
        "selection_metric": SELECTION_METRIC,
        "primary_metric": PRIMARY_METRIC,
        "service_top_k": SERVICE_TOP_K,
        "report_ks": REPORT_KS,
        "data": data_info,
        "coverage": coverage,
        "sequence_diagnostics": sequence_diagnostics,
        "split": split_report,
        "sample_sizes": {name: len(items) for name, items in samples.items()},
        "loss_weighting": {"user_added_weight": args.user_added_weight, "weighted_train_samples": weighted_train_samples},
        "model_known_poi_metadata": space.metadata(args.model_version),
        "class_imbalance": {
            "train_label_classes": int(label_counts.size),
            "train_label_rows": int(label_counts.sum()),
            "top1_share": float(label_counts.iloc[0] / label_counts.sum()),
            "singleton_classes": int((label_counts == 1).sum()),
        },
        "best_config": best_result["config"],
        "valid": best_result["best_valid_eval"],
        "test": test_eval,
        "popularity_baseline": baseline_eval,
        "rollout": rollout,
        "context_ablation": context_ablation,
        "onnx_export": onnx_export,
        "experiments": [{key: value for key, value in result.items() if key != "best_valid_eval"} for result in results],
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(artifact_dir / "metrics.json", metrics)
    write_json(
        artifact_dir / "model_version.json",
        {
            "model_version": args.model_version,
            "vocab_version": vocab.version,
            "created_by": "src.training.shared_next_poi_gru",
            "split_strategy": args.split_strategy,
            "seed": args.seed,
        },
    )
    summary = {
        "artifact_dir": str(artifact_dir),
        "best_config": best_result["config"],
        f"valid_{PRIMARY_METRIC}": best_result["best_primary_metric"],
        f"test_{PRIMARY_METRIC}": test_eval["masked"]["overall"].get(PRIMARY_METRIC),
        "test_by_source": {key: value.get(PRIMARY_METRIC) for key, value in test_eval["by_source"].items()},
        "torch_onnx_max_abs_diff": onnx_export["torch_onnx_max_abs_diff"],
        "elapsed_seconds": round(metrics["elapsed_seconds"], 1),
    }
    if args.mlflow:
        summary["mlflow"] = log_to_mlflow(args, metrics, artifact_dir, started_at)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return metrics


def log_to_mlflow(args: argparse.Namespace, metrics: dict[str, Any], artifact_dir: Path, started_at: float) -> dict[str, Any]:
    from src.training import mlflow_tracking as tracking

    tracking.load_env(args.env_path)
    settings = tracking.MlflowSettings.from_env()
    run_metrics = tracking.summary_metrics(metrics)
    tags = {
        "model_version": args.model_version,
        "split_strategy": args.split_strategy,
        "dataset_sha256": tracking.dataset_fingerprint(metrics),
        "data.travels_by_source": json.dumps(metrics["coverage"]["source_counts"], sort_keys=True),
        **tracking.git_tags(),
    }
    with tracking.tracking_session(settings) as client:
        run_id = tracking.log_training_run(
            client,
            settings,
            artifact_dir=artifact_dir,
            params=tracking.training_params(args, metrics),
            metrics=run_metrics,
            history=metrics["experiments"],
            tags=tags,
            run_name=args.model_version,
            started_at=started_at,
            finished_at=time.time(),
        )
        # Smoke runs are logged for inspection but never become registry versions.
        version = tracking.register_run(client, run_id, run_metrics, tags).version if args.register and not args.smoke else None
    return {"run_id": run_id, "registered_model": tracking.REGISTERED_MODEL_NAME, "version": version, "tracking_uri": settings.tracking_uri}


if __name__ == "__main__":
    main()
