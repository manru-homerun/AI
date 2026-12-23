from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api import tiny_gru_app
from src.services import accessibility


AREA_FALLBACK_IDS = tiny_gru_app.FALLBACK_CONTENT_IDS_BY_AREA


@pytest.fixture(autouse=True)
def clear_accessibility_cache():
    accessibility.clear_accessibility_cache()
    yield
    accessibility.clear_accessibility_cache()


@pytest.fixture
def backend_payload() -> dict:
    return {
        "areaCode": "11000",
        "contentIdList": AREA_FALLBACK_IDS["11000"][:2],
        "travelDuration": "2",
        "travelPersona": 3,
        "ageGroup": "30",
        "gender": "남",
        "travelerStyle": "4",
        "preferredArea": ["50110", "26350"],
        "residenceArea": "11000",
        "hasChild": 0,
        "hasElderly": 0,
        "hasDisabled": 0,
        "companionCount": 1,
    }


class DummyFeatureEncoder:
    def transform(self, feature_df):
        return np.zeros((len(feature_df), 1), dtype=np.float32)


class DummyRecommendSession:
    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits.astype(np.float32)

    def run(self, *_args, **_kwargs):
        return [self.logits.reshape(1, -1)]


class DummySharedRecommendRuntime:
    def __init__(self, recommendations=None, empty: bool = False, fail: bool = False) -> None:
        self.recommendations = recommendations
        self.empty = empty
        self.fail = fail
        self.call_count = 0

    def recommend(self, *, user_features, area_code, content_id_sequence, top_k):
        self.call_count += 1
        if self.fail:
            raise RuntimeError("shared recommender exploded")
        if self.empty:
            return []
        seen = {str(content_id) for content_id in content_id_sequence}
        candidate_ids = list(self.recommendations or AREA_FALLBACK_IDS[str(area_code)])
        candidate_ids = [content_id for content_id in candidate_ids if content_id not in seen]
        return [
            tiny_gru_app.RecommendItem(
                content_id=content_id,
                token_id=index + 3,
                score=1.0 - index * 0.05,
            )
            for index, content_id in enumerate(candidate_ids[:top_k])
        ]
