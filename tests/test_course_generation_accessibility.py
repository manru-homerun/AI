from __future__ import annotations

import pytest

from src.core.config import COURSE_POIS_PER_DAY
from src.inference.shared_next_poi import DEFAULT_ARTIFACT_DIR, OnnxSharedNextPoiRuntime

pytestmark = pytest.mark.skipif(
    not (DEFAULT_ARTIFACT_DIR / "model.onnx").exists(), reason="shared GRU artifact is not available"
)

USER_FEATURES = {
    "area_code": "11000",
    "trip_days": 1,
    "theme": "3",
    "has_child": 0,
    "has_elderly": 0,
    "has_disabled": 0,
    "companion_count": 1,
    "p0_age": "30",
    "p0_gender": "남",
    "p0_style": ";".join(["4"] * 8),
    "p0_home": "11000",
    "p0_preferred": "50110;26350",
}


@pytest.fixture(scope="module")
def runtime() -> OnnxSharedNextPoiRuntime:
    return OnnxSharedNextPoiRuntime(DEFAULT_ARTIFACT_DIR)


def test_candidate_content_ids_are_area_train_outputs_by_popularity(runtime) -> None:
    candidates = runtime.candidate_content_ids_for_area("26000")

    assert candidates
    assert set(candidates) <= runtime.train_output_candidate_content_ids
    assert {runtime.content_id_to_area_code[content_id] for content_id in candidates} == {"26000"}
    visit_counts = [runtime.content_id_to_visit_count[content_id] for content_id in candidates]
    assert visit_counts == sorted(visit_counts, reverse=True)


def test_generate_stays_inside_a_large_enough_allowed_set(runtime) -> None:
    allowed = runtime.candidate_content_ids_for_area("11000")[10:40]

    content_ids, _ = runtime.generate(USER_FEATURES, trip_days=3, allowed_content_ids=allowed)

    assert len(content_ids) == 3 * COURSE_POIS_PER_DAY
    assert set(content_ids) <= set(allowed)


def test_generate_puts_a_small_allowed_set_first_and_keeps_course_length(runtime) -> None:
    candidates = runtime.candidate_content_ids_for_area("11000")
    allowed = candidates[20:23]

    content_ids, _ = runtime.generate(USER_FEATURES, trip_days=1, allowed_content_ids=allowed)

    assert len(content_ids) == COURSE_POIS_PER_DAY
    assert set(content_ids[:3]) == set(allowed)
    assert len(set(content_ids)) == COURSE_POIS_PER_DAY


def test_generate_keeps_required_pois_with_the_allowed_set(runtime) -> None:
    candidates = runtime.candidate_content_ids_for_area("11000")
    required = candidates[50:52]
    allowed = [*required, *candidates[10:30]]

    content_ids, _ = runtime.generate(
        USER_FEATURES, trip_days=1, forced_content_ids=required, allowed_content_ids=allowed
    )

    assert set(required) <= set(content_ids)
    assert set(content_ids) <= set(allowed)


def test_inner_fallback_picks_allowed_pois_outside_the_model_candidates(runtime) -> None:
    outside_model = sorted(
        content_id
        for content_id, area_code in runtime.content_id_to_area_code.items()
        if area_code == "11000" and content_id not in runtime.train_output_candidate_content_ids
    )[:2]
    assert outside_model

    fallback_items = runtime.fallback_top_k("11000", [], 4, allowed_content_ids=outside_model)
    content_ids, _ = runtime.generate(USER_FEATURES, trip_days=1, allowed_content_ids=outside_model)

    assert {item.content_id for item in fallback_items} == set(outside_model)
    assert set(content_ids[: len(outside_model)]) == set(outside_model)


def test_generate_without_allowed_set_is_unchanged(runtime) -> None:
    baseline, baseline_steps = runtime.generate(USER_FEATURES, trip_days=2)
    full_allowed, full_steps = runtime.generate(
        USER_FEATURES, trip_days=2, allowed_content_ids=runtime.candidate_content_ids_for_area("11000")
    )
    empty_allowed, _ = runtime.generate(USER_FEATURES, trip_days=2, allowed_content_ids=[])

    assert full_allowed == baseline
    assert [step.score for step in full_steps] == pytest.approx([step.score for step in baseline_steps])
    assert empty_allowed == baseline
