"""Shared code tables for AI Hub and service travels: service areas and travel personas.

AI Hub records a raw TRAVEL_MISSION code (``theme``, 1-28). The service collects ``travelPersona``
(1-7). Both sources are stored as ``travel_persona`` (1-7) so the model sees one vocabulary.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


SERVICE_AREA_CODE_TO_NAME = {
    "11000": "서울",
    "41110": "수원",
    "28000": "인천",
    "30000": "대전",
    "27000": "대구",
    "12000": "광주",
    "26000": "부산",
    "48120": "창원",
}
SERVICE_AREA_NAME_TO_CODE = {name: code for code, name in SERVICE_AREA_CODE_TO_NAME.items()}

PERSONA_LABELS = {
    1: "hotplace_sentiment",
    2: "city_shopping",
    3: "culture_history",
    4: "play_experience",
    5: "nature_activity",
    6: "rest_wellness",
    7: "contents_special",
}
# AI Hub TRAVEL_MISSION code -> service travelPersona. Codes 7 and 28 have no persona.
RAW_THEME_TO_PERSONA = {
    "22": 1,
    "1": 2,
    "4": 2,
    "3": 3,
    "6": 3,
    "2": 4,
    "9": 4,
    "11": 4,
    "25": 4,
    "5": 5,
    "8": 5,
    "27": 5,
    "24": 5,
    "21": 6,
    "10": 6,
    "23": 6,
    "26": 7,
    "12": 7,
    "13": 7,
}


def _code_text(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def map_raw_theme_to_persona(value: Any) -> int | None:
    """AI Hub theme code -> persona 1-7, or None when the code has no persona."""
    return RAW_THEME_TO_PERSONA.get(_code_text(value))


def parse_service_persona(value: Any) -> int | None:
    """Service travelPersona -> persona 1-7, or None when it is not a valid persona."""
    text = _code_text(value)
    if not text.isdigit():
        return None
    persona = int(text)
    return persona if persona in PERSONA_LABELS else None
